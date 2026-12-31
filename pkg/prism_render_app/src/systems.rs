//! The systems that bridge the main world and the render sub-app.

use std::collections::BTreeSet;
use std::time::Instant;

use prism_ecs::prelude::{Res, ResMut, SystemParam};
use prism_ecs::world::World;
use prism_render_architecture::lighting::contract::{GiCandidateSource, JournalSnapshot};
use prism_render_driver::{FrameSync, Instance};

use crate::frame;
use crate::intent::RenderIntent;
use crate::label::Render;
use crate::lighting::LightingPlanState;
use crate::lighting_gpu::{
    lighting_submission_domain, native_execution_tables_are_valid,
    LightingCompositeMaterialBuffers, LightingGpuState,
};
use crate::material::virtual_texture::NativeMaterialVt;
use crate::material::{
    MaterialFrameSnapshotBundle, MaterialParameterBuffers, NativeExecutionTableBuffers,
    NativeMaterialTextureBindings,
};
use crate::record::RenderRecord;
use crate::runtime_resource::RenderRuntimeResource;
use crate::startup::ensure_render_startup;
use crate::stats::RenderFrameStats;
use crate::target::RenderTarget;

/// The host-side receipt for the frame pipeline.
///
/// This is diagnostic state, not a second execution path. It binds the
/// extracted scene record and lighting journal to the same frame that the
/// graph or presentation driver consumes, making a stale cross-frame input
/// observable without adding a control switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameExecutionTrace {
    pub frame_index: u64,
    pub journal_snapshot: JournalSnapshot,
    pub visibility_work_items: u64,
    pub gi_candidates: u64,
    pub graph: Option<frame::FrameGraphStages>,
    pub surface_graph: Option<frame::SurfaceViewGraphStages>,
    pub outcome: FrameExecutionOutcome,
}

impl Default for FrameExecutionTrace {
    fn default() -> Self {
        Self {
            frame_index: 0,
            journal_snapshot: JournalSnapshot::default(),
            visibility_work_items: 0,
            gi_candidates: 0,
            graph: None,
            surface_graph: None,
            outcome: FrameExecutionOutcome::NotRun,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameExecutionOutcome {
    NotRun,
    Skipped,
    Submitted,
    Presented,
    Failed,
    Mixed,
}

#[derive(SystemParam)]
pub(crate) struct OffscreenFrameTargets<'w> {
    target: ResMut<'w, RenderTarget>,
    display: ResMut<'w, crate::display_transform_gpu::OffscreenDisplayTransform>,
    output: ResMut<'w, crate::display_transform_gpu::OffscreenFrameOutput>,
}

#[derive(SystemParam)]
pub(crate) struct FrameExecutionResources<'w> {
    trace_gpu: ResMut<'w, crate::lighting_trace_gpu::LightingTraceState>,
    stats: ResMut<'w, RenderFrameStats>,
    native_frame: ResMut<'w, crate::NativeFrameExecution>,
    fabric_device: ResMut<'w, crate::fabric_frame::NativeRenderFabricDevice>,
    taa_history: ResMut<'w, crate::TaaHistoryCache>,
    fabric_frame: Option<Res<'w, crate::ExtractedRenderFabricFrame>>,
    particle: Option<Res<'w, crate::particle::ParticleGpuState>>,
    particle_status: Res<'w, crate::particle::ParticleUploadStatus>,
    ember: Res<'w, crate::particle::EmberGpuAssetRegistry>,
    ember_external: Res<'w, crate::particle::ExtractedEmberExternalGpuResources>,
    ember_status: Res<'w, crate::particle::EmberPrepareStatus>,
    frame_texture_imports: Res<'w, crate::frame::FrameGraphTextureImports>,
    material_buffers: Res<'w, MaterialParameterBuffers>,
    execution_buffers: Res<'w, NativeExecutionTableBuffers>,
    material_texture_bindings: Res<'w, NativeMaterialTextureBindings>,
    /// Opt-in for screen-cell GI receivers; absent on every frame that did not
    /// ask for the cell route.
    gi_cells: Option<Res<'w, crate::lighting_gpu::GiCellOptIn>>,
    /// Opt-in for the à-trous GI denoise; layered on top of the cell route, so a
    /// world that asks for denoise without cells still records no chain.
    gi_denoise: Option<Res<'w, crate::lighting_gpu::GiDenoiseOptIn>>,
}

fn composite_material_buffers(
    materials: &MaterialParameterBuffers,
    executions: &NativeExecutionTableBuffers,
) -> Option<(
    LightingCompositeMaterialBuffers,
    std::sync::Arc<MaterialFrameSnapshotBundle>,
)> {
    let material_snapshot = materials.snapshot()?;
    let execution_snapshot = executions.snapshot()?;
    if !native_execution_tables_are_valid(
        execution_snapshot.plan_rows(),
        execution_snapshot.program_rows(),
    ) {
        return None;
    }
    let bundle = MaterialFrameSnapshotBundle::new(material_snapshot, execution_snapshot).ok()?;
    let material_snapshot = bundle.material();
    let execution_snapshot = bundle.execution();
    let bindings = LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: bundle.version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: material_snapshot.vt_publication_generation(),
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    Some((bindings, std::sync::Arc::new(bundle)))
}

fn composite_material_buffers_with_vt<I>(
    materials: &MaterialParameterBuffers,
    executions: &NativeExecutionTableBuffers,
    texture_bindings: &NativeMaterialTextureBindings,
    runtime: &prism_render_runtime::RenderRuntime<I>,
    vt_owner: Option<&NativeMaterialVt<I::Device>>,
) -> Option<(
    LightingCompositeMaterialBuffers,
    std::sync::Arc<MaterialFrameSnapshotBundle>,
    crate::lighting_gpu::LightingCompositeMaterialResourceIds,
)>
where
    I: prism_render_driver::Instance + 'static,
    I::Device: Send + Sync + 'static,
{
    let material_snapshot = materials.snapshot()?;
    let execution_snapshot = executions.snapshot()?;
    if !native_execution_tables_are_valid(
        execution_snapshot.plan_rows(),
        execution_snapshot.program_rows(),
    ) {
        return None;
    }
    if texture_bindings.device_generation() != runtime.device_generation() {
        return None;
    }
    let vt_owner = match vt_owner {
        Some(owner) => owner,
        None => return None,
    };
    let publication_generation = vt_owner.publication_generation();
    if publication_generation == 0 {
        return None;
    }
    let binding = match vt_owner.active_binding(runtime).ok().flatten() {
        Some(binding) => binding,
        None => return None,
    };
    let lease = binding.frame_lease(publication_generation);
    let bundle = match MaterialFrameSnapshotBundle::new_with_vt(
        material_snapshot,
        execution_snapshot,
        lease,
    ) {
        Ok(bundle) => bundle,
        Err(_) => return None,
    };
    let material_snapshot = bundle.material();
    let execution_snapshot = bundle.execution();
    let vt = bundle.vt()?;
    let vt_page_table_size_bytes = u64::from(vt_owner.config().max_entries.max(1)) * 16;
    let bindings = LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: bundle.version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: vt.publication_generation(),
        texture_binding_version: texture_bindings.material_version(),
        texture_image_version: texture_bindings.image_version(),
    };
    let resources = crate::lighting_gpu::LightingCompositeMaterialResourceIds {
        headers: material_snapshot.headers(),
        parameters: material_snapshot.parameters(),
        execution_plans: execution_snapshot.plan_buffer(),
        execution_programs: execution_snapshot.program_buffer(),
        optical_programs: execution_snapshot.optical_program_buffer(),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: execution_snapshot.optical_node_buffer(),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        texture_rows: material_snapshot.textures(),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        vt_page_table: vt.page_table(),
        vt_page_table_size_bytes,
        vt_config: vt.config(),
        vt_config_size_bytes: 32,
        vt_atlas_view: vt.atlas_view(),
        vt_sampler: vt.sampler(),
        device_generation: vt.device_generation(),
        publication_generation: vt.publication_generation(),
        material_version: bundle.version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: vt.publication_generation(),
        texture_binding_version: texture_bindings.material_version(),
        texture_image_version: texture_bindings.image_version(),
    };
    Some((bindings, std::sync::Arc::new(bundle), resources))
}

#[cfg(test)]
mod composite_material_admission_tests {
    use super::*;

    #[test]
    fn missing_one_canonical_snapshot_rejects_the_composite_pair() {
        let instance = prism_render_driver_null::NullInstance::new();
        let adapter = instance
            .request_adapter(&prism_render_driver::RequestAdapterOptions::default())
            .expect("the null backend always has an adapter");
        let device = instance
            .create_device(&adapter, &prism_render_driver::DeviceDescriptor::default())
            .expect("the null backend always creates a device")
            .0;
        let material_buffers = MaterialParameterBuffers::new_owned(
            std::sync::Arc::new(device),
            2,
            64,
            8,
            prism_render_driver::BufferUsages::NONE,
        );
        let execution_buffers = NativeExecutionTableBuffers::new();
        assert!(material_buffers.snapshot().is_some());
        assert!(execution_buffers.snapshot().is_none());
        assert!(composite_material_buffers(&material_buffers, &execution_buffers).is_none());
    }
}

impl FrameExecutionTrace {
    fn begin(
        &mut self,
        record: &RenderRecord,
        visibility_work_items: u64,
        inputs: &crate::ExtractedLightingInputs,
    ) {
        self.frame_index = record.frame_index;
        self.journal_snapshot = inputs.journal_snapshot;
        self.visibility_work_items = visibility_work_items;
        self.gi_candidates = inputs
            .gi_candidates
            .iter()
            .map(|batch| batch.len() as u64)
            .sum();
        self.graph = None;
        self.surface_graph = None;
        self.outcome = FrameExecutionOutcome::NotRun;
    }

    fn assert_input_parity(&self, record: &RenderRecord, inputs: &crate::ExtractedLightingInputs) {
        assert_eq!(
            self.frame_index, record.frame_index,
            "scene and lighting inputs must belong to the extracted frame"
        );
        assert_eq!(
            self.journal_snapshot, inputs.journal_snapshot,
            "lighting journal must be the snapshot consumed by this frame"
        );
    }
}

fn classify_window_outcome(submitted: u64, skipped: u64, failed: u64) -> FrameExecutionOutcome {
    match (submitted != 0, skipped != 0, failed != 0) {
        (true, false, false) => FrameExecutionOutcome::Presented,
        (false, true, false) => FrameExecutionOutcome::Skipped,
        (false, false, true) => FrameExecutionOutcome::Failed,
        (false, false, false) => FrameExecutionOutcome::NotRun,
        _ => FrameExecutionOutcome::Mixed,
    }
}

/// The one-way extract step: publish the main world's render intent.
///
/// Runs once per frame, before the render sub-app updates, with
/// `(main_world, render_world)`. It reads the main world's [`RenderIntent`] and
/// writes a [`RenderRecord`] into the render world, advancing the record's
/// `frame_index` so the feed is observable.
///
/// The contract is one-way (design §21): it reads the main world and writes only
/// the render world, and the main world's authoritative state is never mutated
/// here. Only the small [`RenderRecord`] is touched — the render world's GPU
/// resources (the runtime and the target) are left alone, so the device and its
/// textures survive every extract.
pub(crate) fn extract_render_record(main: &mut World, render: &mut World) {
    let viewport = main
        .get_resource::<RenderIntent>()
        .copied()
        .unwrap_or_default()
        .viewport;
    let frame_index = render
        .get_resource::<RenderRecord>()
        .map_or(1, |record| record.frame_index.saturating_add(1));
    render.insert_resource(RenderRecord::new(viewport, frame_index));
}

/// Runs the render sub-app's GPU startup, then its [`Render`] schedule, as part
/// of its frame.
///
/// The sub-app's per-frame loop drives the fixed core phases; a dedicated render
/// schedule would otherwise never run, so this exclusive system — registered in
/// the render sub-app's `Last` phase — runs it explicitly. It is the render
/// world's analogue of the main loop calling into a render schedule, and it is
/// what makes a single `App::update` produce exactly one rendered frame.
///
/// [`RenderStartup`] runs first (once per device): a plugin registered its GPU
/// resources from any plugin, in any order, and they must exist before the first
/// frame reads them.
pub(crate) fn drive_render_schedule<I>(world: &mut World)
where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    world.init_resource::<crate::target::TextureTargetRegistry<I::Device>>();
    if crate::recovery::recover_before_render::<I>(world) {
        return;
    }
    ensure_render_startup(world);
    crate::fabric_frame::ensure_native_render_fabric::<I>(world);
    let frame_start = Instant::now();
    world.run_schedule(Render);
    let frame_index = world
        .get_resource::<RenderRecord>()
        .map_or(0, |record| record.frame_index);
    let runtime_telemetry = world
        .get_resource::<RenderRuntimeResource<I>>()
        .map(|runtime| runtime.runtime().telemetry());
    if let Some(stats) = world.get_resource_mut::<RenderFrameStats>() {
        stats.record_cpu_frame(frame_index, frame_start.elapsed());
        if let Some(telemetry) = runtime_telemetry {
            stats.record_runtime_telemetry(telemetry);
        }
    }
}

/// Drops the frame's queued draws once they have been recorded.
///
/// Runs in [`RenderSystems::Cleanup`], after the record stage. Draw queues are
/// transient and must not be replayed, while [`SurfaceViewQueues`] is the
/// published admission snapshot consumed after the render schedule returns.
/// The next queue stage replaces that snapshot, and recovery/failure paths
/// publish an explicit empty or failed snapshot when old bindings are unsafe.
pub(crate) fn clear_queues(mut queues: ResMut<crate::RenderQueues>) {
    queues.clear();
}

/// Drains completed asynchronous pipeline compiles before the queue stage
/// specializes this frame's draws.
///
/// The worker owns a shareable device handle; the cache owns the request state.
/// Polling here keeps the render schedule single-threaded from the ECS point of
/// view while moving the expensive `create_render_pipeline` call off it.
pub(crate) fn pump_pipeline_compiles<I>(
    mut specializer: ResMut<crate::MeshPipelineSpecializer>,
    runtime: Res<RenderRuntimeResource<I>>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    specializer.pump(runtime.runtime().device());
}

/// The render system: record and submit one frame through the RHI runtime.
///
/// Registered in the [`Render`] schedule, it reads the extracted
/// [`RenderRecord`], resizes the frame target if the main world asked for a new
/// size, records a frame graph, and submits it under the runtime's
/// frames-in-flight bound. Every outcome is published to [`RenderFrameStats`] so
/// the work is observable from outside the render world.
///
/// An empty viewport (a minimized or zero-sized frame) is a successful no-op:
/// nothing is recorded and the frame is counted as skipped.
pub(crate) fn execute_frame<I>(
    record: Res<RenderRecord>,
    // `scene` rides in this tuple rather than as its own parameter: the ECS
    // implements `SystemParamFunction` for at most twelve parameters and this
    // system already used twelve.
    //
    // Caster geometry layouts: the shadow pass specializes one depth-only
    // pipeline per mesh vertex layout, which only the registry can resolve.
    (queues, mut cameras, mut camera_targets, mut texture_targets, scene): (
        Res<crate::RenderQueues>,
        ResMut<crate::SurfaceViewQueues>,
        ResMut<crate::surface_view_targets::SurfaceViewTargets<I::Device>>,
        ResMut<crate::target::TextureTargetRegistry<I::Device>>,
        Res<crate::SceneRegistry>,
    ),
    functions: Res<crate::DrawFunctions>,
    runtime: Res<RenderRuntimeResource<I>>,
    plan: Res<LightingPlanState>,
    inputs: Res<crate::ExtractedLightingInputs>,
    lighting_gpu: Res<LightingGpuState<I>>,
    mut offscreen: OffscreenFrameTargets,
    (execution, vt_owner, mut aov_capture): (
        FrameExecutionResources,
        Option<Res<'_, NativeMaterialVt<I::Device>>>,
        Option<ResMut<'_, crate::aov::AovCapture>>,
    ),
    requests: Res<crate::WindowRenderRequests<I>>,
    overrides: Res<crate::WindowRenderQueues>,
    mut windows: ResMut<crate::WindowRenderTargets<I>>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let mut trace_gpu = execution.trace_gpu;
    let mut stats = execution.stats;
    let mut native_frame = execution.native_frame;
    let mut fabric_device = execution.fabric_device;
    let mut taa_history = execution.taa_history;
    let mut live_taa_keys = BTreeSet::new();
    let fabric_frame = execution.fabric_frame;
    let particle = execution.particle;
    let particle_status = execution.particle_status;
    let ember = execution.ember;
    let ember_external = execution.ember_external;
    let ember_status = execution.ember_status;
    // Cell receivers are opt-in per world; without the flag the frame publishes
    // the material table and records no cell pass, i.e. the path this system had
    // before the cell route existed.
    let gi_cells_enabled = execution.gi_cells.is_some_and(|admission| admission.0);
    // Denoise filters *cell* radiance, so it only means something when the cell
    // route is on: the switch is read unconditionally and then folded, which
    // keeps "denoise without cells" from being a silent no-op with a stale
    // reading in the composite.
    let gi_denoise_enabled =
        gi_cells_enabled && execution.gi_denoise.is_some_and(|admission| admission.0);
    native_frame.begin(record.frame_index);
    native_frame.observe_completion(runtime.runtime().completed_value());
    let material_admission = composite_material_buffers_with_vt(
        &execution.material_buffers,
        &execution.execution_buffers,
        &execution.material_texture_bindings,
        runtime.runtime(),
        vt_owner.as_deref(),
    );
    lighting_gpu.set_composite_material_resources(
        material_admission
            .as_ref()
            .map(|(_, _, resources)| *resources),
    );
    lighting_gpu.set_composite_texture_owner(
        material_admission
            .as_ref()
            .and_then(|_| execution.material_texture_bindings.snapshot()),
    );
    let material_admitted = material_admission.is_some();
    let material_binding = material_admission.map(|(bindings, owner, _)| (bindings, owner));
    let direct_texture_owner = execution.material_texture_bindings.snapshot();
    let material_evaluator = material_binding.as_ref().map(|(_, owner)| {
        crate::lighting_trace_gpu::NativeGiMaterialEvaluatorInput::from_material_bundle(owner)
            .with_direct_textures(direct_texture_owner.clone())
    });
    let mut frame_texture_imports = (*execution.frame_texture_imports).clone();
    if material_admitted
        && let Some(owner) = vt_owner.as_deref()
        && let Ok(Some(binding)) = owner.active_binding(runtime.runtime())
    {
        frame_texture_imports.set(binding.atlas_import());
        frame_texture_imports.retain_owner(binding.external_owner());
    }
    stats
        .execution_trace
        .begin(&record, queues.len() as u64, &inputs);
    stats.execution_trace.assert_input_parity(&record, &inputs);
    stats.surface_view_error = None;
    stats.surface_view_output_rejections.clear();
    stats.surface_view_target_rejections.clear();
    let camera_error = if let Some(error) = cameras.error() {
        Some(crate::stats::SurfaceViewExecutionError::QueuePreparation(
            error,
        ))
    } else if !cameras.is_ready()
        || cameras.frame_index != record.frame_index
        || cameras.device_generation != runtime.runtime().device_generation()
    {
        Some(crate::stats::SurfaceViewExecutionError::StaleQueues)
    } else {
        None
    };
    if let Some(error) = camera_error {
        stats.surface_view_error = Some(error);
        stats.frames_failed += 1;
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.admission_failed_with("surface view queue admission failed");
        return;
    }
    stats.fabric_frame_error =
        crate::fabric_frame::admit_render_fabric_frame(fabric_frame.as_deref(), record.frame_index)
            .err();
    stats.lighting_input_error = None;
    stats.lighting_upload_error = None;
    stats.ember_graphs_updated = stats
        .ember_graphs_updated
        .saturating_add(u64::from(ember_status.updated_graphs));
    stats.ember_graphs_preserved = stats
        .ember_graphs_preserved
        .saturating_add(u64::from(ember_status.preserved_graphs));
    stats.ember_initial_failures = stats
        .ember_initial_failures
        .saturating_add(u64::from(ember_status.initial_failures));
    stats.ember_prepare_error = ember_status.error_kind;
    stats.ember_prepare_outcome = ember_status.outcome;
    if stats.fabric_frame_error.is_some() {
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.admission_failed_with("render Fabric frame admission failed");
        return;
    }
    if particle_status.error.is_some() {
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.admission_failed_with("particle frame admission failed");
        return;
    }
    if ember_status.fatal {
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.admission_failed_with("Ember frame admission failed");
        return;
    }
    // Emitter-local adaptation rejections remain observable on `inputs` but
    // do not abort the frame; only a snapshot-wide extraction error is fatal.
    stats.lighting_input_error = inputs.light_scene_error;
    if inputs.light_scene_error.is_some() {
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.admission_failed_with("lighting input admission failed");
        return;
    }
    native_frame.admitted(
        fabric_frame
            .as_deref()
            .expect("a frame without a Fabric admission error must be present")
            .frame(),
    );
    let runtime = runtime.runtime();
    // AOV capture is off unless the plugin was given an output path; when it is
    // absent every composite below runs the historical pipeline unchanged.
    let mut aov_capture = aov_capture.as_deref_mut();
    if let Some(aov) = aov_capture.as_deref_mut() {
        aov.begin_frame();
    }
    texture_targets.collect_completed();
    texture_targets.recover(runtime);
    use crate::surface_view_targets::{SurfaceViewOutput, SurfaceViewTargetKey};
    let mut outputs: Vec<_> = requests.render_outputs().map_or_else(
        || vec![(SurfaceViewOutput::Offscreen(0), record.viewport)],
        |outputs| {
            outputs
                .into_iter()
                .map(|(id, viewport)| (SurfaceViewOutput::Window(id), viewport))
                .collect()
        },
    );
    outputs.extend(texture_targets.iter(runtime).map(|(handle, target)| {
        (
            SurfaceViewOutput::Offscreen(handle.route_id()),
            target.viewport(),
        )
    }));
    let mut desired = Vec::new();
    let primary = requests.primary_window();
    for (output, viewport) in outputs {
        if viewport.is_empty() {
            continue;
        }
        for camera in cameras.iter() {
            if !camera_target_matches_output(camera.surface.target, output, primary) {
                continue;
            }
            if surface_view_fits(&camera.surface, viewport) {
                let extent = crate::surface_view_targets::surface_view_render_extent(
                    camera.surface.viewport,
                    camera.surface.resolution_scale,
                );
                desired.push(SurfaceViewTargetKey::new(camera.camera(), output, extent));
            } else {
                stats.surface_view_output_rejections.push(
                    crate::stats::SurfaceViewOutputRejection {
                        camera: camera.camera(),
                        output,
                        viewport: camera.surface.viewport,
                        output_viewport: viewport,
                    },
                );
            }
        }
    }
    for camera in cameras.iter() {
        let routed = match camera.surface.target {
            prism_camera::RenderTarget::PrimaryWindow => {
                primary.is_some() || requests.render_outputs().is_none()
            }
            prism_camera::RenderTarget::Window(id) => requests
                .render_outputs()
                .is_some_and(|outputs| outputs.iter().any(|(window, _)| window.0 == id)),
            prism_camera::RenderTarget::Texture(id) => {
                (requests.render_outputs().is_none() && id == 0)
                    || texture_targets.resolve(runtime, id).is_some()
            }
        };
        if !routed {
            stats
                .surface_view_target_rejections
                .push(crate::stats::SurfaceViewTargetRejection {
                    camera: camera.camera(),
                    target: camera.surface.target,
                });
        }
    }
    if let Err(error) = camera_targets
        .collect_retired(|target, device, generation| {
            lighting_gpu.evict_target(target, device, generation)
        })
        .and_then(|_| {
            camera_targets.reconcile(runtime, &desired, |target, device, generation| {
                lighting_gpu.evict_target(target, device, generation)
            })
        })
    {
        stats.surface_view_error = Some(crate::stats::SurfaceViewExecutionError::Target(error));
        stats.frames_failed += 1;
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        // Target reconciliation is part of surface-view admission. If a
        // completion barrier is unconfirmed, no graph was built or submitted;
        // preserve the admission-failure phase so callers can retry without
        // mistaking this for a post-recording GPU failure.
        native_frame.admission_failed_with("surface view target reconciliation failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    // Screen-cell receivers lag one frame by construction: this frame's cells are
    // only readable after its submit, so the frame that *publishes* cells is the
    // one after the frame that *built* them. A frame with no completed reading
    // publishes the material table through the unchanged path.
    let extent = runtime.extent();
    let light_cells = gi_cells_enabled
        .then(|| lighting_gpu.poll_gi_cells(runtime.device_generation()))
        .flatten()
        .and_then(|samples| {
            crate::lighting_gpu::GiCellSurfaces::from_samples(
                &samples,
                crate::lighting_gpu::GiCellGrid::for_extent(extent.width, extent.height),
            )
        });
    let prepared = match light_cells.as_ref() {
        Some(cells) => lighting_gpu.prepare_with_gi_cells(
            &plan.plan,
            &inputs,
            Some(cells),
            gi_denoise_enabled,
            record.frame_index,
            runtime,
        ),
        None => lighting_gpu.prepare(&plan.plan, &inputs, record.frame_index, runtime),
    };
    if let Err(error) = prepared {
        stats.lighting_upload_error = Some(error);
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("lighting resource preparation failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    stats.lighting_upload_error = None;
    let lighting_available = lighting_gpu.pass(&plan.plan).is_some();
    if lighting_available && material_binding.is_none() {
        stats.surface_view_error =
            Some(crate::stats::SurfaceViewExecutionError::MaterialSnapshotUnavailable);
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("canonical material snapshot is unavailable");
        cameras.invalidate_after_execution_failure();
        return;
    }
    if let Some((_, owner)) = material_binding.as_ref() {
        frame_texture_imports.retain_owner(owner.external_owner());
    }
    if let Some(owner) = direct_texture_owner {
        frame_texture_imports.retain_owner(owner);
    }
    let composite_material_bindings = material_binding.as_ref().map(|(bindings, _)| *bindings);
    let lighting_pass_required = lighting_available && composite_material_bindings.is_some();
    let registered_response_wgsl = material_binding.as_ref().map(|(_, owner)| {
        std::sync::Arc::<str>::from(owner.execution().registered_response_wgsl())
    });
    let lighting_plan_pass = lighting_gpu.pass(&plan.plan);
    let material_evaluator = material_evaluator.and_then(|evaluator| {
        lighting_plan_pass.filter(|pass| pass.run_gi).map(|pass| {
            let evaluator = evaluator
                .with_scene_lighting(&inputs)
                .with_lobe_sample_budget(pass.lobe_sample_budget)
                .with_camera_view(pass.camera_view);
            // The atlas is published in the same frame graph before the trace
            // (see `frame.rs`), so a hit point can be tested against the map the
            // composite is about to sample. A frame with no live map keeps the
            // historical suffix: publishing an empty block would claim a shadow
            // capability the frame does not have. The atlas view and the plan
            // are admitted together for the same reason — a block whose
            // matrices address layers that were never rendered would shadow
            // against whatever the atlas happened to hold.
            match (pass.shadow_texture, lighting_gpu.shadow().atlas_view_and_sampler()) {
                (Some(_), Some((atlas, sampler))) if pass.shadow_plan.is_active() => evaluator
                    .with_frame_shadow(pass.shadow_plan)
                    .with_shadow_atlas(atlas, sampler),
                _ => evaluator,
            }
        })
    });
    // Resolve only after this frame's complete desired set was reconciled.
    // Retained targets from a rejected resize are never receiver-view inputs.
    let receiver_context =
        inputs
            .trace_scene
            .as_ref()
            .and_then(|input| match &input.receiver_footprints {
                crate::LightingReceiverFootprints::Explicit(_) => None,
                crate::LightingReceiverFootprints::NativeView { reference_camera } => {
                    Some(crate::LightingReceiverContext {
                        view: resolve_lighting_receiver_view(
                            *reference_camera,
                            &desired,
                            record.frame_index,
                            runtime.device_generation(),
                            |key| {
                                let camera = cameras.get(key.camera)?;
                                let target = camera_targets.get(runtime, key)?;
                                Some((camera.surface, target.viewport()))
                            },
                        ),
                        material_indices: &inputs.surface_material_indices,
                    })
                }
            });
    let trace_device: std::sync::Arc<dyn prism_render_driver::RenderDevice + Send + Sync> =
        runtime.device_handle();
    // One trace request per camera view. Every lit view owns its ray batch, its
    // candidate build and its GI output; the published scene snapshot and the
    // receiver list stay frame-global because the host still publishes one
    // receiver set per frame (per-view receiver publication is separate work).
    let gi_revision = inputs
        .trace_scene
        .as_ref()
        .map_or(0, |input| input.radiance_revision);
    let mut view_keys: Vec<(_, crate::lighting_trace_gpu::GiViewKey)> = Vec::new();
    for camera in cameras.iter() {
        let entity = camera.camera();
        if view_keys.iter().any(|(existing, _)| *existing == entity) {
            continue;
        }
        view_keys.push((
            entity,
            crate::lighting_trace_gpu::GiViewKey::new(entity, gi_revision),
        ));
    }
    let trace_scene = (plan.plan.candidate_source == GiCandidateSource::SoftwareBvhGpu)
        .then_some(inputs.trace_scene.as_ref())
        .flatten();
    // A cell frame traces the same snapshot against a different receiver set: the
    // packed BVH and the radiance table do not describe receivers, so only the
    // identities and the per-receiver ray budget change. The footprint producer
    // is replaced with "unknown" for every cell, because a differential measured
    // on a material receiver does not describe a screen cell.
    let cell_trace_scene = light_cells.as_ref().and_then(|cells| {
        trace_scene.map(|scene| {
            scene.with_cell_receivers(
                cells.surface_ids.clone(),
                crate::lighting_gpu::GI_MAX_RAYS_PER_CELL,
            )
        })
    });
    let trace_scene = cell_trace_scene.as_ref().or(trace_scene);
    let trace_surfaces: &[crate::LightingSurfaceInput] = match &light_cells {
        Some(cells) => &cells.surfaces,
        None => &inputs.surfaces,
    };
    // A cell has no canonical material slot: the footprint producer only needs an
    // index to complete its cache key, so every cell shares the default slot and
    // its derivative comes from geometry, not from a material lookup.
    let cell_material_indices: Vec<u32> = light_cells
        .as_ref()
        .map(|cells| vec![0; cells.surfaces.len()])
        .unwrap_or_default();
    let receiver_context = match light_cells.as_ref() {
        Some(_) => receiver_context.map(|context| crate::LightingReceiverContext {
            material_indices: &cell_material_indices,
            ..context
        }),
        None => receiver_context,
    };
    let candidate_target = lighting_plan_pass
        .filter(|pass| pass.run_gi)
        .map(crate::lighting_gpu::LightingGpuPass::gi_candidate_target);
    let mut trace_requests: Vec<crate::lighting_trace_gpu::GiViewRequest<'_>> = view_keys
        .iter()
        .map(|(_, key)| crate::lighting_trace_gpu::GiViewRequest {
            key: *key,
            input: trace_scene,
            surfaces: trace_surfaces,
            candidate_target,
            receiver_context,
        })
        .collect();
    if trace_requests.is_empty() && (trace_scene.is_some() || receiver_context.is_some()) {
        // A frame with no camera views still has to validate the published
        // trace snapshot and its receiver coverage: failing closed is a frame
        // property, not a per-view one. The implicit view owns no output, so
        // it can only report a status and never dispatches.
        trace_requests.push(crate::lighting_trace_gpu::GiViewRequest {
            key: crate::lighting_trace_gpu::GiViewKey::IMPLICIT,
            input: trace_scene,
            surfaces: trace_surfaces,
            candidate_target,
            receiver_context,
        });
    }
    let frame_trace = trace_gpu.prepare_views(crate::lighting_trace_gpu::GiFrameInput {
        views: &trace_requests,
        frame_index: record.frame_index,
        device_generation: runtime.device_generation(),
        device: trace_device,
        queue: runtime.queue(),
        material_evaluator,
        budget: crate::lighting_trace_gpu::GiViewBudget::default(),
    });
    if lighting_plan_pass.is_some_and(|pass| pass.run_gi) {
        let lanes: Vec<_> = view_keys.iter().map(|(_, key)| *key).collect();
        lighting_gpu.prepare_view_lanes(&lanes, runtime);
        // GI history survives camera motion (radiance is a surface property)
        // but not a new scene lineage, a committed scene mutation, or a changed
        // radiance table: reuse across any of those would keep shading a surface
        // with irradiance that no longer describes it.
        let gi_epochs = prism_render_architecture::history::HistoryEpochs {
            scene: inputs.light_scene_identity,
            lighting: inputs.light_scene_epoch,
            material: gi_revision,
            origin: 0,
        };
        lighting_gpu.reconcile_gi_history_epochs(&lanes, gi_epochs, runtime);
    }
    let mut view_recorders: std::collections::BTreeMap<
        crate::lighting_trace_gpu::GiViewKey,
        crate::lighting_trace_gpu::TraceGraphRecorder,
    > = std::collections::BTreeMap::new();
    for view in &frame_trace.views {
        if let Some(recorder) = view.recorder.clone() {
            view_recorders.insert(view.key, recorder);
        }
    }
    let trace = view_recorders.values().next().cloned();
    if plan.plan.candidate_source == GiCandidateSource::SoftwareBvhGpu
        && lighting_plan_pass.is_some_and(|pass| pass.run_gi)
        && trace.is_none()
    {
        stats.frames_failed += 1;
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("GPU trace preparation failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    // Every registered texture output gets its own graph and receipt. It is
    // intentionally independent from the window presentation path and the
    // legacy default offscreen output.
    let registered: Vec<_> = texture_targets
        .iter(runtime)
        .map(|(handle, target)| (handle, *target))
        .collect();
    for (handle, output_target) in registered {
        let selected: Vec<_> = cameras
            .iter()
            .filter(|camera| {
                camera.surface.target == prism_camera::RenderTarget::Texture(handle.route_id())
                    && surface_view_fits(&camera.surface, output_target.viewport())
            })
            .collect();
        if selected.is_empty() {
            continue;
        }
        // A lit texture output composites exactly one camera view. Rejecting
        // here, before any per-view work, keeps the failure diagnosable: the
        // NaN sentinel this used to hand the lighting plan failed inside
        // `target_pass`'s finite check and surfaced only as "graph admission
        // failed".
        let output_view_position = match texture_output_view_position(
            selected.iter().map(|camera| camera.surface.view_position),
        ) {
            Ok(position) => position,
            Err(cameras) if lighting_pass_required => {
                texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                    handle,
                    frame_index: record.frame_index,
                    submission: None,
                    pass_count: 0,
                    submitted: false,
                    texture: output_target.texture(),
                    view: output_target.view(),
                    extent: output_target.viewport().extent(),
                    format: output_target.format(),
                });
                stats.surface_view_error = Some(
                    crate::stats::SurfaceViewExecutionError::MultiCameraTextureOutput {
                        cameras,
                        texture: handle.route_id(),
                    },
                );
                stats.frames_failed = stats.frames_failed.saturating_add(1);
                native_frame
                    .failed_with(texture_output_admission_message(cameras, handle.route_id()));
                continue;
            }
            // Without a composite lighting pass nothing consumes the
            // position: the per-view passes already wrote their viewports.
            Err(_) => [f32::NAN; 3],
        };
        let upscaler = camera_targets.ensure_upscaler(runtime);
        let Some((upscale_pipeline, upscale_bindings)) = upscaler else {
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
            stats.frames_failed = stats.frames_failed.saturating_add(1);
            native_frame.failed_with("registered target upscaler admission failed");
            continue;
        };
        // The lighting variant is decided once for the whole graph, not per
        // pass: the surface-view graph admits every pass of an output only when
        // they share `composite_pipeline`, so a per-view AOV decision would make
        // the frame fail with `InconsistentLighting`. `frame_aov` is that one
        // decision — the same stack for the canonical pass and every view pass,
        // or `None` for all of them.
        let output_extent = output_target.viewport();
        let views_cover_output = selected.iter().all(|camera| {
            let extent = crate::surface_view_targets::surface_view_render_extent(
                camera.surface.viewport,
                camera.surface.resolution_scale,
            );
            (extent.width, extent.height) == (output_extent.width, output_extent.height)
        });
        let frame_aov = aov_capture.as_deref_mut().and_then(|capture| {
            capture.begin_output(
                runtime.device(),
                runtime.device_generation(),
                crate::aov::OutputShape {
                    width: output_extent.width,
                    height: output_extent.height,
                    lit_views: selected.len(),
                    views_cover_output,
                },
            )
        });
        let lighting_pass_error = std::cell::Cell::new(false);
        let mut view_inputs = Vec::with_capacity(selected.len());
        let mut view_traces = Vec::with_capacity(selected.len());
        // A view traces and dispatches GI once per graph: a second target of
        // the same camera composites from the same view output instead of
        // repeating the recipe.
        let mut claimed_views: Vec<crate::lighting_trace_gpu::GiViewKey> = Vec::new();
        for camera in &selected {
            let extent = crate::surface_view_targets::surface_view_render_extent(
                camera.surface.viewport,
                camera.surface.resolution_scale,
            );
            let key = SurfaceViewTargetKey::new(
                camera.camera(),
                SurfaceViewOutput::Offscreen(handle.route_id()),
                extent,
            );
            let Some(target) = camera_targets.get(runtime, key) else {
                continue;
            };
            let view_key = view_keys
                .iter()
                .find_map(|(entity, view_key)| (*entity == camera.camera()).then_some(*view_key));
            let already_claimed =
                view_key.is_some_and(|view_key| claimed_views.contains(&view_key));
            if let Some(view_key) = view_key {
                if !already_claimed {
                    claimed_views.push(view_key);
                }
            }
            let recorder = if already_claimed {
                None
            } else {
                view_key.and_then(|view_key| view_recorders.get(&view_key).cloned())
            };
            let lighting = composite_material_bindings
                .as_ref()
                .copied()
                .and_then(|bindings| {
                    let admitted = match (view_key, recorder.as_ref()) {
                        // Every admitted view reads its own output lane, even
                        // when a sibling target already dispatched this view's
                        // recipe.
                        (Some(view_key), _) => lighting_gpu.target_pass_for_view(
                            &plan.plan,
                            view_key,
                            target,
                            runtime,
                            camera.surface.view_position,
                            bindings,
                            registered_response_wgsl.as_deref(),
                            frame_aov.as_ref(),
                        ),
                        // A view-less target is the canonical composite, so it is
                        // the pass that can carry the AOV planes; a view target
                        // only has the plain pipeline.
                        _ => crate::aov::AovCapture::composite_pass(
                            &*lighting_gpu,
                            &plan.plan,
                            target,
                            runtime,
                            camera.surface.view_position,
                            bindings,
                            registered_response_wgsl.as_deref(),
                            aov_capture.as_deref_mut(),
                        ),
                    };
                    match admitted {
                        Some(pass) => Some(pass),
                        None if lighting_pass_required => {
                            lighting_pass_error.set(true);
                            None
                        }
                        None => None,
                    }
                });
            // A view with no trace of its own cannot admit the GI recipe: the
            // graph would record a dispatch whose host trace is missing. It
            // degrades to direct-only and stays visible in the view
            // diagnostics instead of silently reading another view's output.
            let mut lighting = lighting;
            if let Some(pass) = lighting.as_mut() {
                let needs_host_trace =
                    pass.run_gi && plan.plan.candidate_source == GiCandidateSource::SoftwareBvhGpu;
                if already_claimed || (needs_host_trace && recorder.is_none()) {
                    pass.run_gi = false;
                }
            }
            // Only a view whose pass actually runs GI keeps a trace: handing a
            // trace to a pass with `run_gi == false` would make the graph count
            // a dispatch that never happens.
            let traces_gi = lighting.is_some_and(|pass| pass.run_gi);
            view_traces.push(if traces_gi { recorder } else { None });
            view_inputs.push(frame::SurfaceViewGraphInput {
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
        if lighting_pass_error.get() {
            texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                handle,
                frame_index: record.frame_index,
                submission: None,
                pass_count: 0,
                submitted: false,
                texture: output_target.texture(),
                view: output_target.view(),
                extent: output_target.viewport().extent(),
                format: output_target.format(),
            });
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
            stats.frames_failed = stats.frames_failed.saturating_add(1);
            native_frame.failed_with("registered target lighting pass admission failed");
            continue;
        }
        if view_inputs.is_empty() {
            continue;
        }
        let lighting_pass = composite_material_bindings
            .as_ref()
            .copied()
            .and_then(|bindings| {
                crate::aov::AovCapture::composite_pass(
                    &*lighting_gpu,
                    &plan.plan,
                    &output_target,
                    runtime,
                    output_view_position,
                    bindings,
                    registered_response_wgsl.as_deref(),
                    aov_capture.as_deref_mut(),
                )
            });
        if lighting_pass_required && lighting_pass.is_none() {
            texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                handle,
                frame_index: record.frame_index,
                submission: None,
                pass_count: 0,
                submitted: false,
                texture: output_target.texture(),
                view: output_target.view(),
                extent: output_target.viewport().extent(),
                format: output_target.format(),
            });
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
            stats.frames_failed = stats.frames_failed.saturating_add(1);
            native_frame.failed_with("registered target lighting pass admission failed");
            continue;
        }
        let shadow_context = frame::ShadowGraphContext {
            device: runtime.device(),
            registry: &scene,
            resources: lighting_gpu.shadow(),
        };
        let mut prepared = match frame::prepare_surface_view_graph_with_view_traces(
            &output_target,
            &queues,
            &functions,
            lighting_pass,
            &mut view_traces,
            &view_inputs,
            &frame_texture_imports,
            fabric_frame.as_deref(),
            Some(&mut fabric_device),
            crate::TaaOutput::Texture(handle.route_id()),
            Some(shadow_context),
        ) {
            Ok(prepared) => prepared,
            Err(error) => {
                if let frame::SurfaceViewGraphError::FabricIdentity(fabric_error) = error {
                    stats.fabric_frame_error = Some(fabric_error);
                }
                texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                    handle,
                    frame_index: record.frame_index,
                    submission: None,
                    pass_count: 0,
                    submitted: false,
                    texture: output_target.texture(),
                    view: output_target.view(),
                    extent: output_target.viewport().extent(),
                    format: output_target.format(),
                });
                stats.surface_view_error =
                    Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
                stats.frames_failed = stats.frames_failed.saturating_add(1);
                native_frame.failed_with("registered target graph admission failed");
                continue;
            }
        };
        live_taa_keys.extend(prepared.taa_keys().iter().copied());
        if let Some(owner) = texture_targets.external_owner(handle) {
            prepared.retain_external_owner(owner);
        }
        let pass_count = prepared
            .stages()
            .scene_passes
            .saturating_add(prepared.stages().upscale_passes)
            .saturating_add(prepared.stages().composite_passes);
        let finalized = frame::finalize_surface_view_graph(
            prepared,
            particle.as_deref(),
            Some(&ember),
            ember_external.graph_imports(),
            record.frame_index,
            Some(runtime),
            fabric_frame.as_deref(),
            Some(&mut fabric_device),
            crate::TaaOutput::Texture(handle.route_id()),
            &mut taa_history,
        );
        let Ok((graph, _)) = finalized else {
            taa_history.cancel_output(
                crate::TaaOutput::Texture(handle.route_id()),
                record.frame_index,
            );
            texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                handle,
                frame_index: record.frame_index,
                submission: None,
                pass_count,
                submitted: false,
                texture: output_target.texture(),
                view: output_target.view(),
                extent: output_target.viewport().extent(),
                format: output_target.format(),
            });
            stats.frames_failed = stats.frames_failed.saturating_add(1);
            native_frame.failed_with("registered target graph finalization failed");
            continue;
        };
        let particle_output = particle
            .as_ref()
            .and_then(|particle| particle.graph_output_lease(&graph));
        match crate::native_frame::execute_native_graph(&mut native_frame, runtime, graph) {
            Ok(submission) => {
                // The composite has been submitted, so the plane stack holds this
                // frame's channels; copy it out and start a non-blocking readback.
                if let Some(aov) = aov_capture.as_deref_mut() {
                    aov.after_submit(runtime.device(), runtime.queue());
                }
                taa_history.mark_output_submitted(
                    crate::TaaOutput::Texture(handle.route_id()),
                    record.frame_index,
                    submission,
                );
                if let Some(output) = particle_output {
                    debug_assert!(output.confirm_submitted());
                }
                let sealed = texture_targets.seal(runtime, handle);
                if !sealed {
                    // The graph reached the queue, but without a successful
                    // lifetime seal the registry cannot truthfully publish a
                    // usable target receipt or guarantee owner retention.
                    let _ = texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                        handle,
                        frame_index: record.frame_index,
                        submission: None,
                        pass_count,
                        submitted: false,
                        texture: output_target.texture(),
                        view: output_target.view(),
                        extent: output_target.viewport().extent(),
                        format: output_target.format(),
                    });
                    stats.frames_failed = stats.frames_failed.saturating_add(1);
                    native_frame.failed_with("registered target submission bookkeeping failed");
                } else {
                    let published =
                        texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                            handle,
                            frame_index: record.frame_index,
                            submission: Some(submission),
                            pass_count,
                            submitted: true,
                            texture: output_target.texture(),
                            view: output_target.view(),
                            extent: output_target.viewport().extent(),
                            format: output_target.format(),
                        });
                    if !published {
                        stats.frames_failed = stats.frames_failed.saturating_add(1);
                        native_frame.failed_with("registered target receipt publication failed");
                        continue;
                    }
                    stats.frames_submitted = stats.frames_submitted.saturating_add(1);
                }
            }
            Err(_) => {
                taa_history.cancel_output(
                    crate::TaaOutput::Texture(handle.route_id()),
                    record.frame_index,
                );
                let _ = texture_targets.publish_receipt(crate::target::TextureTargetReceipt {
                    handle,
                    frame_index: record.frame_index,
                    submission: None,
                    pass_count,
                    submitted: false,
                    texture: output_target.texture(),
                    view: output_target.view(),
                    extent: output_target.viewport().extent(),
                    format: output_target.format(),
                });
                stats.frames_failed = stats.frames_failed.saturating_add(1);
                // The graph helper already records the exact submission error;
                // keep this branch explicit for the output receipt path.
            }
        }
    }
    let submitted_before = stats.frames_submitted;
    let skipped_before = stats.frames_skipped;
    let failed_before = stats.frames_failed;
    // Window cameras own their GI trace like every other camera view: the
    // presentation path looks each routed camera up in this map instead of
    // borrowing the frame's first recorder and gating the rest on
    // `frame_work`.
    let window_receipt = windows.drive_with_surface_views_native_and_view_traces(
        runtime,
        &requests,
        &overrides,
        &queues,
        &functions,
        lighting_available.then_some((&*lighting_gpu, &plan.plan)),
        trace.clone(),
        &view_recorders,
        particle.as_ref().map(|value| &**value),
        &mut native_frame,
        crate::presentation::SurfaceViewDriveContext {
            cameras: &cameras,
            targets: &mut camera_targets,
            frame_index: record.frame_index,
            taa_history: &mut taa_history,
            live_taa_keys: &mut live_taa_keys,
            texture_imports: &frame_texture_imports,
            composite_material_buffers: composite_material_bindings,
            registered_response_wgsl: registered_response_wgsl.clone(),
            ember: Some(&ember),
            ember_external: &ember_external,
            fabric_frame: fabric_frame.as_deref(),
            fabric_device: &mut fabric_device,
        },
        &mut stats,
    );
    taa_history.retain_live(
        &live_taa_keys,
        record.frame_index,
        runtime.device_generation(),
        runtime.completed_value(),
    );
    if window_receipt.handled {
        if let Some(submission) = window_receipt.first_submission.and_then(|submission| {
            lighting_submission_domain(runtime.device_generation()).submission(submission)
        }) {
            lighting_gpu.acknowledge_light_upload(submission);
        }
        // The cull counters are GPU-written by this submission, so the copy is
        // requested after it and read on a later frame.
        lighting_gpu.request_light_cull_overflow_readback(runtime);
        if gi_cells_enabled {
            // Cell records are written by this submission too; the host reads
            // them on a later frame and publishes them as GI receivers.
            lighting_gpu.request_gi_cell_readback(runtime);
        }
        stats.execution_trace.outcome = classify_window_outcome(
            stats.frames_submitted.saturating_sub(submitted_before),
            stats.frames_skipped.saturating_sub(skipped_before),
            stats.frames_failed.saturating_sub(failed_before),
        );
        if native_frame.submissions() == 0 {
            if stats.frames_failed.saturating_sub(failed_before) != 0 {
                native_frame.failed_with("window presentation produced no submission");
            } else {
                native_frame.skipped();
            }
        }
        native_frame.observe_completion(runtime.completed_value());
        if native_frame.phase() == crate::NativeFramePhase::Failed {
            cameras.invalidate_after_execution_failure();
        }
        return;
    }
    let viewport = record.viewport;
    stats.last_viewport = viewport;
    if viewport.is_empty() {
        stats.frames_skipped += 1;
        stats.execution_trace.outcome = FrameExecutionOutcome::Skipped;
        native_frame.skipped();
        return;
    }

    // The main world may have resized the frame; reallocate the target to match.
    // Drain in-flight frames first, since an outstanding frame may still read the
    // texture being replaced.
    if offscreen.target.viewport() != viewport {
        if !runtime.wait_idle() {
            stats.frames_failed += 1;
            stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
            native_frame.failed_with("offscreen resize completion was unconfirmed");
            cameras.invalidate_after_execution_failure();
            return;
        }
        offscreen.output.invalidate();
        lighting_gpu.evict_target(
            &offscreen.target,
            &runtime.device_handle(),
            runtime.device_generation(),
        );
        offscreen.target.resize(runtime.device(), viewport);
    }

    if offscreen
        .output
        .latest()
        .is_some_and(|frame| frame.device_generation() != runtime.device_generation())
    {
        offscreen.output.invalidate();
    }

    let display_device: std::sync::Arc<dyn prism_render_driver::RenderDevice + Send + Sync> =
        runtime.device_handle();
    if offscreen
        .display
        .ensure(
            display_device,
            offscreen.target.view(),
            offscreen.target.viewport().extent(),
            runtime.device_generation(),
        )
        .is_err()
    {
        stats.frames_failed += 1;
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("offscreen display transform preparation failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    let manual_views: Vec<_> = cameras
        .iter()
        .filter(|camera| {
            matches!(
                camera.surface.target,
                prism_camera::RenderTarget::PrimaryWindow | prism_camera::RenderTarget::Texture(0)
            )
        })
        .collect();
    let manual_view_position = match manual_views.as_slice() {
        [camera] => camera.surface.view_position,
        _ => [f32::NAN; 3],
    };
    let has_offscreen_view = !manual_views.is_empty();
    // One decision for the whole graph, taken before any pass is built: the
    // canonical aggregate pass and every view pass then composite with the same
    // variant, which is what the surface-view graph admits. Capture therefore
    // serves exactly one camera view of this output; `begin_output` refuses
    // (with a reason in `last_skip`) a graph whose views each write their own
    // target, or whose view target does not cover the output extent.
    let offscreen_extent = offscreen.target.viewport();
    let views_cover_output = manual_views.iter().all(|camera| {
        let extent = crate::surface_view_targets::surface_view_render_extent(
            camera.surface.viewport,
            camera.surface.resolution_scale,
        );
        (extent.width, extent.height) == (offscreen_extent.width, offscreen_extent.height)
    });
    if let Some(capture) = aov_capture.as_deref_mut() {
        capture.begin_output(
            runtime.device(),
            runtime.device_generation(),
            crate::aov::OutputShape {
                width: offscreen_extent.width,
                height: offscreen_extent.height,
                lit_views: manual_views.len(),
                views_cover_output,
            },
        );
    }
    let lighting_pass = composite_material_bindings
        .as_ref()
        .copied()
        .and_then(|bindings| {
            crate::aov::AovCapture::composite_pass(
                &*lighting_gpu,
                &plan.plan,
                &offscreen.target,
                runtime,
                manual_view_position,
                bindings,
                registered_response_wgsl.as_deref(),
                aov_capture.as_deref_mut(),
            )
        });
    // A frame with no offscreen view is a legitimate clear-only frame: there
    // is no camera whose composite could be admitted, so a missing canonical
    // target pass is not a failure. Zero-camera frames are a valid completed
    // batch (see `surface_view_frame::tests`), and gating them here used to
    // turn every empty frame after device recovery into a failed frame.
    if lighting_pass_required && lighting_pass.is_none() && has_offscreen_view {
        stats.surface_view_error = Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("offscreen lighting pass admission failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    let upscaler = has_offscreen_view
        .then(|| camera_targets.ensure_upscaler(runtime))
        .flatten();
    let lighting_pass_error = std::cell::Cell::new(false);
    let view_inputs: Vec<_> = cameras
        .iter()
        .filter_map(|camera| {
            let target_matches = match camera.surface.target {
                prism_camera::RenderTarget::PrimaryWindow => true,
                prism_camera::RenderTarget::Window(_) => false,
                prism_camera::RenderTarget::Texture(id) => id == 0,
            };
            if !target_matches {
                return None;
            }
            let extent = crate::surface_view_targets::surface_view_render_extent(
                camera.surface.viewport,
                camera.surface.resolution_scale,
            );
            let (upscale_pipeline, upscale_bindings) = upscaler?;
            let key =
                SurfaceViewTargetKey::new(camera.camera(), SurfaceViewOutput::Offscreen(0), extent);
            let target = camera_targets.get(runtime, key)?;
            Some(frame::SurfaceViewGraphInput {
                camera: camera.camera(),
                order: camera.surface.order,
                clear: camera.surface.clear,
                viewport: camera.surface.viewport,
                exposure_stops: camera.surface.exposure_stops,
                target,
                surface: camera.surface,
                queues: &camera.queues,
                lighting: composite_material_bindings
                    .as_ref()
                    .copied()
                    .and_then(|bindings| {
                        match crate::aov::AovCapture::composite_pass(
                            &*lighting_gpu,
                            &plan.plan,
                            target,
                            runtime,
                            camera.surface.view_position,
                            bindings,
                            registered_response_wgsl.as_deref(),
                            aov_capture.as_deref_mut(),
                        ) {
                            Some(pass) => Some(pass),
                            None if lighting_pass_required => {
                                lighting_pass_error.set(true);
                                None
                            }
                            None => None,
                        }
                    }),
                upscale_pipeline,
                upscale_bindings,
            })
        })
        .collect();
    if lighting_pass_error.get() {
        stats.surface_view_error = Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
        stats.frames_failed = stats.frames_failed.saturating_add(1);
        stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
        native_frame.failed_with("surface view lighting pass admission failed");
        cameras.invalidate_after_execution_failure();
        return;
    }
    let shadow_context = frame::ShadowGraphContext {
        device: runtime.device(),
        registry: &scene,
        resources: lighting_gpu.shadow(),
    };
    let prepared = match frame::prepare_surface_view_graph_with_fabric(
        &offscreen.target,
        &queues,
        &functions,
        lighting_pass,
        trace,
        &view_inputs,
        &frame_texture_imports,
        fabric_frame.as_deref(),
        Some(&mut fabric_device),
        crate::TaaOutput::Texture(0),
        Some(shadow_context),
    ) {
        Ok(prepared) => prepared,
        Err(error) => {
            if let frame::SurfaceViewGraphError::FabricIdentity(fabric_error) = error {
                stats.fabric_frame_error = Some(fabric_error);
            }
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
            stats.frames_failed += 1;
            stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
            native_frame.failed_with("offscreen graph admission failed");
            cameras.invalidate_after_execution_failure();
            return;
        }
    };
    live_taa_keys.extend(prepared.taa_keys().iter().copied());
    let graph = frame::finalize_surface_view_graph(
        prepared,
        particle.as_ref().map(|value| &**value),
        Some(&ember),
        ember_external.graph_imports(),
        record.frame_index,
        Some(runtime),
        fabric_frame.as_deref(),
        Some(&mut fabric_device),
        crate::TaaOutput::Texture(0),
        &mut taa_history,
    )
    .and_then(|(mut graph, source)| {
        let output = offscreen
            .display
            .append(&mut graph, runtime.queue(), source)?;
        let mut stages = graph
            .blackboard()
            .get::<frame::SurfaceViewGraphStages>()
            .expect("surface graph publishes aggregate stages")
            .clone();
        stages.present_source = output;
        stages.assert_contract();
        graph.blackboard_mut().set(stages);
        Ok(graph)
    });
    let graph = match graph {
        Ok(graph) => graph,
        Err(_) => {
            taa_history.cancel_output(crate::TaaOutput::Texture(0), record.frame_index);
            stats.frames_failed += 1;
            stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
            native_frame.failed_with("offscreen graph finalization failed");
            cameras.invalidate_after_execution_failure();
            return;
        }
    };
    let single_stages = *graph
        .blackboard()
        .get::<frame::FrameGraphStages>()
        .expect("the host frame graph must publish its stage receipt");
    let stages = graph
        .blackboard()
        .get::<frame::SurfaceViewGraphStages>()
        .expect("surface graph publishes aggregate stages")
        .clone();
    stages.assert_contract();
    assert_eq!(
        stages.gi_recipes,
        lighting_pass.map_or(0, |pass| u32::from(pass.run_gi)),
        "GI graph admission must match the selected lighting pass"
    );
    stats.execution_trace.graph = Some(single_stages);
    stats.execution_trace.surface_graph = Some(stages.clone());
    let passes = graph.pass_count() as u64;
    let draws = queues.len() as u64
        + view_inputs
            .iter()
            .map(|view| view.queues.len() as u64)
            .sum::<u64>();
    let particle_output = particle
        .as_ref()
        .and_then(|particle| particle.graph_output_lease(&graph));
    match crate::native_frame::execute_native_graph(&mut native_frame, runtime, graph) {
        Ok(submission) => {
            // The composite has been submitted, so the plane stack holds this
            // frame's channels; copy it out and start a non-blocking readback.
            if let Some(aov) = aov_capture.as_deref_mut() {
                aov.after_submit(runtime.device(), runtime.queue());
            }
            taa_history.mark_output_submitted(
                crate::TaaOutput::Texture(0),
                record.frame_index,
                submission,
            );
            if let Some(output) = particle_output {
                debug_assert!(output.confirm_submitted());
            }
            seal_surface_view_submission_bookkeeping(runtime, &mut camera_targets, &mut stats);
            if let Some(submission) =
                lighting_submission_domain(runtime.device_generation()).submission(submission)
            {
                lighting_gpu.acknowledge_light_upload(submission);
            }
            lighting_gpu.request_light_cull_overflow_readback(runtime);
            if gi_cells_enabled {
                lighting_gpu.request_gi_cell_readback(runtime);
            }
            offscreen
                .output
                .publish(crate::display_transform_gpu::OffscreenOutputFrame::new(
                    offscreen
                        .display
                        .output_texture()
                        .expect("the display transform was prepared before graph construction"),
                    viewport.extent(),
                    record.frame_index,
                    submission,
                    runtime.device_generation(),
                ));
            stats.execution_trace.outcome = FrameExecutionOutcome::Submitted;
            stats.frames_submitted += 1;
            stats.passes_declared += passes;
            stats.draws_recorded += draws;
            stats.lighting_gpu_passes_recorded += u64::from(stages.lighting_dispatches);
            stats.trace_gpu_dispatches_recorded += u64::from(stages.trace_dispatches);
            stats.light_cull_passes_recorded += u64::from(stages.light_cull_passes);
            if stages.light_cull_passes != 0 {
                stats.light_cull_area_epsilon = crate::lighting_gpu::LIGHT_CULL_AREA_EPSILON;
            }
            stats.light_cull_overflow_tiles =
                lighting_gpu.poll_light_cull_overflow(runtime.device_generation());
            stats.ember_compute_passes_recorded += u64::from(stages.ember_compute_passes);
        }
        Err(_) => {
            taa_history.cancel_output(crate::TaaOutput::Texture(0), record.frame_index);
            // A compile failure is the only error `execute` can return; the
            // runtime issues no GPU work in that case, so we count the frame and
            // leave it at that. The minimal clear graph cannot cycle today, so
            // this is defensive rather than expected.
            stats.frames_failed += 1;
            stats.execution_trace.outcome = FrameExecutionOutcome::Failed;
            // The graph helper stores the concrete runtime error on the receipt.
        }
    }
    if native_frame.phase() == crate::NativeFramePhase::Failed {
        cameras.invalidate_after_execution_failure();
    }
    // A capture's readback is checked as late as this frame allows: the
    // composites above submitted this frame's planes, so a readback started by
    // an earlier frame has had the whole frame to complete. Polling here also
    // leaves the frame ending in the state the export reached, which is what an
    // operator reads back as [`crate::aov::AovStatus::Written`]. A frame rejected
    // before it reaches this point simply completes its readback a frame later.
    if let Some(aov) = aov_capture.as_deref_mut() {
        aov.poll();
    }
    native_frame.observe_completion(runtime.completed_value());
}

/// Resolve a receiver camera from the successfully reconciled, frame-local
/// desired set. The lookup must pair a validated queue surface with the actual
/// target extent from the current runtime, never a cached requested size.
/// Camera position a registered texture output composites its lighting pass
/// from.
///
/// A registered texture output is a single composite surface: the composite
/// material lighting pass takes one view position and one camera buffer, so two
/// camera views cannot share it. Returning the view count keeps the rejection
/// diagnosable instead of feeding a NaN sentinel into
/// [`LightingGpuState::target_pass`](crate::lighting_gpu::LightingGpuState),
/// whose finite check failed such a frame with an opaque graph-admission error.
fn texture_output_view_position(
    positions: impl IntoIterator<Item = [f32; 3]>,
) -> Result<[f32; 3], u32> {
    let mut positions = positions.into_iter();
    let Some(first) = positions.next() else {
        return Err(0);
    };
    let mut extra = 0u32;
    for _ in positions {
        extra += 1;
    }
    if extra == 0 {
        Ok(first)
    } else {
        Err(extra + 1)
    }
}

/// Operator-facing reason a registered texture output rejected its frame.
fn texture_output_admission_message(cameras: u32, texture: u64) -> String {
    format!(
        "registered texture {texture} composites {cameras} camera views; a lit texture output requires exactly one view"
    )
}

pub(crate) fn resolve_lighting_receiver_view(
    reference_camera: Option<prism_ecs::prelude::Entity>,
    desired: &[crate::surface_view_targets::SurfaceViewTargetKey],
    frame_index: u64,
    device_generation: u64,
    mut target: impl FnMut(
        crate::surface_view_targets::SurfaceViewTargetKey,
    ) -> Option<(crate::SurfaceView, crate::RenderViewport)>,
) -> Result<crate::LightingReceiverView, crate::ReceiverViewRejection> {
    use crate::ReceiverViewRejection;

    let camera = match reference_camera {
        Some(camera) => {
            if !desired.iter().any(|key| key.camera == camera) {
                return Err(ReceiverViewRejection::MissingCamera(camera));
            }
            camera
        }
        None => {
            let camera = desired
                .first()
                .ok_or(ReceiverViewRejection::NoEligibleView)?
                .camera;
            if desired.iter().any(|key| key.camera != camera) {
                return Err(ReceiverViewRejection::AmbiguousCameras);
            }
            camera
        }
    };

    let mut resolved: Option<crate::LightingReceiverView> = None;
    for &key in desired.iter().filter(|key| key.camera == camera) {
        let (surface, extent) =
            target(key).ok_or(ReceiverViewRejection::TargetUnavailable(camera))?;
        if surface.camera != camera
            || extent.is_empty()
            || !surface
                .clip_from_world
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        {
            return Err(ReceiverViewRejection::InvalidView);
        }
        if extent.width != key.width || extent.height != key.height {
            return Err(ReceiverViewRejection::TargetUnavailable(camera));
        }
        let extent = [extent.width, extent.height];
        if let Some(previous) = resolved.as_ref() {
            if previous.clip_from_world != surface.clip_from_world || previous.extent != extent {
                return Err(ReceiverViewRejection::AmbiguousTargets(camera));
            }
        } else {
            resolved = Some(crate::LightingReceiverView {
                camera,
                clip_from_world: surface.clip_from_world,
                extent,
                frame_index,
                device_generation,
            });
        }
    }
    resolved.ok_or(ReceiverViewRejection::NoEligibleView)
}

fn camera_target_matches_output(
    target: prism_camera::RenderTarget,
    output: crate::surface_view_targets::SurfaceViewOutput,
    primary: Option<crate::WindowId>,
) -> bool {
    use crate::surface_view_targets::SurfaceViewOutput;

    match target {
        prism_camera::RenderTarget::PrimaryWindow => match output {
            SurfaceViewOutput::Window(id) => Some(id) == primary,
            SurfaceViewOutput::Offscreen(_) => primary.is_none(),
        },
        prism_camera::RenderTarget::Window(id) => {
            output == SurfaceViewOutput::Window(crate::WindowId(id))
        }
        prism_camera::RenderTarget::Texture(id) => output == SurfaceViewOutput::Offscreen(id),
    }
}

/// Output-local rejection only; never clamp or reinterpret a camera's matrix/rect.
pub(crate) fn surface_view_fits(view: &crate::SurfaceView, output: crate::RenderViewport) -> bool {
    let [x, y, width, height] = view.viewport;
    width != 0
        && height != 0
        && x.checked_add(width).is_some_and(|end| end <= output.width)
        && y.checked_add(height)
            .is_some_and(|end| end <= output.height)
}

/// Record camera-target completion after a successful offscreen submission.
///
/// A bookkeeping failure cannot undo the submission, so it is a diagnostic
/// rather than a panic or a failed-frame rewrite. The next reconciliation can
/// retry normal ownership handling.
fn seal_surface_view_submission_bookkeeping<I>(
    runtime: &prism_render_runtime::RenderRuntime<I>,
    targets: &mut crate::surface_view_targets::SurfaceViewTargets<I::Device>,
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

#[cfg(test)]
#[path = "../text/unit/lighting_receiver_view.rs"]
mod lighting_receiver_view_tests;

#[cfg(test)]
#[path = "../text/unit/systems_texture_output_views.rs"]
mod texture_output_views_tests;

#[cfg(test)]
#[path = "../text/unit/light_cull.rs"]
mod light_cull_tests;

#[cfg(test)]
mod tests {
    use super::*;

    use prism_ecs::prelude::Entity;
    use prism_render_driver::Extent3d;
    use prism_render_driver_null::NullInstance;

    #[test]
    fn camera_targets_route_only_to_their_stable_output_identity() {
        use crate::surface_view_targets::SurfaceViewOutput;
        use prism_camera::RenderTarget as CameraTarget;

        let primary = Some(crate::WindowId(7));
        assert!(camera_target_matches_output(
            CameraTarget::PrimaryWindow,
            SurfaceViewOutput::Window(crate::WindowId(7)),
            primary,
        ));
        assert!(!camera_target_matches_output(
            CameraTarget::PrimaryWindow,
            SurfaceViewOutput::Window(crate::WindowId(3)),
            primary,
        ));
        assert!(camera_target_matches_output(
            CameraTarget::Window(3),
            SurfaceViewOutput::Window(crate::WindowId(3)),
            primary,
        ));
        assert!(camera_target_matches_output(
            CameraTarget::Texture(42),
            SurfaceViewOutput::Offscreen(42),
            primary,
        ));
        assert!(!camera_target_matches_output(
            CameraTarget::Texture(42),
            SurfaceViewOutput::Offscreen(0),
            primary,
        ));
    }

    #[test]
    fn offscreen_surface_view_seal_identity_mismatch_is_diagnostic_not_panic() {
        let extent = Extent3d::new_2d(16, 16);
        let runtime = prism_render_runtime::RenderRuntime::<NullInstance>::headless(
            NullInstance::new(),
            extent,
        )
        .expect("null runtime");
        let other = prism_render_runtime::RenderRuntime::<NullInstance>::headless(
            NullInstance::new(),
            extent,
        )
        .expect("independent null runtime");
        let view = crate::surface_view_targets::SurfaceViewTargetKey::new(
            Entity::from_bits((1_u64 << 32) | 1).expect("valid entity"),
            crate::surface_view_targets::SurfaceViewOutput::Offscreen(1),
            crate::RenderViewport::from_extent(extent),
        );
        let mut targets = crate::surface_view_targets::SurfaceViewTargets::default();
        targets
            .reconcile(&other, &[view], |_, _, _| true)
            .expect("target allocation");
        let mut stats = RenderFrameStats::default();

        seal_surface_view_submission_bookkeeping(&runtime, &mut targets, &mut stats);

        assert_eq!(
            stats.surface_view_error,
            Some(crate::stats::SurfaceViewExecutionError::Target(
                crate::surface_view_targets::SurfaceViewTargetError::DeviceMismatch,
            )),
        );
        assert_eq!(stats.frames_failed, 0, "submission state is not rewritten");
    }
}

#[cfg(test)]
#[path = "../text/unit/light_cull_overflow.rs"]
mod light_cull_overflow_tests;
