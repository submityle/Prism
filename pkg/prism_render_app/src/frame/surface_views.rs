//! Camera-local scene and particle targets composed before frame-wide Ember work.

use super::*;
use alloc::collections::BTreeSet;
use prism_ecs::prelude::Entity;
use prism_render_driver::LoadOp;

/// One camera's local attachments and its placement in the output.
/// Queues retain their camera's frame-uniform slot and binding sidecars.
pub(crate) struct SurfaceViewGraphInput<'a> {
    pub camera: Entity,
    pub order: i32,
    pub clear: ClearMode,
    pub viewport: [u32; 4],
    pub exposure_stops: f32,
    pub target: &'a RenderTarget,
    pub surface: crate::SurfaceView,
    pub queues: &'a RenderQueues,
    pub lighting: Option<LightingGpuPass>,
    pub upscale_pipeline: prism_render_driver::RenderPipelineId,
    pub upscale_bindings: prism_render_driver::BindGroupLayoutId,
}

/// Rejected before any camera is appended; no accepted draws are discarded.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SurfaceViewGraphError {
    DuplicateCamera(Entity),
    InvalidViewport(Entity),
    AliasedTarget(TextureId),
    MissingExternalTextureImport(TextureViewId),
    MissingCompositeBinding(Option<Entity>),
    InconsistentLighting(Option<Entity>),
    FabricIdentity(crate::fabric_frame::NativeFabricFrameAdmissionError),
}

/// Aggregate accounting is deliberately separate from the single-target receipt.
/// Every member still satisfies `FrameGraphStages::composite_passes <= 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SurfaceViewGraphStages {
    pub manual: FrameGraphStages,
    pub cameras: Vec<(Entity, FrameGraphStages)>,
    pub scene_passes: u32,
    pub trace_dispatches: u32,
    pub candidate_build_dispatches: u32,
    pub direct_recipes: u32,
    pub gi_recipes: u32,
    pub composite_passes: u32,
    pub present_passes: u32,
    pub particle_passes: u32,
    pub ember_compute_passes: u32,
    pub surface_identity_passes: u32,
    /// Forward+ tile cull dispatches across every view this frame records.
    pub light_cull_passes: u32,
    /// GI screen-cell build dispatches across every view this frame records.
    pub gi_cell_build_passes: u32,
    pub lighting_dispatches: u32,
    pub copy_passes: u32,
    pub upscale_passes: u32,
    pub present_source: TextureHandle,
}

impl SurfaceViewGraphStages {
    fn new(manual: FrameGraphStages) -> Self {
        Self {
            manual,
            cameras: Vec::new(),
            scene_passes: manual.scene_passes,
            trace_dispatches: manual.trace_dispatches,
            candidate_build_dispatches: manual.candidate_build_dispatches,
            direct_recipes: manual.direct_recipes,
            gi_recipes: manual.gi_recipes,
            composite_passes: manual.composite_passes,
            present_passes: 0,
            particle_passes: 0,
            ember_compute_passes: 0,
            surface_identity_passes: manual.surface_identity_passes,
            light_cull_passes: manual.light_cull_passes,
            gi_cell_build_passes: manual.gi_cell_build_passes,
            lighting_dispatches: manual.lighting_dispatches,
            copy_passes: 0,
            upscale_passes: 0,
            present_source: manual.present_source,
        }
    }

    fn push(&mut self, camera: Entity, stages: FrameGraphStages) {
        self.scene_passes += stages.scene_passes;
        self.trace_dispatches += stages.trace_dispatches;
        self.candidate_build_dispatches += stages.candidate_build_dispatches;
        self.direct_recipes += stages.direct_recipes;
        self.gi_recipes += stages.gi_recipes;
        self.composite_passes += stages.composite_passes;
        self.surface_identity_passes += stages.surface_identity_passes;
        self.light_cull_passes += stages.light_cull_passes;
        self.gi_cell_build_passes += stages.gi_cell_build_passes;
        self.lighting_dispatches += stages.lighting_dispatches;
        self.upscale_passes += 1;
        self.cameras.push((camera, stages));
    }

    pub(crate) fn assert_contract(&self) {
        self.manual.assert_contract();
        for (_, stages) in &self.cameras {
            stages.assert_contract();
            assert_eq!(stages.ember_compute_passes, 0, "Ember is a frame-wide tail");
        }
        assert_eq!(
            self.particle_passes,
            self.manual.particle_passes
                + self
                    .cameras
                    .iter()
                    .map(|(_, stages)| stages.particle_passes)
                    .sum::<u32>()
        );
        assert_lighting_accounting(
            self.trace_dispatches,
            self.candidate_build_dispatches,
            self.gi_recipes,
            self.cameras.len() as u32,
            self.manual.gi_recipes,
        );
        assert!(self.composite_passes as usize <= self.cameras.len() + 1);
        assert_eq!(self.copy_passes, 0);
        assert_eq!(self.upscale_passes as usize, self.cameras.len());
        assert_eq!(
            self.lighting_dispatches,
            self.surface_identity_passes
                + self.gi_recipes
                + self.composite_passes
                + self.light_cull_passes
                + self.gi_cell_build_passes
        );
        assert!(self.present_passes <= 1);
    }
}

/// The per-frame lighting accounting invariant shared by every view.
///
/// A lit view always dispatches its GI recipe, and the recipe is gated on
/// `lighting.run_gi` alone (`frame.rs` records `prism-lighting-gi-dispatch`
/// whenever the pass asks for GI), so a view whose candidate list is empty
/// still runs it and writes its zeroed output. A *traced* view is therefore
/// always a subset of the GI views, never the other way around: host-authored
/// candidates (`LightingSceneInputs::gi_candidates`) and candidate sources with
/// no host traversal dispatch GI without any trace recorder at all.
pub(crate) fn assert_lighting_accounting(
    trace_dispatches: u32,
    candidate_build_dispatches: u32,
    gi_recipes: u32,
    lit_views: u32,
    manual_gi_recipes: u32,
) {
    assert!(
        trace_dispatches <= gi_recipes,
        "a traced view must have an admitted GI recipe"
    );
    assert!(
        candidate_build_dispatches <= trace_dispatches,
        "candidate construction requires a trace dispatch"
    );
    assert!(
        candidate_build_dispatches <= gi_recipes,
        "candidate construction requires an admitted GI recipe"
    );
    // One GI recipe per lit view, plus whatever the host-authored queue
    // already admitted for itself: a manual graph view is a view too.
    let ceiling = lit_views.max(1) + manual_gi_recipes;
    assert!(
        gi_recipes <= ceiling,
        "one GI recipe per lit view"
    );
    assert!(
        trace_dispatches <= ceiling,
        "one trace per lit view"
    );
    if lit_views <= 1 && manual_gi_recipes == 0 {
        assert!(trace_dispatches <= 1, "a single view traces at most once");
        assert!(gi_recipes <= 1, "a single view runs at most one GI recipe");
    }
}

/// Move-only preparation packet. Consume it once with `finalize_surface_view_graph`.
/// It owns declarations only, not the targets or their completion lifetime.
pub(crate) struct PreparedSurfaceViewGraph {
    graph: RenderGraph,
    color: TextureHandle,
    depth: TextureHandle,
    output_view: TextureViewId,
    output_depth_view: TextureViewId,
    textures: BTreeMap<TextureViewId, TextureHandle>,
    stages: SurfaceViewGraphStages,
    camera_outputs: Vec<PreparedCameraOutput>,
    taa_keys: Vec<crate::TaaHistoryKey>,
    taa_output: crate::TaaOutput,
}

struct PreparedCameraOutput {
    camera: Entity,
    surface: crate::SurfaceView,
    viewport: [u32; 4],
    exposure_stops: f32,
    source_extent: crate::RenderViewport,
    upscale_pipeline: prism_render_driver::RenderPipelineId,
    upscale_bindings: prism_render_driver::BindGroupLayoutId,
    color: TextureHandle,
    depth: TextureHandle,
    color_view: TextureViewId,
    depth_view: TextureViewId,
    position_x_view: TextureViewId,
    position_y_view: TextureViewId,
    position_z_view: TextureViewId,
    normal_view: TextureViewId,
    motion_view: TextureViewId,
    reactive_view: TextureViewId,
    history_key: crate::TaaHistoryKey,
}

impl PreparedSurfaceViewGraph {
    pub(crate) fn stages(&self) -> &SurfaceViewGraphStages {
        &self.stages
    }

    pub(crate) fn taa_keys(&self) -> &[crate::TaaHistoryKey] {
        &self.taa_keys
    }

    pub(crate) fn retain_external_owner(
        &mut self,
        owner: alloc::sync::Arc<dyn core::any::Any + Send + Sync>,
    ) {
        self.graph.retain_external_owner(owner);
    }
}

/// Draw explicit queues over the whole output first, then overwrite camera rects
/// in ascending `(camera.order, camera.index(), camera.generation())` order. Empty cameras still
/// clear/composite and upscale their local HDR image, including background.
/// Trace, candidate construction and GI run only for the first lit target.
/// The caller supplies target-aware lighting bindings and owns all GPU lifetimes.
pub(crate) fn prepare_surface_view_graph(
    output: &RenderTarget,
    manual: &RenderQueues,
    functions: &DrawFunctions,
    lighting: Option<LightingGpuPass>,
    trace: Option<TraceGraphRecorder>,
    views: &[SurfaceViewGraphInput<'_>],
    external_views: &FrameGraphTextureImports,
    taa_output: crate::TaaOutput,
) -> Result<PreparedSurfaceViewGraph, SurfaceViewGraphError> {
    prepare_surface_view_graph_with_fabric(
        output,
        manual,
        functions,
        lighting,
        trace,
        views,
        external_views,
        None,
        None,
        taa_output,
        // The context-free entry point renders no casters.
        None,
    )
}

pub(crate) fn prepare_surface_view_graph_with_fabric(
    output: &RenderTarget,
    manual: &RenderQueues,
    functions: &DrawFunctions,
    lighting: Option<LightingGpuPass>,
    trace: Option<TraceGraphRecorder>,
    views: &[SurfaceViewGraphInput<'_>],
    external_views: &FrameGraphTextureImports,
    fabric_frame: Option<&crate::fabric_frame::ExtractedRenderFabricFrame>,
    fabric_device: Option<&mut crate::fabric_frame::NativeRenderFabricDevice>,
    taa_output: crate::TaaOutput,
    shadow: Option<crate::frame::ShadowGraphContext<'_>>,
) -> Result<PreparedSurfaceViewGraph, SurfaceViewGraphError> {
    prepare_surface_view_graph_inner(
        output,
        manual,
        functions,
        lighting,
        trace,
        None,
        views,
        external_views,
        fabric_frame,
        fabric_device,
        taa_output,
        shadow,
    )
}

/// Same as [`prepare_surface_view_graph_with_fabric`], except that every camera
/// view consumes its own trace.
///
/// `view_traces` is indexed like `views` before ordering is resolved, so the
/// caller must supply one entry per input view. A view whose entry is `None`
/// composites without running GI; it never borrows another view's trace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_surface_view_graph_with_view_traces(
    output: &RenderTarget,
    manual: &RenderQueues,
    functions: &DrawFunctions,
    lighting: Option<LightingGpuPass>,
    view_traces: &mut [Option<TraceGraphRecorder>],
    views: &[SurfaceViewGraphInput<'_>],
    external_views: &FrameGraphTextureImports,
    fabric_frame: Option<&crate::fabric_frame::ExtractedRenderFabricFrame>,
    fabric_device: Option<&mut crate::fabric_frame::NativeRenderFabricDevice>,
    taa_output: crate::TaaOutput,
    shadow: Option<crate::frame::ShadowGraphContext<'_>>,
) -> Result<PreparedSurfaceViewGraph, SurfaceViewGraphError> {
    assert_eq!(
        view_traces.len(),
        views.len(),
        "one trace slot per input view"
    );
    prepare_surface_view_graph_inner(
        output,
        manual,
        functions,
        lighting,
        None,
        Some(view_traces),
        views,
        external_views,
        fabric_frame,
        fabric_device,
        taa_output,
        shadow,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_surface_view_graph_inner(
    output: &RenderTarget,
    manual: &RenderQueues,
    functions: &DrawFunctions,
    lighting: Option<LightingGpuPass>,
    trace: Option<TraceGraphRecorder>,
    view_traces: Option<&mut [Option<TraceGraphRecorder>]>,
    views: &[SurfaceViewGraphInput<'_>],
    external_views: &FrameGraphTextureImports,
    fabric_frame: Option<&crate::fabric_frame::ExtractedRenderFabricFrame>,
    fabric_device: Option<&mut crate::fabric_frame::NativeRenderFabricDevice>,
    taa_output: crate::TaaOutput,
    shadow: Option<crate::frame::ShadowGraphContext<'_>>,
) -> Result<PreparedSurfaceViewGraph, SurfaceViewGraphError> {
    let mut view_traces = view_traces;
    let mut ordered: Vec<_> = views.iter().collect();
    ordered.sort_by_key(|view| (view.order, view.camera.index(), view.camera.generation()));
    let mut identities = BTreeSet::new();
    let mut targets = BTreeSet::new();
    reserve_target(output, &mut targets)?;
    let mut first_lighting = lighting;
    validate_lighting(None, lighting, &mut first_lighting)?;
    let mut inherited_clear = ClearMode::ColorAndDepth;
    let mut resolved_clears = Vec::with_capacity(ordered.len());
    for view in &ordered {
        if !identities.insert((view.camera.index(), view.camera.generation())) {
            return Err(SurfaceViewGraphError::DuplicateCamera(view.camera));
        }
        let [x, y, width, height] = view.viewport;
        if width == 0
            || height == 0
            || x.checked_add(width)
                .is_none_or(|end| end > output.viewport().width)
            || y.checked_add(height)
                .is_none_or(|end| end > output.viewport().height)
            || view.target.format() != output.format()
        {
            return Err(SurfaceViewGraphError::InvalidViewport(view.camera));
        }
        let clear = match view.clear {
            ClearMode::Inherit => inherited_clear,
            explicit => explicit,
        };
        inherited_clear = ClearMode::None;
        reserve_target(view.target, &mut targets)?;
        validate_lighting(Some(view.camera), view.lighting, &mut first_lighting)?;
        resolved_clears.push((view.camera, clear));
    }

    validate_sampled_texture_imports(manual, functions, external_views)?;
    for view in &ordered {
        validate_sampled_texture_imports(view.queues, functions, external_views)?;
    }

    let mut graph = RenderGraph::new(output.viewport().extent());
    let mut buffers = FrameGraphBuffers::default();
    buffers.reserve_target(manual, functions, lighting, trace.as_ref());
    for view in &ordered {
        buffers.reserve_target(view.queues, functions, view.lighting, None);
    }
    let mut textures = BTreeMap::new();
    let mut fabric_device = fabric_device;
    let mut used_lighting = lighting.is_some();
    let per_view = view_traces.is_some();
    // A camera-only lighting plan must see its trace on that first camera,
    // rather than consuming the trace in an unrelated unlit manual target.
    // In per-view mode the manual target owns no view, so it never traces and
    // never dispatches GI: the cameras do both for themselves.
    let manual_trace = if per_view {
        None
    } else if lighting.is_some() || first_lighting.is_none() {
        trace.clone()
    } else {
        None
    };
    let mut manual_lighting = lighting;
    if per_view {
        if let Some(pass) = manual_lighting.as_mut() {
            pass.run_gi = false;
        }
    }
    let appended = append_target_graph(
        &mut graph,
        &mut buffers,
        &mut textures,
        output,
        manual,
        functions,
        manual_lighting,
        manual_trace,
        None,
        ClearMode::ColorAndDepth,
        external_views,
        fabric_frame,
        fabric_device.as_deref_mut(),
        shadow,
    )
    .map_err(SurfaceViewGraphError::FabricIdentity)?;
    let color = appended.color;
    let depth = appended.depth;
    let mut stages = SurfaceViewGraphStages::new(appended.stages);
    let mut camera_outputs = Vec::with_capacity(ordered.len());
    for (index, (view, (resolved_camera, clear))) in
        ordered.into_iter().zip(resolved_clears).enumerate()
    {
        debug_assert_eq!(view.camera, resolved_camera);
        // Each view consumes its own trace. The shared `trace` argument stays
        // supported for the single-view entry points: it belongs to the first
        // lit view only, never to every view.
        let own_trace = match view_traces.as_mut() {
            Some(traces) => traces
                .get_mut(index)
                .and_then(core::option::Option::take),
            None if index == 0 => trace.clone(),
            None => None,
        };
        let (view_lighting, view_trace) = match view.lighting {
            Some(mut pass) => {
                // The single-trace entry points keep their historical rule:
                // the frame-global recipe is admitted once, by whichever
                // target consumed the manual pass first. Per-view graphs give
                // every traced camera its own recipe.
                pass.run_gi = if per_view {
                    own_trace.is_some()
                } else {
                    pass.run_gi && !used_lighting
                };
                used_lighting = true;
                // A refused recipe must not carry a trace: `FrameGraphStages`
                // couples the two, and an unpaired trace would claim a host
                // dispatch the graph never records.
                let admitted_trace = if pass.run_gi { own_trace } else { None };
                (Some(pass), admitted_trace)
            }
            None => (None, None),
        };
        let appended = append_target_graph(
            &mut graph,
            &mut buffers,
            &mut textures,
            view.target,
            view.queues,
            functions,
            view_lighting,
            view_trace,
            None,
            clear,
            external_views,
            fabric_frame,
            fabric_device.as_deref_mut(),
            shadow,
        )
        .map_err(SurfaceViewGraphError::FabricIdentity)?;
        // Delay composition until the camera's own particles have sampled its
        // own scene depth. Output placement is not the local raster viewport.
        camera_outputs.push(PreparedCameraOutput {
            camera: view.camera,
            surface: view.surface,
            viewport: view.viewport,
            exposure_stops: if view.exposure_stops.is_finite() {
                view.exposure_stops.clamp(-24.0, 24.0)
            } else {
                0.0
            },
            source_extent: view.target.viewport(),
            upscale_pipeline: view.upscale_pipeline,
            upscale_bindings: view.upscale_bindings,
            color: appended.color,
            depth: appended.depth,
            color_view: view.target.view(),
            depth_view: view.target.depth_view(),
            position_x_view: view.target.position_x_view(),
            position_y_view: view.target.position_y_view(),
            position_z_view: view.target.position_z_view(),
            normal_view: view.target.normal_view(),
            motion_view: view.target.taa_motion_view(),
            reactive_view: view.target.taa_reactive_view(),
            history_key: crate::TaaHistoryKey::new(
                view.camera,
                taa_output,
                view.target.viewport().width,
                view.target.viewport().height,
                crate::RENDER_TARGET_FORMAT,
            ),
        });
        stages.push(view.camera, appended.stages);
    }
    textures.insert(output.view(), color);
    stages.present_source = color;
    stages.assert_contract();
    // Do not put aggregated composite counts into the single-target receipt.
    graph.blackboard_mut().set(stages.manual);
    graph.blackboard_mut().set(stages.clone());
    Ok(PreparedSurfaceViewGraph {
        graph,
        color,
        depth,
        output_view: output.view(),
        output_depth_view: output.depth_view(),
        textures,
        stages,
        camera_outputs,
        taa_keys: views
            .iter()
            .filter(|view| view.surface.history_frames > 0)
            .map(|view| {
                crate::TaaHistoryKey::new(
                    view.camera,
                    taa_output,
                    view.target.viewport().width,
                    view.target.viewport().height,
                    crate::RENDER_TARGET_FORMAT,
                )
            })
            .collect(),
        taa_output,
    })
}

/// Append particles to each camera's local HDR/depth, then compose camera rects
/// and append frame-wide Ember work once. Hosts present this same HDR graph.
pub(crate) fn finalize_surface_view_graph<P: prism_render_driver::Instance>(
    prepared: PreparedSurfaceViewGraph,
    particle: Option<&ParticleGpuState>,
    ember: Option<&EmberGpuAssetRegistry>,
    external_imports: &BTreeMap<CompiledGraphGpuResourceSlot, CompiledGraphGpuGraphImport>,
    frame_index: u64,
    runtime: Option<&prism_render_runtime::RenderRuntime<P>>,
    fabric_frame: Option<&crate::fabric_frame::ExtractedRenderFabricFrame>,
    fabric_device: Option<&mut crate::fabric_frame::NativeRenderFabricDevice>,
    output_namespace: crate::TaaOutput,
    taa: &mut crate::TaaHistoryCache,
) -> Result<(RenderGraph, TextureHandle), DisplayTransformGpuError>
where
    P::Device: Send + Sync + 'static,
    P::Queue: prism_render_driver::FrameSync,
{
    let PreparedSurfaceViewGraph {
        mut graph,
        mut color,
        mut depth,
        output_view,
        output_depth_view,
        mut textures,
        mut stages,
        camera_outputs,
        taa_keys,
        taa_output: _,
    } = prepared;
    if let Some(particle) = particle {
        (color, depth) = particle
            .append_gpu_to_graph(&mut graph, color, depth)
            .map_err(|_| DisplayTransformGpuError::ParticleGraph)?;
        stages.manual.particle_passes = particle.fabric_gpu_frame().map_or(0, |fabric| {
            u32::try_from(fabric.draws().len()).expect("particle passes fit graph capacity")
        });
        stages.particle_passes = stages.manual.particle_passes;
        stages.manual.present_source = color;
    }
    for (camera_output, (camera, camera_stages)) in
        camera_outputs.into_iter().zip(&mut stages.cameras)
    {
        debug_assert_eq!(camera_output.camera, *camera);
        let mut local_color = camera_output.color;
        let mut local_depth = camera_output.depth;
        if let Some(particle) = particle {
            (local_color, local_depth) = particle
                .append_view_gpu_to_graph(
                    camera_output.camera,
                    &mut graph,
                    local_color,
                    local_depth,
                )
                .map_err(|_| DisplayTransformGpuError::ParticleGraph)?;
            camera_stages.particle_passes = particle
                .fabric_gpu_views()
                .find(|(entity, _)| *entity == camera_output.camera)
                .map_or(0, |(_, fabric)| {
                    u32::try_from(fabric.draws().len()).expect("particle passes fit graph capacity")
                });
            stages.particle_passes += camera_stages.particle_passes;
        }
        let target_extent = camera_output.source_extent;
        let position_x = *textures
            .get(&camera_output.position_x_view)
            .expect("camera position-x import was declared");
        let position_y = *textures
            .get(&camera_output.position_y_view)
            .expect("camera position-y import was declared");
        let position_z = *textures
            .get(&camera_output.position_z_view)
            .expect("camera position-z import was declared");
        let normal = *textures
            .get(&camera_output.normal_view)
            .expect("camera normal import was declared");
        let motion = *textures
            .get(&camera_output.motion_view)
            .expect("camera motion import was declared");
        let reactive = *textures
            .get(&camera_output.reactive_view)
            .expect("camera reactive import was declared");
        let current_color = local_color;
        let key = camera_output.history_key.with_output(output_namespace);
        let history = if camera_output.surface.history_frames > 0 {
            let runtime = runtime.ok_or(DisplayTransformGpuError::ParticleGraph)?;
            taa.append_temporal_inputs(
                &mut graph,
                runtime,
                target_extent.width,
                target_extent.height,
                position_x,
                position_y,
                position_z,
                normal,
                motion,
                reactive,
                camera_output.surface.clip_from_world,
                camera_output.surface.previous_clip_from_world,
            );
            match taa.append_resolve(
                &mut graph,
                runtime,
                key,
                camera_output.surface.history_epoch,
                !camera_output.surface.history_valid,
                frame_index,
                camera_output.surface.history_frames,
                current_color,
                camera_output.color_view,
                motion,
                camera_output.motion_view,
                reactive,
                camera_output.reactive_view,
            ) {
                Ok(resolve) if resolve.admitted => Some(resolve.texture),
                Ok(_) => None,
                Err(_) => None,
            }
        } else {
            None
        };
        if let Some(history) = history {
            local_color = history;
        }
        camera_stages.present_source = local_color;
        textures.insert(camera_output.color_view, local_color);
        textures.insert(camera_output.depth_view, local_depth);
        let [x, y, width, height] = camera_output.viewport;
        let binding = graph.create_texture_bind_group(
            camera_output.upscale_bindings,
            vec![(0, local_color)],
            Some("camera HDR upscale source".into()),
        );
        let pipeline = camera_output.upscale_pipeline;
        // Exposure acts on linear HDR before camera composition and the single
        // frame-wide display transform. It commutes with this bilinear filter.
        let exposure = [camera_output.exposure_stops, 0.0_f32, 0.0, 0.0];
        debug_assert_eq!(
            core::mem::size_of_val(&exposure) as u32,
            crate::surface_view_targets::SURFACE_VIEW_UPSCALE_PUSH_CONSTANT_BYTES
        );
        graph.add_raster_pass(
            "prism-surface-view-upscale",
            PassFlags::SIDE_EFFECT,
            |builder| {
                builder.sample(local_color);
                color = builder.color_attachment_load(color, LoadOp::Load);
                let group = binding.clone();
                move |context| {
                    let bind_group = context.texture_bind_group(group);
                    context
                        .set_render_pipeline(pipeline)
                        .set_render_bind_group(0, bind_group, vec![])
                        .set_render_push_constants(
                            prism_render_driver::ShaderStages::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&exposure).to_vec(),
                        )
                        .set_viewport(prism_render_driver::Viewport {
                            x: x as f32,
                            y: y as f32,
                            width: width as f32,
                            height: height as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        })
                        .set_scissor(prism_render_driver::ScissorRect {
                            x,
                            y,
                            width,
                            height,
                        })
                        .draw(0..3, 0..1);
                }
            },
        );
    }
    textures.insert(output_view, color);
    textures.insert(output_depth_view, depth);
    if let Some(ember) = ember {
        ember
            .append_to_graph(&mut graph, frame_index, external_imports, &textures)
            .map_err(|_| DisplayTransformGpuError::EmberGraph)?;
        stages.ember_compute_passes =
            u32::try_from(ember.compute_pass_count()).expect("Ember passes fit graph capacity");
    }
    stages.present_source = color;
    stages.assert_contract();
    graph.blackboard_mut().set(stages);
    Ok((graph, color))
}

fn append_legacy_surface_identity(
    graph: &mut RenderGraph,
    input: &crate::fabric_frame::NativeSurfaceIdentityInput,
) {
    let handle = |key| {
        input
            .resources
            .iter()
            .find(|resource| resource.key == key)
            .map(|resource| resource.handle)
            .expect("Surface identity host resource is declared")
    };
    let texture = |key| match handle(key) {
        crate::fabric_frame::NativeSurfaceIdentityHandle::Texture(handle) => handle,
        crate::fabric_frame::NativeSurfaceIdentityHandle::Buffer(_) => {
            panic!("Surface identity texture resource was mapped as a buffer")
        }
    };
    let buffer = |key| match handle(key) {
        crate::fabric_frame::NativeSurfaceIdentityHandle::Buffer(handle) => handle,
        crate::fabric_frame::NativeSurfaceIdentityHandle::Texture(_) => {
            panic!("Surface identity buffer resource was mapped as a texture")
        }
    };
    let normal = texture(prism_render_architecture::render_fabric::SURFACE_NORMAL_RESOURCE);
    let surface_id = texture(prism_render_architecture::render_fabric::SURFACE_ID_RESOURCE);
    let headers =
        buffer(prism_render_architecture::render_fabric::SURFACE_MATERIAL_HEADERS_RESOURCE);
    let plans = buffer(prism_render_architecture::render_fabric::SURFACE_EXECUTION_PLANS_RESOURCE);
    let programs =
        buffer(prism_render_architecture::render_fabric::SURFACE_EXECUTION_PROGRAMS_RESOURCE);
    let mapping = buffer(prism_render_architecture::render_fabric::SURFACE_LIGHTING_MAP_RESOURCE);
    let params = buffer(prism_render_architecture::render_fabric::SURFACE_PARAMS_RESOURCE);
    let mut identity = buffer(prism_render_architecture::render_fabric::SURFACE_IDENTITY_RESOURCE);
    let pipeline = input.pipeline;
    let bind_group = input.bind_group;
    let workgroups = input.workgroups;
    graph.add_compute_pass(
        "prism-surface-identity-fallback",
        prism_render_graph::PassFlags::SIDE_EFFECT,
        |builder| {
            let _ = builder.read_texture(normal);
            let _ = builder.read_texture(surface_id);
            let _ = builder.read_storage_buffer(headers);
            let _ = builder.read_storage_buffer(plans);
            let _ = builder.read_storage_buffer(programs);
            let _ = builder.read_storage_buffer(mapping);
            let _ = builder.read_uniform(params);
            identity = builder.write_storage_buffer(identity);
            move |context| {
                context
                    .set_compute_pipeline(pipeline)
                    .set_compute_bind_group(0, bind_group, Vec::new())
                    .dispatch(workgroups[0], workgroups[1], workgroups[2]);
            }
        },
    );
}

fn reserve_target(
    target: &RenderTarget,
    textures: &mut BTreeSet<TextureId>,
) -> Result<(), SurfaceViewGraphError> {
    for texture in [
        target.texture(),
        target.position_x_texture(),
        target.position_y_texture(),
        target.position_z_texture(),
        target.normal_texture(),
        target.albedo_texture(),
        target.surface_id_texture(),
        target.surface_data_texture(),
        target.taa_motion_texture(),
        target.taa_reactive_texture(),
        target.depth_texture(),
    ] {
        if !textures.insert(texture) {
            return Err(SurfaceViewGraphError::AliasedTarget(texture));
        }
    }
    Ok(())
}

fn validate_lighting(
    camera: Option<Entity>,
    pass: Option<LightingGpuPass>,
    first: &mut Option<LightingGpuPass>,
) -> Result<(), SurfaceViewGraphError> {
    let Some(pass) = pass else {
        return Ok(());
    };
    if pass.composite_target_bind_group.is_none() {
        return Err(SurfaceViewGraphError::MissingCompositeBinding(camera));
    }
    if let Some(shared) = *first {
        // Views share one published scene snapshot (parameters, lights,
        // candidates, surfaces and radiance) and the same kernels, but each
        // view owns its GI output stream: `gi_output` and `gi_bind_group` are
        // deliberately absent from this comparison so two cameras cannot be
        // rejected for tracing and compositing their own reservoirs.
        if [
            pass.params,
            pass.lights,
            pass.candidates,
            pass.surfaces,
            pass.radiance,
        ] != [
            shared.params,
            shared.lights,
            shared.candidates,
            shared.surfaces,
            shared.radiance,
        ] || pass.run_gi != shared.run_gi
            || pass.run_direct != shared.run_direct
            || pass.candidate_source != shared.candidate_source
            || pass.gi_pipeline != shared.gi_pipeline
            || pass.composite_pipeline != shared.composite_pipeline
            || pass.composite_static_layout != shared.composite_static_layout
            || pass.composite_target_layout != shared.composite_target_layout
            || pass.candidate_surface_count != shared.candidate_surface_count
            || pass.candidate_rays_per_surface != shared.candidate_rays_per_surface
            || pass.workgroups != shared.workgroups
        {
            return Err(SurfaceViewGraphError::InconsistentLighting(camera));
        }
    } else {
        *first = Some(pass);
    }
    Ok(())
}

fn validate_sampled_texture_imports(
    queues: &RenderQueues,
    functions: &DrawFunctions,
    external: &FrameGraphTextureImports,
) -> Result<(), SurfaceViewGraphError> {
    for phase in RenderPhase::ORDER {
        for (index, item) in queues.phase(phase).iter().enumerate() {
            for binding in item
                .bind_groups(functions)
                .iter()
                .chain(queues.dynamic_bind_groups(phase, index).iter())
            {
                for &view in &binding.sampled_textures {
                    if !external.iter().any(|import| import.view == view) {
                        return Err(SurfaceViewGraphError::MissingExternalTextureImport(view));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
