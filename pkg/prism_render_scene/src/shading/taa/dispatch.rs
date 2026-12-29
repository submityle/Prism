//! `Core3d` node recording the TAA resolve dispatch for every view.
//!
//! Mirrors [`super::super::ssr::temporal`]'s dispatch node. Runs after
//! `ssr_composite` (which folds reflections into `scene_color`) and before the
//! main pass, so it resolves the fully composited opaque HDR radiance while the
//! forward-transparency composite stays sharp afterwards. Dispatches one
//! workgroup per 8x8 pixel tile; the shader bounds-checks every invocation and
//! falls back to the current frame wherever the reprojection or the history is
//! invalid. Gated on [`PrismShadingSettings::enable_taa`].

use bevy_ecs::prelude::*;
use bevy_log::error;
use bevy_render::{
    render_resource::PipelineCache,
    renderer::{RenderContext, ViewQuery},
    view::ExtractedView,
};
use prism_render_architecture::render_fabric::{
    FrameResourceBinding, PhysicalResource, ResourceKey,
};
use prism_render_driver::{Extent3d, TextureState};
use thiserror::Error;

use crate::{
    fabric_frame::RenderFabricFrame,
    fabric_runtime::{
        self, SceneFabricDispatch, SceneFabricPass, SceneFabricPushConstants, SceneFabricRequest,
        SceneFabricResource,
    },
    gpu::{
        fabric::SceneFabric,
        fabric_history::{FabricHistoryBinding, SceneFabricHistory},
        rhi::{SceneRhi, SceneRhiTexture, SceneRhiTextureView},
    },
};

use super::super::resources::ViewVisibilityBuffer;
use super::abi::{GpuTaaResolveParams, TAA_WORKGROUP_SIZE};
use super::bind_groups::ViewTaaBindGroup;
use super::fabric::{
    taa_import_templates, TAA_FALLBACK_PASS, TAA_HISTORY_PASS, TAA_MOTION_RESOURCE,
    TAA_REACTIVE_RESOURCE,
};
use super::pipeline::TaaResolvePipeline;
use super::resources::{TaaHistoryCache, ViewTaa};

fn imported_texture<'a>(
    key: ResourceKey,
    frame: u64,
    version: u32,
    texture: &'a SceneRhiTexture,
    view: &'a SceneRhiTextureView,
) -> SceneFabricResource<'a, 'a> {
    SceneFabricResource::ExistingTexture {
        key,
        frame,
        version,
        texture,
        default_view: view,
        entry_state: TextureState::initial(),
        exit_state: TextureState::initial(),
        mip_levels: 1,
        array_layers: 1,
    }
}

#[derive(Debug, Error)]
pub(crate) enum TaaFabricAppendError {
    #[error("TAA coordinator input rejected: {0}")]
    Input(#[from] crate::fabric_runtime::SceneFabricCoordinatorInputError),
    #[error("TAA rejected unpublished exact previous-frame history: {0}")]
    History(String),
}

/// Appends the real TAA resolve to the shared coordinator input. The history
/// owner is returned to the caller and is marked encoded only after the whole
/// aggregate has passed `prepare_and_record_input` and `finish_recording`.
pub(crate) fn append_taa_fabric_parts<'a, 'lease>(
    view: &'a ExtractedView,
    visibility: &'a ViewVisibilityBuffer,
    group: &'a ViewTaaBindGroup,
    taa: &'a ViewTaa,
    resolve: &'a bevy_render::render_resource::ComputePipeline,
    frame: &'a RenderFabricFrame,
    history_cache: &'a TaaHistoryCache,
    scene_history: &SceneFabricHistory,
    input: &mut crate::fabric_runtime::SceneFabricCoordinatorInput<'a, 'lease>,
    producer_templates: &mut Vec<prism_render_architecture::render_fabric::ResourceTemplate>,
    composition_in_batch: bool,
) -> Result<FabricHistoryBinding, TaaFabricAppendError>
where
    'a: 'lease,
{
    if !group.matches(visibility, taa) {
        return Err(TaaFabricAppendError::History(
            "TAA bind group does not match the prepared visibility/history resources".into(),
        ));
    }
    let size = visibility.size;
    if size.x == 0 || size.y == 0 {
        return Err(TaaFabricAppendError::History("TAA viewport is empty".into()));
    }
    let Some([read, write]) = history_cache.slots_for(&view.retained_view_entity, taa.producer()) else {
        return Err(TaaFabricAppendError::History(
            "TAA history allocation was replaced before coordinator admission".into(),
        ));
    };
    let templates = taa_import_templates(size);
    for template in templates {
        if let Some(existing) = producer_templates.iter().find(|item| item.key == template.key) {
            if *existing != template {
                return Err(TaaFabricAppendError::History(format!(
                    "TAA producer template {:?} conflicts with the aggregate",
                    template.key
                )));
            }
        } else {
            producer_templates.push(template);
        }
    }
    let producer = taa.producer().binding;
    let (motion, motion_view) = visibility.motion_vectors_rhi();
    let (reactive, reactive_view) = visibility.reactive_mask_rhi();
    let mut resources = Vec::with_capacity(if composition_in_batch { 3 } else { 4 });
    if !composition_in_batch {
        resources.push(imported_texture(
            super::super::composition::COMPOSITION_HDR_RESOURCE,
            frame.frame(),
            0,
            visibility.scene_color_rhi(),
            visibility.scene_color_rhi_view(),
        ));
    }
    resources.push(imported_texture(
        TAA_MOTION_RESOURCE,
        frame.frame(),
        0,
        motion,
        motion_view,
    ));
    resources.push(imported_texture(
        TAA_REACTIVE_RESOURCE,
        frame.frame(),
        0,
        reactive,
        reactive_view,
    ));
    resources.push(imported_texture(
        producer.key,
        producer.frame,
        producer.version,
        &write.texture,
        &write.view,
    ));
    let active_passes: &'static [prism_render_architecture::render_fabric::PassKey] = if taa.valid() {
        let previous_frame = frame
            .frame()
            .checked_sub(1)
            .ok_or_else(|| TaaFabricAppendError::History("TAA frame has no previous frame".into()))?;
        let previous = FrameResourceBinding {
            frame: previous_frame,
            physical: PhysicalResource::Texture(read.texture.id()),
            ..producer
        };
        scene_history
            .lifecycle
            .validate_import(taa.producer().owner, previous)
            .map_err(|error| TaaFabricAppendError::History(error.to_string()))?;
        resources.push(imported_texture(
            previous.key,
            previous.frame,
            previous.version,
            &read.texture,
            &read.view,
        ));
        &[TAA_HISTORY_PASS]
    } else {
        &[TAA_FALLBACK_PASS]
    };
    let params = GpuTaaResolveParams::new(size.x, size.y, taa.valid());
    input.append_parts(
        frame.frame(),
        Extent3d::new_2d(size.x, size.y),
        &[],
        active_passes,
        &[],
        resources,
        vec![SceneFabricPass::Compute {
            pass: active_passes[0],
            dispatches: vec![SceneFabricDispatch {
                pipeline: resolve,
                bind_group: group.group(),
                bind_group_index: 0,
                workgroups: [
                    size.x.div_ceil(TAA_WORKGROUP_SIZE),
                    size.y.div_ceil(TAA_WORKGROUP_SIZE),
                    1,
                ],
                push_constants: Some(SceneFabricPushConstants {
                    offset: 0,
                    data: bytemuck::bytes_of(&params).to_vec(),
                }),
            }],
        }],
    )?;
    Ok(taa.producer())
}

/// `Core3d` node recording the TAA resolve dispatch for every view.
///
/// Reads the composited `scene_color` + the motion-vector G-buffer + last
/// frame's history and writes this frame's resolved output into the ping-pong
/// write slot the shading composite then reads in place of `scene_color`.
pub(crate) fn taa_resolve_pass(
    settings: Res<super::super::runtime::PrismShadingSettings>,
    view: ViewQuery<(
        &ExtractedView,
        &ViewVisibilityBuffer,
        &ViewTaaBindGroup,
        &ViewTaa,
    )>,
    pipeline: Res<TaaResolvePipeline>,
    cache: Res<PipelineCache>,
    fabric: Res<SceneFabric>,
    rhi: Res<SceneRhi>,
    frame: Res<RenderFabricFrame>,
    mut history_cache: ResMut<TaaHistoryCache>,
    mut scene_history: ResMut<SceneFabricHistory>,
    mut ctx: RenderContext,
) {
    if !settings.enable_taa {
        return;
    }
    let (view, visibility, group, taa) = view.into_inner();
    if taa.producer().binding.frame != frame.frame() {
        error!("TAA rejected stale shared-frame resources");
        return;
    }
    if !group.matches(visibility, taa) {
        error!("TAA rejected stale native resource bindings");
        return;
    }
    if history_cache.is_encoded(taa.producer().owner) {
        return;
    }

    let Some(resolve) = cache.get_compute_pipeline(pipeline.resolve()) else {
        return;
    };

    let size = visibility.size;
    if size.x == 0 || size.y == 0 {
        return;
    }

    // The reprojection reads the motion-vector G-buffer on the GPU, so the
    // params only carry the framebuffer extent and the history-valid flag.
    let params = GpuTaaResolveParams::new(size.x, size.y, taa.valid());

    let workgroups_x = size.x.div_ceil(TAA_WORKGROUP_SIZE);
    let workgroups_y = size.y.div_ceil(TAA_WORKGROUP_SIZE);

    let Some([read, write]) = history_cache.slots_for(&view.retained_view_entity, taa.producer())
    else {
        error!("TAA rejected replaced history allocation");
        return;
    };
    let templates = taa_import_templates(size);
    let producer = taa.producer().binding;
    let (motion, motion_view) = visibility.motion_vectors_rhi();
    let (reactive, reactive_view) = visibility.reactive_mask_rhi();
    let mut resources = vec![
        imported_texture(
            super::super::composition::COMPOSITION_HDR_RESOURCE,
            frame.frame(),
            0,
            visibility.scene_color_rhi(),
            visibility.scene_color_rhi_view(),
        ),
        imported_texture(TAA_MOTION_RESOURCE, frame.frame(), 0, motion, motion_view),
        imported_texture(
            TAA_REACTIVE_RESOURCE,
            frame.frame(),
            0,
            reactive,
            reactive_view,
        ),
        imported_texture(
            producer.key,
            producer.frame,
            producer.version,
            &write.texture,
            &write.view,
        ),
    ];
    let active = if taa.valid() {
        let Some(previous_frame) = frame.frame().checked_sub(1) else {
            return;
        };
        let previous = FrameResourceBinding {
            frame: previous_frame,
            physical: PhysicalResource::Texture(read.texture.id()),
            ..producer
        };
        if scene_history
            .lifecycle
            .validate_import(taa.producer().owner, previous)
            .is_err()
        {
            error!("TAA rejected unpublished exact previous-frame history");
            return;
        }
        resources.push(imported_texture(
            previous.key,
            previous.frame,
            previous.version,
            &read.texture,
            &read.view,
        ));
        TAA_HISTORY_PASS
    } else {
        TAA_FALLBACK_PASS
    };
    let runtime = match fabric_runtime::prepare_with_templates(
        &fabric,
        &rhi,
        SceneFabricRequest {
            frame: frame.frame(),
            extent: Extent3d::new_2d(size.x, size.y),
            // Screen-space resolve has no per-object payload consumer. Do not
            // feed unrelated geometry/resource payloads to this active slice.
            items: &[],
            active_passes: &[active],
            // Inputs come from the actual host schedule. No skipped upstream
            // executor is certified here as a completed Fabric dependency.
            fulfilled_dependencies: &[],
            resources,
            recorders: vec![SceneFabricPass::Compute {
                pass: active,
                dispatches: vec![SceneFabricDispatch {
                    pipeline: resolve,
                    bind_group: group.group(),
                    bind_group_index: 0,
                    workgroups: [workgroups_x, workgroups_y, 1],
                    push_constants: Some(SceneFabricPushConstants {
                        offset: 0,
                        data: bytemuck::bytes_of(&params).to_vec(),
                    }),
                }],
            }],
        },
        &templates,
    ) {
        Ok(runtime) => runtime,
        Err(err) => {
            error!("TAA SceneFabric preparation failed: {err}");
            return;
        }
    };
    let (native, recorded) = runtime.encode(&rhi);
    assert!(
        recorded.allocations().is_empty(),
        "TAA must import its exact persistent slots"
    );
    ctx.add_command_buffer(native);

    // The producer is staged only after the real resolve dispatch has been
    // encoded. Finish later attaches the host RenderQueue completion token;
    // publication/import cannot happen before that completion is observed.
    if history_cache.mark_encoded(taa.producer().owner) {
        scene_history
            .lifecycle
            .enqueue([taa.producer()])
            .expect("TAA producer binding must enqueue after real dispatch");
    }
}
