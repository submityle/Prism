//! Production Core3d consumer for the per-view ray-tracing dispatch.
//!
//! The consumer records a bounded center-camera probe through the production
//! per-view visibility selection, TLAS/BLAS pair, revision identity, and GPU
//! dispatch path. The returned GPU hit buffer remains alive until the frame
//! completes for subsequent graph consumers.

use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use bevy_render::{
    renderer::{RenderContext, RenderDevice, ViewQuery},
    view::ExtractedView,
};
use prism_render_architecture::ray_scene::Ray;

use super::{GpuRayTraversal, RenderWorldAcceleration, TlasDispatchResources};
use crate::visibility::UnifiedVisibilityReader;

/// Keeps the GPU resources recorded by the current frame's per-view RT pass
/// alive until the render graph has submitted the command buffer.
#[derive(Resource, Default)]
pub(crate) struct RayTraceFrameResources {
    pub(crate) dispatches: Vec<TlasDispatchResources>,
    pub(crate) view_count: u32,
    pub(crate) rejected_views: u32,
}

impl RayTraceFrameResources {
    pub(crate) fn clear(&mut self) {
        self.dispatches.clear();
        self.view_count = 0;
        self.rejected_views = 0;
    }
}

/// Clears the previous frame's retained dispatch resources before Core3d starts
/// recording the next frame.
pub(crate) fn raytrace_begin_frame(mut resources: ResMut<RayTraceFrameResources>) {
    resources.clear();
}

/// Records one bounded production RT probe for the current view.
///
/// The probe is intentionally one center ray per view: it has negligible cost,
/// is deterministic, and proves the full production path without imposing a
/// hidden per-pixel RT budget on scenes that have not enabled an RT shading
/// feature. The dispatch output is retained with its exact view and selection
/// identity for downstream shadow/reflection consumers.
pub(crate) fn raytrace_probe_pass(
    settings: Res<super::super::shading::PrismShadingSettings>,
    view: ViewQuery<&ExtractedView>,
    visibility: UnifiedVisibilityReader,
    device: Res<RenderDevice>,
    traversal: Res<GpuRayTraversal>,
    acceleration: Res<RenderWorldAcceleration>,
    mut resources: ResMut<RayTraceFrameResources>,
    mut ctx: RenderContext,
) {
    if !settings.enable_ray_tracing {
        return;
    }

    let extracted = view.into_inner();
    let Some(view_handle) = visibility.view_handle(extracted.retained_view_entity) else {
        resources.rejected_views = resources.rejected_views.saturating_add(1);
        return;
    };
    resources.view_count = resources.view_count.saturating_add(1);

    let world_from_view = extracted.world_from_view.to_matrix();
    let origin = world_from_view.w_axis.truncate();
    let direction = world_from_view
        .transform_vector3(Vec3::NEG_Z)
        .normalize_or_zero();
    if direction.length_squared() <= f32::EPSILON {
        resources.rejected_views = resources.rejected_views.saturating_add(1);
        return;
    }

    let ray = Ray::new(origin.to_array(), direction.to_array(), 1.0e-3, 1.0e6);
    let Some(dispatch) = traversal.record_view_tlas_walk(
        &device,
        ctx.command_encoder(),
        &acceleration,
        view_handle,
        acceleration.selection_revision(),
        &[ray],
        super::abi::RAYTRACE_MODE_CLOSEST,
    ) else {
        resources.rejected_views = resources.rejected_views.saturating_add(1);
        return;
    };
    resources.dispatches.push(dispatch);
}
