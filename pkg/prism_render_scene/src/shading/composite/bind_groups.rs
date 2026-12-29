//! Per-view preparation of the composite bind group alternatives.
//!
//! The composite pass owns a single bind group (**group 0**), holding the
//! three resolve outputs that live on the view's [`ViewVisibilityBuffer`]:
//!
//! * binding 0 — `scene_color`, the linear HDR radiance the resolve compute
//!   pass wrote (sampled as a non-filterable float texture),
//! * binding 1 — `visibility_ids`, and
//! * binding 2 — `visibility_metadata`, both integer targets the fragment
//!   shader reads to distinguish covered pixels from the background sentinel,
//!   and
//! * binding 3 — the persistent per-view exposure state (read-only storage),
//!   whose `adapted_exposure` multiplier the fragment applies to the radiance
//!   before writing it out (a stationary `1.0` when auto-exposure is disabled).
//!
//! The entry order here is byte-identical to the `@group(0) @binding(N)`
//! declarations in `shaders/composite.wesl`, and the layout is fetched from the
//! [`PipelineCache`] using the *same* descriptor the pipeline specializes with,
//! so the bind group can never drift from the pipeline it feeds.
//!
//! A view whose [`ViewVisibilityBuffer`] was dropped this frame (the Prism path
//! is disabled or MSAA is active) has nothing to composite and no live textures
//! to bind, so its stale [`ViewCompositeBindGroup`] is removed. [`super::node`]
//! treats a present component as "safe to record".

use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{BindGroup, BindGroupEntries, PipelineCache},
    renderer::RenderDevice,
    view::ExtractedView,
};

use crate::gpu::fabric_history::FabricHistoryBinding;

use super::super::exposure::ViewExposureBuffers;
use super::super::resources::ViewVisibilityBuffer;
use super::pipeline::ShadingCompositePipeline;

/// The composite pass' group-0 bind group alternatives for one view.
///
/// Present only when the view's resolve outputs are resident; its absence is
/// the composite node's signal to skip the view this frame.
#[derive(Component)]
pub(crate) struct ViewCompositeBindGroup(pub(super) CompositeBindGroups<BindGroup>);

/// Keep the raw input available until the render node can observe successful
/// encoding. Generic handles let the routing policy be tested without a GPU.
pub(super) struct CompositeBindGroups<T> {
    fallback: T,
    taa: Option<(FabricHistoryBinding, T)>,
}

impl<T> CompositeBindGroups<T> {
    fn prepare<S>(
        raw: &S,
        taa: Option<(&S, FabricHistoryBinding)>,
        upscale: Option<&S>,
        mut create: impl FnMut(&S) -> T,
    ) -> Self {
        // Preserve the existing upscale route and priority. Do not allocate
        // unused raw/TAA groups or let a TAA fallback override upscale output.
        if let Some(upscale) = upscale {
            return Self {
                fallback: create(upscale),
                taa: None,
            };
        }
        Self {
            fallback: create(raw),
            taa: taa.map(|(view, producer)| (producer, create(view))),
        }
    }

    pub(super) fn select(
        &self,
        frame: u64,
        current_producer: Option<FabricHistoryBinding>,
        is_encoded: impl FnOnce(FabricHistoryBinding) -> bool,
    ) -> &T {
        if let Some((producer, group)) = &self.taa {
            if producer.binding.frame == frame
                && Some(*producer) == current_producer
                && is_encoded(*producer)
            {
                return group;
            }
        }
        &self.fallback
    }
}

/// `PrepareBindGroups` system building [`ViewCompositeBindGroup`] for every
/// view whose [`ViewVisibilityBuffer`] (and thus the resolve outputs it holds)
/// has been allocated this frame, and dropping the component for views whose
/// buffer is gone so no bind group can outlive the textures it references.
pub(crate) fn prepare_shading_composite_bind_groups(
    mut commands: Commands,
    pipeline: Res<ShadingCompositePipeline>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    views: Query<
        (
            Entity,
            Option<&ViewVisibilityBuffer>,
            Option<&super::super::taa::ViewTaa>,
            Option<&super::super::upscale::ViewUpscale>,
            Option<&ViewExposureBuffers>,
        ),
        With<ExtractedView>,
    >,
) {
    let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);
    for (entity, visibility, taa, upscale, exposure) in &views {
        let Some(visibility) = visibility else {
            commands.entity(entity).remove::<ViewCompositeBindGroup>();
            continue;
        };
        // The exposure state buffer is created for every view with a resident
        // visibility buffer and a known viewport; if it has not landed yet (a
        // view still without an extent on its first frame) there is nothing to
        // composite this frame, so drop any stale bind group and wait.
        let Some(exposure) = exposure else {
            commands.entity(entity).remove::<ViewCompositeBindGroup>();
            continue;
        };
        let (ids, metadata) = visibility.attachments();
        // Presence of ViewTaa only proves preparation, not that its pipeline
        // was ready or its exact producer was encoded. Select TAA at draw time.
        let bind_groups = CompositeBindGroups::prepare(
            visibility.scene_color_view(),
            taa.map(|taa| (taa.write_view(), taa.producer())),
            upscale.map(|upscale| upscale.upscale_out_view()),
            |scene_color| {
                device.create_bind_group(
                    "prism composite",
                    &layout,
                    // Order mirrors `composite.wesl`: scene_color(0), ids(1),
                    // metadata(2), exposure_state(3).
                    &BindGroupEntries::sequential((
                        scene_color,
                        ids,
                        metadata,
                        exposure.state_buffer().as_entire_binding(),
                    )),
                )
            },
        );
        commands
            .entity(entity)
            .insert(ViewCompositeBindGroup(bind_groups));
    }
}

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;
