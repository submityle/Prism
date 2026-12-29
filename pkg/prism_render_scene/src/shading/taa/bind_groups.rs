//! Per-view preparation of the TAA resolve's group-0 bind group.
//!
//! Mirrors [`super::super::ssr::temporal`]'s bind-group preparation: for every
//! view carrying both a resident [`ViewVisibilityBuffer`] (holding the
//! composited `scene_color` and the motion-vector G-buffer) and a resolved
//! [`ViewTaa`] (the ping-pong history slots), it assembles the six-entry
//! group-0 bind group in the byte-identical order the resolve pipeline layout
//! and `taa_resolve.wesl` declare:
//!
//! * binding 0 — this frame's composited `scene_color` (`textureLoad`ed),
//! * binding 1 — the previous-frame history (sampled at the reprojected UV),
//! * binding 2 — the bilinear clamp history sampler,
//! * binding 3 — the write-only `rgba16float` resolved output, and
//! * binding 4 — the resolve's `rg16float` motion-vector G-buffer, and
//! * binding 5 — the independent `R8Unorm` TAA reactive mask.

use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{BindGroup, BindGroupEntries},
    renderer::RenderDevice,
};

use super::super::resources::ViewVisibilityBuffer;
use super::pipeline::TaaResolvePipeline;
use super::resources::ViewTaa;
use crate::gpu::fabric_history::FabricHistoryBinding;
use prism_render_driver::TextureViewId;

/// The TAA resolve's group-0 bind group for a single view. Present only when
/// both the visibility buffer (`scene_color` + motion) and the ping-pong
/// history are resident.
#[derive(Component)]
pub(crate) struct ViewTaaBindGroup {
    group: BindGroup,
    producer: FabricHistoryBinding,
    history_valid: bool,
    input_views: [TextureViewId; 3],
}

fn input_views(visibility: &ViewVisibilityBuffer) -> [TextureViewId; 3] {
    [
        visibility.scene_color_rhi_view().id(),
        visibility.motion_vectors_rhi().1.id(),
        visibility.reactive_mask_rhi().1.id(),
    ]
}

impl ViewTaaBindGroup {
    /// The prepared group-0 bind group bound by the resolve dispatch.
    pub(crate) fn group(&self) -> &BindGroup {
        &self.group
    }

    /// Reject a preparation epoch whose native bindings no longer match the
    /// exact resources declared to Fabric. This also covers same-frame input
    /// replacement and fallback/history changes without a new allocation.
    pub(crate) fn matches(&self, visibility: &ViewVisibilityBuffer, taa: &ViewTaa) -> bool {
        self.producer == taa.producer()
            && self.history_valid == taa.valid()
            && self.input_views == input_views(visibility)
    }
}

/// `PrepareBindGroups` system building [`ViewTaaBindGroup`] for every view with
/// a resident [`ViewVisibilityBuffer`] and a resolved [`ViewTaa`].
pub(crate) fn prepare_taa_bind_groups(
    mut commands: Commands,
    pipeline: Res<TaaResolvePipeline>,
    device: Res<RenderDevice>,
    views: Query<(Entity, &ViewVisibilityBuffer, &ViewTaa)>,
    stale: Query<
        Entity,
        (
            With<ViewTaaBindGroup>,
            Or<(Without<ViewVisibilityBuffer>, Without<ViewTaa>)>,
        ),
    >,
) {
    for entity in &stale {
        commands.entity(entity).remove::<ViewTaaBindGroup>();
    }
    for (entity, visibility, taa) in &views {
        let group = device.create_bind_group(
            "prism TAA resolve",
            pipeline.layout(),
            // Order mirrors `taa_resolve.wesl`: scene_color(0), history(1),
            // sampler(2), taa_out(3), motion(4), reactive(5).
            &BindGroupEntries::sequential((
                visibility.scene_color_view(),
                if taa.valid() {
                    taa.read_view()
                } else {
                    // The fallback has no imported temporal dependency. Bind
                    // its already-declared current input, not an unpublished
                    // history allocation hidden from the Fabric graph.
                    visibility.scene_color_view()
                },
                pipeline.sampler(),
                taa.write_view(),
                visibility.motion_vectors_view(),
                visibility.reactive_mask_view(),
            )),
        );
        commands.entity(entity).insert(ViewTaaBindGroup {
            group,
            producer: taa.producer(),
            history_valid: taa.valid(),
            input_views: input_views(visibility),
        });
    }
}
