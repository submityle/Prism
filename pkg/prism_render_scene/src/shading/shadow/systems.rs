//! Render-schedule systems that keep the shadow atlas allocation, the shadow
//! storage buffers, and the shadow bind group up to date for the resolve pass.

use bevy_ecs::prelude::*;
use bevy_render::renderer::{RenderDevice, RenderQueue};
use bevy_render::view::ExtractedView;

use super::super::virtual_shadow::VsmPrimaryLight;
use super::ShadowAllocationId;
use super::{
    bindings::ShadowBindGroup,
    provider::produce_shadow_frame,
    resources::{ExtractedShadows, ShadowAtlas, ShadowAtlasConfig, ShadowGpuBuffers},
    settings::PrismShadowSettings,
};
use crate::scene_lighting::SceneLightInputs;

/// Reallocates the atlas array texture when the requested [`ShadowAtlasConfig`]
/// changes (resolution or layer budget), leaving it untouched otherwise.
///
/// Runs in `PrepareResources` so a freshly sized atlas is available before the
/// bind group is (re)built later in the frame.
pub(crate) fn ensure_shadow_atlas(
    config: Res<ShadowAtlasConfig>,
    mut atlas: ResMut<ShadowAtlas>,
    device: Res<RenderDevice>,
) {
    atlas.ensure(&device, *config);
}

/// Repacks the per-frame [`ExtractedShadows`] into the GPU staging arrays.
///
/// Runs in `PrepareResources` so the packed data is ready before the flush
/// stage writes it to the device.
pub(crate) fn rebuild_shadow_buffers(
    mut shadows: ResMut<ExtractedShadows>,
    lights: Res<SceneLightInputs>,
    settings: Res<PrismShadowSettings>,
    atlas_config: Res<ShadowAtlasConfig>,
    views: Query<&ExtractedView>,
    mut primary_light: ResMut<VsmPrimaryLight>,
    mut buffers: ResMut<ShadowGpuBuffers>,
) {
    let primary = lights
        .directionals
        .iter()
        .enumerate()
        .find_map(|(light_index, light)| {
            let direction = light.direction_to_light;
            let length = (direction[0] * direction[0]
                + direction[1] * direction[1]
                + direction[2] * direction[2])
                .sqrt();
            (length > 1.0e-5 && length.is_finite()).then_some((
                bevy_math::Vec3::new(
                    -direction[0] / length,
                    -direction[1] / length,
                    -direction[2] / length,
                ),
                ShadowAllocationId::directional(light_index as u32),
            ))
        });
    primary_light.direction = primary.map(|(direction, _)| direction);
    primary_light.allocation_id = primary.map(|(_, allocation_id)| allocation_id);
    let view = views.iter().next();
    let diagnostics = produce_shadow_frame(&lights, view, *settings, *atlas_config, &mut shadows);
    shadows.diagnostics = diagnostics;
    buffers.rebuild(&shadows);
}

/// Flushes the staged shadow arrays to the GPU.
pub(crate) fn write_shadow_buffers(
    mut buffers: ResMut<ShadowGpuBuffers>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    buffers.upload(&device, &queue);
}

/// (Re)builds the shadow bind group once the atlas exists and the buffers have
/// uploaded.
pub(crate) fn prepare_shadow_bind_group(
    atlas: Res<ShadowAtlas>,
    buffers: Res<ShadowGpuBuffers>,
    mut bindings: ResMut<ShadowBindGroup>,
    device: Res<RenderDevice>,
) {
    bindings.prepare(&device, &atlas, &buffers);
}
