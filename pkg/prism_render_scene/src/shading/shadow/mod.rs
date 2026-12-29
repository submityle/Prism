//! GPU shadow-visibility subsystem for the shading resolve pass.
//!
//! The shadow evaluation math lives in `shaders/shadow.wesl`, the WESL twin of
//! the CPU golden reference in `prism_render_shading::shadow`.  It computes the
//! analytic `visibility` term (directional cascaded shadow maps with PCF/PCSS,
//! and omnidirectional point-light cube distance maps) that the resolve pass
//! multiplies into each light's contribution.
//!
//! This module owns the WESL compilation coverage for both the shadow-sampling
//! shader (`shadow.wesl`) and the shadow-map depth-raster pass
//! (`shadow_depth.wesl`) that fills the atlas.  The depth pass renders scene
//! geometry from each shadow view (a directional cascade, a spot frustum, or a
//! point-light cube face) and stores NDC depth or range-normalized distance in
//! the atlas layer's `.r` channel.  Directional cascade matrices come from
//! `prism_render_shading::shadow::csm`; atlas layer assignment comes from
//! `prism_render_shading::shadow::atlas`.
//!
//! The device-side pipeline object construction, per-layer uniform upload, draw
//! submission, and resolve-side atlas bindings are all wired by the shading
//! plugin. CPU planning and standalone shader tests define the portable
//! contract; backend readback evidence is recorded separately when available.

mod abi;
mod bindings;
mod depth_pass;
mod pipeline;
mod provider;
mod resources;
mod settings;
mod systems;

/// Stable identity shared by atlas requests, GPU shadow records, depth draws,
/// and virtual-shadow page keys.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct ShadowAllocationId(u32);

impl ShadowAllocationId {
    pub(crate) const POINT_BASE: u32 = 1 << 16;
    pub(crate) const SPOT_BASE: u32 = 1 << 17;

    pub(crate) const fn directional(light_index: u32) -> Self {
        Self(light_index)
    }

    pub(crate) const fn point(light_index: u32) -> Self {
        Self(Self::POINT_BASE.saturating_add(light_index))
    }

    pub(crate) const fn spot(light_index: u32) -> Self {
        Self(Self::SPOT_BASE.saturating_add(light_index))
    }

    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub(crate) const fn raw(self) -> u32 {
        self.0
    }

    /// Encodes identity in the existing non-zero `enabled` ABI field. The
    /// shader only tests this field for zero, so no shader or stride change is
    /// required while every active GPU record remains identity-bearing.
    pub(crate) const fn gpu_token(self) -> u32 {
        self.0.saturating_add(1)
    }

    pub(crate) const fn from_gpu_token(token: u32) -> Option<Self> {
        if token == 0 {
            None
        } else {
            Some(Self(token - 1))
        }
    }
}

pub(crate) use bindings::ShadowBindGroup;
pub(crate) use depth_pass::{
    prepare_shadow_depth_uniform, queue_shadow_depth, shadow_depth_pass, ShadowDepthDrawList,
    ShadowDepthViewOffsets,
};
pub(crate) use pipeline::{
    init_shadow_depth_pipeline, register_shadow_depth_shader, ShadowDepthPipeline,
    ShadowDepthViewUniform,
};
pub(crate) use provider::{
    produce_shadow_frame, ShadowProviderDiagnostics, ShadowProviderLightKind,
    ShadowProviderRejection,
};
pub(crate) use resources::{
    ExtractedShadows, ShadowAtlas, ShadowAtlasConfig, ShadowGpuBuffers,
    DEFAULT_SHADOW_ATLAS_LAYERS, DEFAULT_SHADOW_ATLAS_RESOLUTION,
};
pub(crate) use settings::PrismShadowSettings;
pub(crate) use systems::{
    ensure_shadow_atlas, prepare_shadow_bind_group, rebuild_shadow_buffers, write_shadow_buffers,
};

#[cfg(test)]
mod shader_tests;
