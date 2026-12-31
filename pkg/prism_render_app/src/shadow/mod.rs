//! Conventional shadow mapping for directional lights.
//!
//! The module is split along the only seam that lets each half be tested for
//! what it actually claims:
//!
//! - [`cascade`] is pure policy: split distances and the orthographic light
//!   matrix of every cascade, as a function of (camera position, light
//!   direction, policy). No GPU handle, no clock, no global state, so the
//!   composite's cascade *selection* and the caster's cascade *fit* are
//!   verified to use one metric.
//! - [`composite`] is the sampling contract: the uniform bytes the shader
//!   reads, the bias policy derived from each cascade's texel size, the PCF
//!   kernel, and the documented fallback (`1.0`, unshadowed) with a
//!   structured reason. Its WGSL lives here as a constant and is asserted
//!   against the production composite source.
//! - [`map`] owns the GPU objects: one `Depth32Float` array per device
//!   generation, one view per layer, a comparison sampler, the uniform
//!   buffers and the bind groups. Everything is created per device generation
//!   and per cascade resolution, never as a fixed-size global singleton.
//! - [`caster`] draws scene geometry into those depth layers with a
//!   depth-only pipeline specialized per mesh vertex layout.
//!
//! # Fallback policy
//!
//! Shadow visibility is a *multiplier* on the directional light's artistic
//! `visibility`. A missing shadow map, a failed cascade fit, a fragment beyond
//! the last split, or a fragment projected outside its cascade's texel
//! rectangle all resolve to `1.0` — never `0.0` — so a broken shadow path
//! loses contrast instead of blacking the frame out, and every one of those
//! transitions records a [`ShadowFallback`] reason in [`ShadowDiagnostics`].
//! Silently leaking light is a diagnostics failure, not a rendering choice.

pub mod cascade;
pub mod caster;
pub mod composite;
pub mod frame;
pub mod map;

pub use cascade::{
    CASCADE_COUNT, CascadeChain, CascadeConfig, CascadeError, CascadeFit, CascadeFitSource,
    CascadeSelection, CascadeSplits, DEFAULT_CASCADE_RESOLUTION, MAX_SHADOW_DIRECTIONALS,
    MIN_CASCADE_RESOLUTION,
};
pub use composite::{
    AREA_SHADOW_SLOTS, SHADOW_AREA_LAYER_BASE, SHADOW_CASCADE_SLOTS, SHADOW_CASCADE_STRIDE,
    SHADOW_CUBE_FACES, SHADOW_MATRIX_COUNT, SHADOW_MATRIX_STRIDE, SHADOW_POINT_CUBES,
    SHADOW_POINT_LAYER_BASE, SHADOW_POINT_PCF_TAPS, SHADOW_POINT_SLOTS, SHADOW_POINT_STRIDE,
    SHADOW_POINT_TAP_BUDGET, SHADOW_SPOT_DEPTH_RATIO, SHADOW_SPOT_LAYER_BASE,
    SHADOW_SPOT_PCF_TAPS, SHADOW_SPOT_SLOTS, SHADOW_SPOT_STRIDE, SHADOW_SPOT_TAP_BUDGET,
    SHADOW_TOTAL_SLOTS, SHADOW_UNIFORM_BYTES, ShadowAreaLight, ShadowAreaSlot, ShadowCascadeSlot,
    ShadowDiagnostics, ShadowDirectional, ShadowFallback, ShadowFramePlan, ShadowFramePolicy,
    ShadowPointLight, ShadowPointSlot, ShadowSpotLight, ShadowSpotSlot, ShadowUniforms,
    spot_cos_outer,
};
pub use caster::{ShadowCasterBatch, batch_shadow_casters, record_shadow_caster_batch};
pub use frame::{ShadowGpuResources, ShadowPrepared};
pub use map::{SHADOW_GROUP, ShadowMapPool, ShadowMapPoolError};

// The full-frame GPU shadow acceptance renders a real app frame (directional
// light, caster pass, composite readback), so its body lives in `text/unit`
// per the repository's test layout rule.
#[cfg(test)]
mod shadow_gpu {
    include!("../../text/unit/shadow_gpu.rs");
}

// The CPU mirror of the composite's area-shadow sampling schedule lives in
// `text/unit` with the other acceptance bodies.
#[cfg(test)]
mod area_mirror {
    include!("../../text/unit/shadow_area_mirror.rs");
}

// The CPU mirror of the spot path: the cone gate, the range gate, the
// slope-scaled bias and the 3x3 comparison kernel, with a texel-read counter so
// "outside the cone touches nothing" is asserted rather than inferred.
#[cfg(test)]
mod spot_mirror {
    include!("../../text/unit/shadow_spot_mirror.rs");
}

// The CPU mirror of the point path: face selection, the projection, the range
// and face-square gates, and the 3x3 comparison kernel, each with the same
// texel-read counter so "rejected before the map" is asserted, not assumed.
#[cfg(test)]
mod point_mirror {
    include!("../../text/unit/shadow_point_gpu_mirror.rs");
}

// The point cube's acceptance on real Metal: one emitter, six layers, the
// receiver darkening, and a 24-azimuth sweep across the six face seams.
#[cfg(test)]
mod point_gpu {
    include!("../../text/unit/shadow_point_gpu.rs");
}
