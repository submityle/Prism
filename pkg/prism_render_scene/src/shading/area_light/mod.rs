//! `LTC` (Linearly Transformed Cosines, Heitz et al. 2016) area-light support
//! for the scene render world.
//!
//! The `CPU` golden lives in [`prism_render_shading::gi::area_light`]; this
//! module is the render-world plumbing that will drive polygonal area lights
//! through the clustered-lighting resolve path. Block 1 lands the
//! self-contained, non-invasive pieces that build and verify independently of
//! the resolve hot path:
//!
//! * [`abi`] — the `repr(C)` std430 twins ([`GpuAreaLight`](abi::GpuAreaLight)
//!   storage record and the [`GpuAreaLightLtcParams`](abi::GpuAreaLightLtcParams)
//!   immediate block) shared with `shaders/area_light_ltc.wesl`.
//! * [`settings`] — the opt-in [`PrismAreaLightSettings`] resource folding the
//!   golden `LTC`-`LUT` bake tunables.
//! * [`resources`] — the `CPU` bake of the `LTC` look-up table and its upload to
//!   two `Rgba32Float` textures ([`init_area_light_ltc_lut`]).
//!
//! The scene `WESL` kernel inlines the rectangle LTC maths and uses deterministic
//! fixed-sample estimators for disk and tube shapes. The ABI, CPU conversion,
//! shader path and render-world upload are tested as one contract.

mod abi;
mod buffers;
mod extract;
mod resources;
mod settings;

pub(crate) use abi::GpuAreaLight;
pub(crate) use buffers::{
    rebuild_area_light_buffers, write_area_light_buffers, AreaLightGpuBuffer,
};
pub(crate) use extract::{extract_area_lights, ExtractedAreaLights};
pub(crate) use resources::{init_area_light_ltc_lut, AreaLightLtcLut};
pub(crate) use settings::PrismAreaLightSettings;

#[cfg(test)]
mod shader_tests;
