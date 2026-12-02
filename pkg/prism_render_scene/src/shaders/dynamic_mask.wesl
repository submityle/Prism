//! The procedural dissolve mask and its coverage, shared by the shading resolve
//! (which lights the cut line) and the raster blend/alpha-test passes (which
//! consume the cut as coverage). §17.1.
//!
//! Delegates to the canonical material coverage module, so
//! the forward raster pipelines can import the coverage without dragging the
//! whole BSDF module graph in with it.
//!
//! Mirrors `prism_render_shading::dynamic::{dissolve_mask, dissolve_coverage}`:
//! the mask is a hash of the *quantised* surface cell, so the cut is stable
//! under sub-cell motion (no shimmer) and needs no authored mask map or extra
//! binding — and both lines derive it identically.

import prism_render_material::shaders::material_coverage::{
    prism_dissolve_mask,
    prism_dissolve_coverage,
};

/// The procedural dissolve mask for one surface cell, in `[0, 1)`.
fn dyn_dissolve_mask(cell: vec2<f32>) -> f32 {
    return prism_dissolve_mask(cell);
}

/// Share of the pixel that survives the cut, in `[0, 1]`.
///
/// Multiply this into the material's alpha where alpha is consumed (alpha test /
/// blend), and use the same value's complement to light the rim in the shading
/// resolve, so the visible edge and the coverage edge cannot disagree.
fn dyn_dissolve_coverage(dissolve: f32, cell: vec2<f32>) -> f32 {
    return prism_dissolve_coverage(dissolve, cell);
}
