//! Geometric coverage, independent of radiance and optical transmittance.
//!
//! Opaque classes keep their binary raster contract: authored base alpha is
//! payload, while explicit optical coverage and dissolve cut the geometry.
//! Masked classes test sampled opacity, and blend classes retain its fraction.

use prism_render_material::MaterialRenderClass;

/// The same per-surface coverage decision consumed by raster and ray passes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialCoverage {
    /// Sampled base alpha times geometry opacity, before geometric masking.
    pub source_opacity: f32,
    /// Class occupancy, retaining explicit fractional optical geometry coverage.
    pub coverage: f32,
}

/// Evaluate a coverage decision without clamping malformed authored inputs.
///
/// `optical_coverage` is the geometry mask returned by the optical program,
/// never its beam transmittance or its BSDF mixing weight. Fully dissolved or
/// zero optical coverage is a hole even when the alpha-test cutoff is zero.
#[must_use]
pub fn evaluate_material_coverage(
    class: MaterialRenderClass,
    base_alpha: f32,
    geometry_opacity: f32,
    optical_coverage: f32,
    alpha_cutoff: f32,
    dissolve: f32,
    cell: [f32; 2],
) -> Option<MaterialCoverage> {
    if [
        base_alpha,
        geometry_opacity,
        optical_coverage,
        alpha_cutoff,
        dissolve,
    ]
    .iter()
    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        || cell.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let source_opacity = base_alpha * geometry_opacity;
    let dissolve_mask = crate::dynamic::dissolve_coverage(dissolve, cell);
    let mask = optical_coverage * dissolve_mask;
    let coverage = match class {
        MaterialRenderClass::Opaque | MaterialRenderClass::OpaqueTwoSided => {
            if dissolve_mask > 0.0 && dissolve_mask >= alpha_cutoff {
                optical_coverage
            } else {
                0.0
            }
        }
        MaterialRenderClass::Masked | MaterialRenderClass::MaskedTwoSided => {
            let alpha = source_opacity * mask;
            if alpha > 0.0 && alpha >= alpha_cutoff {
                1.0
            } else {
                0.0
            }
        }
        MaterialRenderClass::Transmissive
        | MaterialRenderClass::Transparent
        | MaterialRenderClass::Additive => source_opacity * mask,
    };
    Some(MaterialCoverage {
        source_opacity,
        coverage,
    })
}

#[cfg(test)]
#[path = "../text/unit/material_coverage.rs"]
mod tests;
