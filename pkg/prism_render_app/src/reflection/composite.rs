//! The composite reflection channel: its uniform contract, its `WGSL` helper,
//! and the `CPU` mirror the formula is pinned against.
//!
//! The composite kernel already sums five response lanes
//! (`composite_material.wesl:405`: direct, indirect diffuse, reflection,
//! transmission, emission). Reflection is the one still hard-coded to zero, and
//! this module supplies the value that fills it without reopening any of the
//! other four.
//!
//! # Formula
//!
//! The provider is the split sum of the registered `ProbeSplitSum` reference
//! (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:421`):
//!
//! ```text
//! L = prefiltered(R, lod(roughness)) · (F0·scale + bias)
//!   + E(N)/π · F_ms(E_avg, F_avg) · (1 - E_ss(NoV, roughness))
//! ```
//!
//! with `R = normalize(2(N·V)N - V)`. The scalar factors are the analytic,
//! tabulated-nowhere fits in `particle::ggx_energy_compensation`:
//!
//! * `E_ss = 1 - alpha·(0.35 + 0.25·(1 - mu)²)` — `:100`
//! * `E_avg = 1 - alpha·(0.35 + 0.25/6)` — `:126`
//! * `F_avg = F0 + (1 - F0)/21` — `:142`
//! * `F_ms = F_avg²·E_avg / (1 - F_avg·(1 - E_avg))` — `:168`
//!
//! and `lod` is `particle::env_brdf_split_sum::prefilter_mip_lod` (`:348`).
//!
//! [`mirror`] restates those four fits plus the `DFG` lattice in plain `Rust`,
//! and `text/unit/lighting_reflection_split_sum.rs` asserts the mirror matches
//! the oracle bit for bit. That is what pins the `WGSL` below: the shader is a
//! second transcription of the same expressions, and a drift in either
//! transcription shows up as a `D1` failure only after a `GPU` round trip, which
//! is far more expensive to diagnose than a mirror test.
//!
//! # Why the reflection term does not double-count
//!
//! Design §8.2 requires a disjoint partition rather than two estimators of the
//! same integral. Direct lighting owns the light sources, GI owns the
//! *non-environment* next-event diffuse exit, and this term owns the environment
//! seen through the specular lobe; the single factor already carries `Fresnel`
//! and masking, and the multiple-scatter factor restores only the `1 - E_ss` the
//! single scatter dropped. Nothing here multiplies ambient occlusion, the metal
//! diffuse weight, or coverage — those scale the diffuse lanes only
//! (`lighting_gpu.rs:1058`).

use crate::reflection::REFLECTION_UNIFORM_BYTES;

/// The environment radiance cube and the `DFG` table are uploaded and valid.
///
/// With this bit clear the shader returns zero for the whole reflection term,
/// which reproduces the current behaviour bit for bit and never samples a cube
/// that was allocated but not yet written.
pub const REFLECTION_FLAG_ENVIRONMENT: u32 = 1;

/// The irradiance cube is uploaded, so the multiple-scattering term may be
/// evaluated. With this bit clear the shader keeps single scattering only, which
/// under-reports energy instead of inventing it.
pub const REFLECTION_FLAG_MULTISCATTER: u32 = 2;

/// The `DFG` lookup table is uploaded. With this bit clear the shader falls back
/// to a constant `(scale, bias) = (1, 0)`, i.e. `F0` reflectance with no
/// Fresnel/masking correction, rather than reading an unwritten table.
pub const REFLECTION_FLAG_DFG: u32 = 4;

/// The `GPU`-visible reflection uniforms, `16` bytes, `std140`-compatible.
///
/// The block is uploaded once per environment revision. `lod_bias` is reserved
/// and stays `0`: any bias would shift the roughness-to-`lod` mapping away from
/// `prefilter_mip_lod` and silently break the `D1` gate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ReflectionUniforms {
    /// Levels in the uploaded radiance cube (`1` disables the roughness range).
    pub mip_count: u32,
    /// Face edge of the uploaded irradiance cube.
    pub irradiance_edge: u32,
    /// Bit set of `REFLECTION_FLAG_*`.
    pub flags: u32,
    /// Reserved `LOD` bias; always `0`.
    pub lod_bias: f32,
}

impl ReflectionUniforms {
    /// Uniforms for "no environment uploaded": every flag clear, zero counts.
    #[must_use]
    pub const fn absent() -> Self {
        Self {
            mip_count: 0,
            irradiance_edge: 0,
            flags: 0,
            lod_bias: 0.0,
        }
    }

    /// Uniforms for a fully uploaded environment.
    #[must_use]
    pub const fn uploaded(mip_count: u32, irradiance_edge: u32) -> Self {
        Self {
            mip_count,
            irradiance_edge,
            flags: REFLECTION_FLAG_ENVIRONMENT | REFLECTION_FLAG_MULTISCATTER | REFLECTION_FLAG_DFG,
            lod_bias: 0.0,
        }
    }

    /// Packs the block into its `WGSL` `std140` byte image, little-endian.
    ///
    /// Written by hand rather than derived so the crate needs no `unsafe` and no
    /// layout-punning trait, and so the byte order is explicit at the upload
    /// site.
    #[must_use]
    pub fn to_bytes(self) -> [u8; REFLECTION_UNIFORM_BYTES as usize] {
        let mut bytes = [0_u8; REFLECTION_UNIFORM_BYTES as usize];
        bytes[0..4].copy_from_slice(&self.mip_count.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.irradiance_edge.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.flags.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.lod_bias.to_le_bytes());
        bytes
    }
}

/// `WGSL` helper source appended after the composite material kernel.
///
/// The snippet declares its own group-0 bindings (`2`, `3`, `7`, `8`, `9`) and
/// defines one entry point helper. It takes `f0` as a parameter instead of
/// reading a `SurfaceSample`, because the mixing site already computes
/// `f0 = mix(dielectric_f0(surface), surface.base_color, metallic)`
/// (`shaders/native/brdf.wesl:1196`) and re-deriving it inside the snippet would
/// be a second source of truth for the same value.
///
/// The formula is a transcription of [`mirror`]; the unit test asserts every
/// constant in this string against the oracle so the two cannot drift apart
/// silently.
pub const REFLECTION_SAMPLING_WGSL: &str = r"
struct ReflectionUniforms {
    mip_count: u32,
    irradiance_edge: u32,
    flags: u32,
    lod_bias: f32,
};

@group(0) @binding(2) var reflection_environment_cube: texture_cube<f32>;
@group(0) @binding(3) var reflection_irradiance_cube: texture_cube<f32>;
@group(0) @binding(7) var reflection_environment_sampler: sampler;
@group(0) @binding(8) var reflection_dfg_lut: texture_2d<f32>;
@group(0) @binding(9) var<uniform> reflection_uniforms: ReflectionUniforms;

const REFLECTION_FLAG_ENVIRONMENT: u32 = 1u;
const REFLECTION_FLAG_MULTISCATTER: u32 = 2u;
const REFLECTION_FLAG_DFG: u32 = 4u;

const REFLECTION_DEFICIT_BASE: f32 = 0.35;
const REFLECTION_DEFICIT_GRAZING: f32 = 0.25;
const REFLECTION_MIN_DENOM: f32 = 1.0e-6;
const REFLECTION_FRESNEL_TAIL: f32 = 21.0;

fn reflection_clamp01(value: f32) -> f32 {
    return clamp(value, 0.0, 1.0);
}

// prefilter_mip_lod: roughness * (mip_count - 1), mirroring
// particle/env_brdf_split_sum.rs:348.
fn reflection_mip_lod(roughness: f32) -> f32 {
    let levels = max(reflection_uniforms.mip_count, 1u);
    if (levels <= 1u) {
        return 0.0;
    }
    return reflection_clamp01(roughness) * f32(levels - 1u);
}

// single_scatter_directional_albedo: 1 - alpha*(0.35 + 0.25*(1-mu)^2), mirroring
// particle/ggx_energy_compensation.rs:100.
fn reflection_single_scatter_albedo(mu: f32, perceptual: f32) -> f32 {
    let cos_theta = reflection_clamp01(mu);
    let roughness = reflection_clamp01(perceptual);
    let alpha = roughness * roughness;
    let grazing = 1.0 - cos_theta;
    let grazing_sq = grazing * grazing;
    return 1.0 - alpha * (REFLECTION_DEFICIT_BASE + REFLECTION_DEFICIT_GRAZING * grazing_sq);
}

// average_albedo: 1 - alpha*(0.35 + 0.25/6), mirroring
// particle/ggx_energy_compensation.rs:126.
fn reflection_average_albedo(perceptual: f32) -> f32 {
    let roughness = reflection_clamp01(perceptual);
    let alpha = roughness * roughness;
    return 1.0 - alpha * (REFLECTION_DEFICIT_BASE + REFLECTION_DEFICIT_GRAZING / 6.0);
}

// average_fresnel: F0 + (1 - F0)/21, mirroring
// particle/ggx_energy_compensation.rs:142.
fn reflection_average_fresnel(f0: f32) -> f32 {
    let base = reflection_clamp01(f0);
    return base + (1.0 - base) / REFLECTION_FRESNEL_TAIL;
}

// multiscatter_fresnel_scale: F^2*E / max(1 - F*(1-E), 1e-6), mirroring
// particle/ggx_energy_compensation.rs:168.
fn reflection_fresnel_energy_scale(e_avg: f32, f_avg: f32) -> f32 {
    let energy = reflection_clamp01(e_avg);
    let fresnel = reflection_clamp01(f_avg);
    let numerator = fresnel * fresnel * energy;
    let denominator = 1.0 - fresnel * (1.0 - energy);
    return numerator / max(denominator, REFLECTION_MIN_DENOM);
}

// Per-channel F_ms, because F0 is RGB: the same three factors, evaluated
// component-wise in the order the oracle uses.
fn reflection_multiscatter_scale(e_avg: f32, f0: vec3<f32>) -> vec3<f32> {
    let base = clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0));
    let f_avg = base + (vec3<f32>(1.0) - base) / REFLECTION_FRESNEL_TAIL;
    let energy = vec3<f32>(reflection_clamp01(e_avg));
    let numerator = f_avg * f_avg * energy;
    let denominator = 1.0 - f_avg * (1.0 - energy);
    return numerator / max(denominator, vec3<f32>(REFLECTION_MIN_DENOM));
}

// DfgLut::sample lattice and blend, mirroring
// particle/env_brdf_split_sum.rs:274.
fn reflection_bilerp(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    let bottom = v00 + (v10 - v00) * tx;
    let top = v01 + (v11 - v01) * tx;
    return bottom + (top - bottom) * ty;
}

fn reflection_dfg(no_v: f32, perceptual: f32) -> vec2<f32> {
    let dimensions = vec2<i32>(textureDimensions(reflection_dfg_lut, 0));
    let last = max(dimensions - vec2<i32>(1, 1), vec2<i32>(0, 0));
    let span = vec2<f32>(last);
    let query = vec2<f32>(reflection_clamp01(no_v), reflection_clamp01(perceptual)) * span;
    let base = vec2<i32>(floor(query));
    let low = min(base, last);
    let high = min(low + vec2<i32>(1, 1), last);
    let fraction = query - vec2<f32>(low);
    let corner00 = textureLoad(reflection_dfg_lut, low, 0).xy;
    let corner10 = textureLoad(reflection_dfg_lut, vec2<i32>(high.x, low.y), 0).xy;
    let corner01 = textureLoad(reflection_dfg_lut, vec2<i32>(low.x, high.y), 0).xy;
    let corner11 = textureLoad(reflection_dfg_lut, high, 0).xy;
    let scale = reflection_bilerp(corner00.x, corner10.x, corner01.x, corner11.x, fraction.x, fraction.y);
    let bias = reflection_bilerp(corner00.y, corner10.y, corner01.y, corner11.y, fraction.x, fraction.y);
    return vec2<f32>(scale, bias);
}

// The reflection lane of the composite response.
//
// `to_camera` points from the shaded point toward the camera. `f0` is the mixed
// metallic/dielectric reflectance the direct lane already uses. The result is
// added by `composite_response_radiance` exactly once; this function must not be
// scaled by ambient occlusion, the metal diffuse weight, or coverage.
fn composite_environment_reflection(
    normal: vec3<f32>,
    to_camera: vec3<f32>,
    perceptual_roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    if ((reflection_uniforms.flags & REFLECTION_FLAG_ENVIRONMENT) == 0u) {
        return vec3<f32>(0.0);
    }
    let n = normalize(normal);
    let v = normalize(to_camera);
    let no_v = clamp(dot(n, v), 1.0e-4, 1.0);
    var reflected = 2.0 * no_v * n - v;
    if (length(reflected) <= 1.0e-6) {
        reflected = n;
    } else {
        reflected = normalize(reflected);
    }
    let roughness = reflection_clamp01(perceptual_roughness);
    let max_lod = f32(max(reflection_uniforms.mip_count, 1u) - 1u);
    let lod = clamp(reflection_mip_lod(roughness) + reflection_uniforms.lod_bias, 0.0, max_lod);
    let prefiltered = textureSampleLevel(
        reflection_environment_cube,
        reflection_environment_sampler,
        reflected,
        lod,
    ).rgb;
    var terms = vec2<f32>(1.0, 0.0);
    if ((reflection_uniforms.flags & REFLECTION_FLAG_DFG) != 0u) {
        terms = reflection_dfg(no_v, roughness);
    }
    let single = prefiltered * (f0 * terms.x + vec3<f32>(terms.y));
    if ((reflection_uniforms.flags & REFLECTION_FLAG_MULTISCATTER) == 0u) {
        return single;
    }
    let irradiance = textureSampleLevel(
        reflection_irradiance_cube,
        reflection_environment_sampler,
        n,
        0.0,
    ).rgb;
    let e_ss = reflection_single_scatter_albedo(no_v, roughness);
    let e_avg = reflection_average_albedo(roughness);
    let scale = reflection_multiscatter_scale(e_avg, f0);
    return single + irradiance * (scale * (1.0 - e_ss));
}
";

/// `CPU` transcription of the `WGSL` helpers, used to pin the constants.
///
/// Every function here is a line-for-line restatement of a published oracle
/// function in `prism_render_architecture`; the unit test asserts bit equality
/// over a grid, so a typo in either transcription fails without a `GPU`.
#[cfg(test)]
pub(crate) mod mirror {
    /// The single-scattering energy deficit split: head-on loss slope.
    pub const DEFICIT_BASE: f32 = 0.35;
    /// The extra deficit per `(1 - mu)²` at grazing angles.
    pub const DEFICIT_GRAZING: f32 = 0.25;
    /// Floor for the multiple-scattering denominator.
    pub const MIN_DENOM: f32 = 1.0e-6;

    /// Clamps a scalar into `0..=1`.
    #[must_use]
    pub fn clamp01(value: f32) -> f32 {
        value.clamp(0.0, 1.0)
    }

    /// `E_ss(mu, roughness)` — mirror of
    /// `ggx_energy_compensation::single_scatter_directional_albedo` (`:100`).
    #[must_use]
    pub fn single_scatter_albedo(mu: f32, roughness: f32) -> f32 {
        let cos_theta = clamp01(mu);
        let perceptual = clamp01(roughness);
        let alpha = perceptual * perceptual;
        let grazing = 1.0 - cos_theta;
        let grazing_sq = grazing * grazing;
        let deficit = alpha * (DEFICIT_BASE + DEFICIT_GRAZING * grazing_sq);
        1.0 - deficit
    }

    /// `E_avg(roughness)` — mirror of `average_albedo` (`:126`).
    #[must_use]
    pub fn average_albedo(roughness: f32) -> f32 {
        let perceptual = clamp01(roughness);
        let alpha = perceptual * perceptual;
        1.0 - alpha * (DEFICIT_BASE + DEFICIT_GRAZING / 6.0)
    }

    /// `F_avg(F0)` — mirror of `average_fresnel` (`:142`).
    #[must_use]
    pub fn average_fresnel(f0: f32) -> f32 {
        let base = clamp01(f0);
        base + (1.0 - base) / 21.0
    }

    /// `F_ms(E_avg, F_avg)` — mirror of `multiscatter_fresnel_scale` (`:168`).
    #[must_use]
    pub fn fresnel_energy_scale(e_avg: f32, f_avg: f32) -> f32 {
        let energy = clamp01(e_avg);
        let fresnel = clamp01(f_avg);
        let numerator = fresnel * fresnel * energy;
        let denominator = 1.0 - fresnel * (1.0 - energy);
        numerator / denominator.max(MIN_DENOM)
    }

    /// `F_ms·(1 - E_ss)` — mirror of `multiscatter_directional_albedo`.
    #[must_use]
    pub fn multiscatter_albedo(mu: f32, roughness: f32, f0: f32) -> f32 {
        let e_ss = single_scatter_albedo(mu, roughness);
        let e_avg = average_albedo(roughness);
        let f_avg = average_fresnel(f0);
        let scale = fresnel_energy_scale(e_avg, f_avg);
        scale * (1.0 - e_ss)
    }

    /// Roughness-to-`lod` — mirror of `env_brdf_split_sum::prefilter_mip_lod`
    /// (`:348`), including its `<= 1` level early-out.
    #[must_use]
    pub fn mip_lod(roughness: f32, mip_count: u32) -> f32 {
        if mip_count <= 1 {
            return 0.0;
        }
        let max_lod = (mip_count - 1) as f32;
        clamp01(roughness) * max_lod
    }

    /// Separable bilinear blend — mirror of `env_brdf_split_sum::bilerp`.
    #[must_use]
    pub fn bilerp(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
        let bottom = v00 + (v10 - v00) * tx;
        let top = v01 + (v11 - v01) * tx;
        bottom + (top - bottom) * ty
    }

    /// The `DFG` lattice of `DfgLut::sample` (`:274`) as
    /// `(ix0, iy0, ix1, iy1, tx, ty)`.
    ///
    /// Kept as the lattice rather than the interpolated value so a test can check
    /// the index convention — which texel a coordinate selects, and where the
    /// fraction is measured from — independently of [`bilerp`].
    #[must_use]
    pub fn dfg_lattice(
        no_v: f32,
        roughness: f32,
        size: usize,
    ) -> (usize, usize, usize, usize, f32, f32) {
        let last = size - 1;
        let span = last as f32;
        let fx = clamp01(no_v) * span;
        let fy = clamp01(roughness) * span;
        let fx0 = fx.floor();
        let fy0 = fy.floor();
        let tx = fx - fx0;
        let ty = fy - fy0;
        let ix0 = (fx0 as usize).min(last);
        let iy0 = (fy0 as usize).min(last);
        let ix1 = (ix0 + 1).min(last);
        let iy1 = (iy0 + 1).min(last);
        (ix0, iy0, ix1, iy1, tx, ty)
    }
}
