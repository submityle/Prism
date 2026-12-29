//! `CPU`-baked environment lighting for the composite reflection channel.
//!
//! The composite lighting kernel currently evaluates three indirect channels:
//! direct lighting, the GI irradiance reservoir (`gi[]`), and a reflection
//! channel that is still hard-coded to `vec3<f32>(0.0)`. This module starts the
//! reflection provider that fills it, following design §8.2 (a provider must
//! own one estimator, not stack a second copy of the same energy) and §15.1
//! (`D1` is a `CPU` oracle, `D2` is a physical `GPU` readback).
//!
//! The provider is the split sum of `recipe_backend::execute_probe_split_sum`
//! (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:421`):
//!
//! ```text
//! reflection(N, V, roughness, F0)
//!   = prefiltered(R, lod(roughness)) · (F0·scale + bias)      // single scatter
//!   + E(N)/π · F_ms(E_avg, F_avg) · (1 - E_ss(NoV, roughness)) // multiple scatter
//! ```
//!
//! `R = normalize(2·(N·V)·N - V)`, `lod` is
//! `particle::env_brdf_split_sum::prefilter_mip_lod`, and the multi-scatter
//! factors are the analytic, transcendental-free forms in
//! `particle::ggx_energy_compensation` (`:100`, `:126`, `:142`, `:168`).
//!
//! # Why the environment is baked on the `CPU`
//!
//! The `D1` gate compares a `GPU` readback against the oracle for the same
//! prefiltered texels. Baking the prefiltered radiance cube and the irradiance
//! projection on the `CPU`, then uploading them once per environment revision,
//! makes both sides read *the same* texels, so the gate measures the shader
//! rather than a filter-width disagreement. Environments are scene-level, not
//! per-view data, so the cost is a one-time bake outside the frame graph.
//!
//! # Energy exclusivity
//!
//! Three facts keep the reflection term from counting energy twice (design
//! §8.2 — `confidence` cannot prove exclusivity, only a disjoint partition
//! can):
//!
//! 1. The three channels partition the same integral over incoming directions:
//!    light sources (direct), environment along the specular lobe (reflection),
//!    and the non-environment *next-event* diffuse exit (GI). The GI reservoir
//!    must therefore exclude the environment, which the upload-time
//!    `REFLECTION_FLAG_ENVIRONMENT` bit and the GI-side contract enforce.
//! 2. The single-scatter factor already carries `Fresnel` and masking; the
//!    multi-scatter factor only restores the `1 - E_ss` energy the single
//!    scatter dropped, so `E_ss + (1 - E_ss) = 1` on a white furnace.
//! 3. The term is added exactly once, through the response `reflection` lane
//!    (`composite_material.wesl:370`), and is never re-scaled by ambient
//!    occlusion, the diffuse metal weight, or coverage — those only touch the
//!    diffuse lanes.

/// CPU bake of the prefiltered radiance chain, irradiance cube and `DFG` table.
pub mod bake;
/// WGSL provider and its CPU mirror, including the uniform record.
pub mod composite;
/// Cube parameterisation, sampling and irradiance projection.
pub mod env;
/// GPU textures, sampler, uniform upload and the degradation diagnostics.
pub mod resources;

/// Face edge of the uploaded prefiltered radiance cube.
///
/// `128` keeps the roughness ladder sharp enough for the `D1` roughness sweep
/// while staying inside a single `Rgba16Float` allocation: `6 · (128² + 64² +
/// … + 1²)` texels ≈ 33 KiB.
pub const REFLECTION_ENV_CUBE_EDGE: u32 = 128;

/// Mip count of the prefiltered radiance cube (`128 → 1`, one mip per halving).
///
/// This is the denominator of the roughness-to-`lod` rule
/// (`prefilter_mip_lod`), so it must match the uploaded chain exactly.
pub const REFLECTION_ENV_MIP_COUNT: u32 = 8;

/// Face edge of the uploaded irradiance cube.
///
/// The cosine lobe is smooth, so a small cube reconstructs it well; `16²` keeps
/// the one-time `CPU` projection affordable while leaving the sampling error far
/// below the `D1` tolerance.
pub const REFLECTION_IRRADIANCE_EDGE: u32 = 16;

/// Edge of the uploaded `DFG` lookup table (`(scale, bias)` per texel).
///
/// The table is built on the `CPU` from the same inclusive-lattice convention as
/// `particle::env_brdf_split_sum::DfgLut`, so `32` is both a faithful bake and a
/// cheap upload.
pub const REFLECTION_DFG_SIZE: u32 = 32;

/// Composite group-0 binding of the prefiltered radiance cube.
///
/// Group 0 already declares `0` (params), `1` (light tables), `4` (`gi[]`), `5`
/// (camera view) and `6` (lobe budget); `2`, `3`, `7`, `8`, `9` are the free
/// slots, and a new *group* is not an option because the driver baseline allows
/// only four bind groups and the composite pass already uses all four.
pub const ENV_CUBE_BINDING: u32 = 2;

/// Composite group-0 binding of the irradiance cube.
pub const IRRADIANCE_CUBE_BINDING: u32 = 3;

/// Composite group-0 binding of the environment sampler.
pub const ENV_SAMPLER_BINDING: u32 = 7;

/// Composite group-0 binding of the `DFG` lookup table.
pub const DFG_LUT_BINDING: u32 = 8;

/// Composite group-0 binding of the reflection uniforms.
pub const REFLECTION_UNIFORM_BINDING: u32 = 9;

/// Byte size of [`composite::ReflectionUniforms`]: three `u32` and one `f32`.
pub const REFLECTION_UNIFORM_BYTES: u64 = 16;

#[cfg(test)]
mod tests {
    include!("../../text/unit/lighting_reflection_split_sum.rs");
}

#[cfg(test)]
mod bake_tests {
    include!("../../text/unit/lighting_reflection_bake.rs");
}
