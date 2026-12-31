//! Directional evaluation of the admitted optical DAG.
//!
//! Terminals keep independent OpenPBR samples and frames. Composition happens
//! per incident direction, before integration over lights. The layer
//! approximation maps both directions through the interface microfacet
//! branches (one lobe for smooth boundaries, a fixed GGX NDF quadrature for
//! rough boundaries), accounts for projected measure/radiance conversion and
//! refracted absorption path lengths.
//!
//! Every rough branch is weighted by a physical single-scatter NDF-quadrature
//! weight: the sampled half vector `h` (an NDF quantile) gives the refracted
//! direction `t`, and each side contributes
//! `(1 - F(x·h)) * G2(cos_x, cos_t) * (x·h) / (cos_x * (n·h)) * attenuation`
//! where `x` is the incident direction, `n` the macro normal, `F` the
//! two-polarization dielectric Fresnel term and `G2` the height-correlated
//! Smith masking function. The view factor carries `1/eta^2`; the light factor
//! carries `cos_light / cos_t`. The product is symmetric in (view, light), the
//! branch weight (`1 / branch_count`) is applied once, and the `G1` factor
//! cancels between NDF quadrature and the VNDF sampling weight. Smooth
//! interfaces (`roughness <= 0`) reproduce the analytic Fresnel/absorption
//! beam exactly. An index-matched interface (`eta = 1`) is a lossless
//! refraction identity (only absorption along the path).
//!
//! Interface reflection is a continuous GGX/Fresnel lobe on the macro normal
//! (smooth interfaces keep their delta semantics and evaluate transmission
//! only). Interlayer multiple scattering is bounded by a one-term analytic
//! internal-return series per layer. Rough interfaces use the rough internal
//! return factor `E_rough = 2 * integral R_internal_rough(c) * exp(-2 sigma d /
//! c) * c dc`, evaluated with the same 16 cosine samples as the smooth
//! scheme and an 8-point NDF quadrature for the rough internal reflectance; no
//! path tracer or unbounded loop is involved.
//!
//! An interface may carry a lossless thin film on its incident (`eta_a`) side.
//! The film does not bend rays, so every direction and the solid-angle
//! Jacobian stay interface-only; it replaces the single-interface Fresnel
//! terms by the coherent Airy response evaluated at three representative
//! wavelengths (`prism_render_material::thin_film`). Consequently the one-way
//! transmitted power, the branch weights of both directions and the continuous
//! rough reflection lobe become per channel, while every film-free interface
//! keeps the exact scalar arithmetic it had. The internal return factor and the
//! hemisphere flux balance are evaluated on the substrate side and use the bare
//! Fresnel reflectance of the inner surface: they ignore the film, which
//! reshapes only the exterior transport and, being lossless, keeps every
//! channel bounded.
//!
//! A rough interface may additionally carry a compile-time GGX anisotropy
//! (`InterfaceAnisotropy`) that elongates the sampled interface normals and the
//! continuous reflection lobe along a rotated tangent axis. **Deliberate
//! approximation:** only those two terms are anisotropic. The per-branch energy
//! split (`interface_branch_weight`), the lobe table, the internal return factor
//! and the multiple-scattering gain stay isotropic and are evaluated with the
//! equivalent isotropic roughness `(alpha_t * alpha_b)^(1/4)`, so anisotropy
//! redistributes the highlight shape without changing the per-branch energy
//! split. Making those integrals anisotropic would need new shader primitives
//! and would exceed the 64 KiB generated-source budget.
//!
//! A rough interface may also carry a compile-time two-scale *glint* mixture
//! (`InterfaceGlint`): a fraction `density` of the micro-surface reflects
//! through facets whose alpha is narrowed to `alpha * scale`, the rest keeps
//! the authored lobe. The sampled interface normals alternate between the two
//! sub-lobes by a deterministic function of the lobe index (no RNG), and the
//! continuous reflection lobe evaluates the mixture *at the sampled half
//! vector* as `(1 - d) * D_b * G_b + d * D_g * G_g`, which is a convex
//! combination of two unit-normalised lobes and therefore cannot add energy.
//! The per-branch energy split stays isotropic for the same budget reason as
//! anisotropy: it is evaluated with the mixture's equivalent isotropic
//! roughness.

use alloc::{collections::BTreeMap, sync::Arc, vec, vec::Vec};
use core::cell::RefCell;
use prism_render_material::{
    directional_parameters::{DirectionalInputValue, DirectionalParameterBlock},
    directional_transport::{DirectionalTransportPlan, TransportOp},
    rough_transport::{
        fresnel_dielectric, ggx_lobe_normal, ggx_ndf, perturb_normal as perturb_interface_normal,
        smith_g2, tangent_frame, InterfaceAnisotropyGgx,
    },
    exterior_facing_interfaces, ClosureSchemaId, FilmSpectrum, InterfaceAnisotropy, OpticalNodeId,
    InterfaceGlint, OpticalOp, OpticalProgram, ThinFilm, EXTERIOR_IOR_TOLERANCE,
};
// `InterfaceSheen` is newer than the crate-root re-export list, which this
// change does not own; the module path keeps the dependency explicit.
use prism_render_material::optical::InterfaceSheen;

use crate::{
    gi::env_brdf::sheen_clearcoat::{charlie_ndf, charlie_visibility},
    lighting::evaluate_principled_direct_channels_with_budget,
    principled_pre,
    response_output::ResponseOutput,
    vecmath::{add, cross, dot, mix3, mul, mul_scalar, normalize_or, sub},
    DirectLightSample, LobeSampleBudget, PrincipledPre, ShadingFrame, SurfaceSample,
};

use crate::gi::specular_aa::normal_variance::{
    filter_alpha_sq, DEFAULT_KAPPA_MAX as SPECULAR_AA_KAPPA_MAX,
};

#[cfg(test)]
#[path = "../text/unit/layered_interface.rs"]
mod interface_tests;

#[cfg(test)]
#[path = "../text/unit/layered_parameter_blend.rs"]
mod parameter_blend_tests;

#[cfg(test)]
#[path = "../text/unit/layered_coverage.rs"]
mod coverage_tests;

#[cfg(test)]
#[path = "../text/unit/thin_film.rs"]
mod thin_film_tests;

/// A resolved terminal, after its own texture and normal-map sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredTerminal {
    pub surface: SurfaceSample,
    /// World-space shading normal of this terminal, independent of other layers.
    pub normal: [f32; 3],
    /// World-space tangent; orthogonalized during preparation.
    pub tangent: [f32; 3],
    /// Remaining one-way beam transport through this terminal, excluding the
    /// explicit Layer interface and medium. This is not a BRDF or coverage.
    pub beam_transmittance: [f32; 3],
}

impl LayeredTerminal {
    /// Convert already-sampled parameters and a world-space terminal frame.
    /// Optical coverage is folded once, after parameter blending; radiance and
    /// beam transport stay unweighted. Full BSDF/frame validation occurs in
    /// `CompiledLayeredResponse::prepare` as for other providers.
    pub fn from_sampled_parameters(
        parameters: &prism_render_material::GpuSurfaceParameters,
        normal: [f32; 3],
        tangent: [f32; 3],
        beam_transmittance: [f32; 3],
    ) -> Result<Self, prism_render_material::OpticalCodegenError> {
        let coverage = prism_render_material::directional_codegen::terminal_geometry_coverage(
            parameters.geometry_opacity,
            parameters.base_color[3],
        )?;
        let mut surface = crate::surface_sample_from_parameters(parameters);
        surface.geometry_opacity = coverage;
        Ok(Self {
            surface,
            normal,
            tangent,
            beam_transmittance,
        })
    }
}

/// One common geometry context; providers resolve each layer's own resources.
#[derive(Clone, Copy, Debug)]
pub struct LayeredShadingContext {
    pub frame: ShadingFrame,
    pub geometry_normal: [f32; 3],
    pub position: [f32; 3],
    pub uv: [f32; 2],
    /// UV derivatives (raster) or explicitly reconstructed ray footprint.
    pub uv_footprint: Option<[[f32; 2]; 2]>,
    /// Area may be supplied independently when directional derivatives are
    /// unavailable. `None` is unknown, never a manufactured zero footprint.
    pub uv_footprint_area: Option<f32>,
}

/// Snapshot-owned terminal sampling. A parameter blend must resolve authored
/// fields first, never interpolate two evaluated lighting responses.
pub trait LayeredSurfaceProvider {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal>;

    /// `inputs` is the current runtime source/leaf snapshot for a bound
    /// preparation. Resolve its fields before lighting, including nested blends.
    fn parameter_blend(
        &self,
        program: &OpticalProgram,
        node: OpticalNodeId,
        inputs: Option<&DirectionalParameterBlock>,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayeredEvaluationError {
    MissingDependency(OpticalNodeId),
    MissingTerminal(OpticalNodeId),
    InvalidTerminal(OpticalNodeId),
    InvalidContext,
    InvalidLight,
    InvalidResult,
    SampleBudgetExceeded,
    TransportBudgetExceeded,
    WorkspaceMismatch,
    InputLayoutMismatch,
    NotPrepared,
    /// The authored `eta_a` of an exterior-facing interface disagrees with the
    /// declared exterior medium. The real-time ratio is derived from the
    /// exterior IOR, so this is a hard error rather than a silent substitute.
    ExteriorMediumMismatch {
        /// Interface node whose outside medium disagrees with the exterior.
        interface: OpticalNodeId,
        /// Authored index of refraction outside the interface.
        eta_a: f32,
        /// Declared exterior medium index of refraction.
        exterior_ior: f32,
    },
}

// The mismatch payloads are validated finite positive floats (`OpticalProgram`
// admits only positive interface IORs and `ExteriorMedium::validate` rejects
// NaN and infinity), so float equality is a genuine equivalence relation on the
// reachable subset and `Eq` is sound.
impl Eq for LayeredEvaluationError {}

impl core::fmt::Display for LayeredEvaluationError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(out, "layered response evaluation failed: {self:?}")
    }
}
impl core::error::Error for LayeredEvaluationError {}

#[derive(Clone, Copy, Debug)]
enum Op {
    Terminal {
        node: OpticalNodeId,
        schema: ClosureSchemaId,
        hash: u64,
    },
    Parameters(OpticalNodeId),
    Mix {
        a: usize,
        b: usize,
        weight: f32,
        weight_slot: usize,
    },
    Coverage {
        input: usize,
        mask: f32,
        mask_slot: usize,
    },
    Layer {
        top: usize,
        eta: f32,
        roughness: f32,
        /// Authored geometric normal variance in `[0, 1]`; widens the GGX
        /// width of this interface exactly like specular anti-aliasing.
        normal_variance: f32,
        /// Compile-time GGX anisotropy of this interface. The isotropic
        /// default leaves every lobe bit-identical to the pre-anisotropy
        /// evaluator; a non-zero anisotropy elongates the sampled interface
        /// normals and the continuous reflection lobe along the rotated
        /// tangent axis.
        anisotropy: InterfaceAnisotropy,
        /// Compile-time two-scale glint mixture of this interface, if any.
        /// `None` is the glint-free single lobe and keeps every lobe
        /// bit-identical to the pre-glint evaluator; otherwise a fraction
        /// `density` of the sampled interfaces uses the alpha narrowed by
        /// `scale` and the continuous reflection lobe evaluates the mixture at
        /// the sampled half vector.
        glint: Option<InterfaceGlint>,
        /// Compile-time fibre ("cloth sheen") lobe of this interface, if any.
        /// `None` is the sheen-free interface and keeps every response
        /// bit-identical to the pre-sheen evaluator; otherwise the interface
        /// adds `weight` times the Charlie fibre lobe on top of its GGX lobe,
        /// which is what makes velvet/suede/felt read as cloth instead of as a
        /// rough dielectric mirror.
        sheen: Option<InterfaceSheen>,
        absorption: [f32; 3],
        thickness: f32,
        /// Scalar single-scattering coefficient of this layer's medium. Zero is
        /// the historic purely absorbing medium and keeps every response
        /// bit-identical; a positive value switches the medium terms to the
        /// collapsed single-scatter approximation (see [`medium_collapse`]).
        scattering: f32,
        interface_slot: usize,
        medium_slot: usize,
        /// Exterior IOR when this interface is the outermost one and the
        /// program declares an exterior medium. In that case `eta` is
        /// `eta_b / exterior_ior` and a runtime `eta_a` must agree with it.
        exterior_ior: Option<f32>,
        /// Lossless dielectric film on the incident (`eta_a`) side of this
        /// interface, copied from the admitted graph. It never changes a
        /// direction, only the interface power terms.
        film: Option<ThinFilm>,
        /// Absolute refractive index of the incident medium, refreshed from
        /// the runtime interface input. The film response depends on both
        /// absolute indices, so `eta` alone is not enough.
        incident_ior: f32,
    },
}

/// Deterministic structural cost of one compiled layered response.
///
/// Counts are derived from the finite lowering work, never from a clock, so
/// they can gate offline complexity and budget regressions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayeredTransportCost {
    /// Active evaluation operations (terminals, blends, mixes, coverages and layers).
    pub operations: usize,
    /// Expanded transport nodes including every rough lobe branch.
    pub transport_nodes: usize,
    /// Expanded transport scopes, including one scope per rough branch.
    pub transport_scopes: usize,
    /// Terminal evaluations across all expanded transport nodes.
    pub terminal_evaluations: usize,
    /// Maximum product of rough branch counts along one optical path.
    pub leaf_branches: u64,
}

/// Dense, dependency-first work compiled once per admitted topology. Node ids
/// are resolved here and do not incur maps, searches or recursion per light.
#[derive(Clone, Debug)]
pub struct CompiledLayeredResponse {
    program: OpticalProgram,
    ops: Arc<[Op]>,
    input_nodes: Arc<[OpticalNodeId]>,
    root: usize,
    transport: Arc<DirectionalTransportPlan>,
    transport_ops: Arc<[usize]>,
    scope_ops: Arc<[Option<usize>]>,
    /// Outgoing Beer transmittance of the declared exterior medium. Exactly
    /// `[1.0; 3]` when the program declares no exterior medium or no
    /// absorption, which keeps every legacy response bit-identical.
    exterior_beam: [f32; 3],
    /// How filmed interfaces evaluate their Airy response. The default
    /// ([`FilmSpectrum::ThreeChannel`]) is the historic path; the spectral
    /// opt-in is set by [`Self::with_film_spectrum`].
    spectrum: FilmSpectrum,
}

#[derive(Clone, Copy, Debug)]
struct SampledTerminal {
    terminal: LayeredTerminal,
    frame: ShadingFrame,
}

#[derive(Clone, Copy, Debug)]
struct PreparedTerminal {
    terminal: LayeredTerminal,
    frame: ShadingFrame,
    pre: PrincipledPre,
}

#[derive(Clone, Copy, Debug, Default)]
struct Value {
    direct: [f32; 3],
    transmission: [f32; 3],
    emission: [f32; 3],
    beam_in: [f32; 3],
    beam_out: [f32; 3],
    /// Effective diffuse-ish albedo of the subtree, used only to bound the
    /// interlayer internal-return series.
    albedo: [f32; 3],
    coverage: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScopeState {
    view: [f32; 3],
    light: [f32; 3],
    exit: [f32; 3],
    entry: [f32; 3],
    lobe_weight: f32,
    view_open: bool,
    light_open: bool,
}

/// Number of cell-centered internal-cosine nodes of the layer return profile.
const PROFILE_NODES: usize = 16;
/// Deterministic bottom-lobe quadrature: 8 GGX NDF quantiles times 8 azimuth
/// cells. The same cells are used by the CPU and the emitted WGSL so both
/// sides sum identical weights.
const LOBE_QUANTILES: usize = 8;
const LOBE_AZIMUTHS: usize = 8;
const LOBE_SAMPLES: usize = LOBE_QUANTILES * LOBE_AZIMUTHS;

/// Angular distribution descriptor of the subtree below a layer: how specular
/// its reflection is and how wide the returning lobe is. It lets the
/// interlayer multiple-scattering series use a return factor that matches the
/// actual returning light distribution instead of a hemispherical average.
#[derive(Clone, Copy, Debug, Default)]
struct LobeDescriptor {
    specular: f32,
    roughness: f32,
}

/// Per-layer internal optics, computed once during preparation.
///
/// * `return_factor` — hemispherical mean internal reflectance with the
///   two-way medium attenuation (`E`).
/// * `escape` — internal hemisphere flux that transmits out of the layer
///   (`2 * integral T(c) exp(-depth / c) c dc`, the one-way attenuation).
/// * `diffuse_reflectance` — lossless exterior hemisphere reflectance
///   `R_hem = 1 - eta^2 * (1 - E0)`.
/// * `profile` — cell-centered `R(c) * exp(-2 depth / c)` used to average the
///   internal return over an angular lobe.
/// * `lobe_return` — cell-centered average of `profile` over an isotropic GGX
///   lobe of the roughness passed at lookup time (the bottom's roughness).
#[derive(Clone, Copy, Debug)]
struct LayerOptics {
    return_factor: [f32; 3],
    escape: [f32; 3],
    /// Exterior hemisphere reflectance of one layer, per channel. A smooth
    /// dielectric film makes this chromatic (its reflectance is the Airy
    /// response), which is what tints the multiple-scattering gain below it;
    /// without a film all three channels carry the same scalar.
    diffuse_reflectance: [f32; 3],
    profile: [[f32; 3]; PROFILE_NODES],
    lobe_return: [[f32; 3]; PROFILE_NODES],
}

impl Default for LayerOptics {
    fn default() -> Self {
        Self {
            return_factor: [0.0; 3],
            escape: [0.0; 3],
            diffuse_reflectance: [0.0; 3],
            profile: [[0.0; 3]; PROFILE_NODES],
            lobe_return: [[0.0; 3]; PROFILE_NODES],
        }
    }
}

/// Per-scope view-side lobe data: the description of the subtree below the
/// crossed layer and the view-side lobe-averaged internal return.
#[derive(Clone, Copy, Debug, Default)]
struct ScopeLobe {
    bottom: LobeDescriptor,
    view_lobe: [f32; 3],
}

/// Reusable per-worker storage. Preparing a different shading point updates
/// values in place. Neither preparation nor direct evaluation allocates after
/// construction. Workers own distinct workspaces; there is no shared mutex.
pub struct LayeredWorkspace {
    layout: Arc<[Op]>,
    // Per-point coefficients, resolved once during prepare rather than per light.
    ops: Vec<Op>,
    terminals: Vec<Option<SampledTerminal>>,
    values: Vec<Value>,
    normals: Vec<[f32; 3]>,
    contexts: Vec<Option<PreparedTerminal>>,
    scopes: Vec<ScopeState>,
    /// Per-layer ordered internal optics (ops-indexed). Computed once during
    /// preparation because it depends only on layer parameters, the macro
    /// normal and the bottom's angular descriptor.
    layer_optics: Vec<LayerOptics>,
    /// Angular descriptor of each transport node's subtree.
    descriptors: Vec<LobeDescriptor>,
    /// Angular descriptor of each layer op's bottom subtree (ops-indexed).
    layer_descriptors: Vec<LobeDescriptor>,
    /// Per-scope bottom descriptor and view-side lobe average.
    scope_lobes: Vec<ScopeLobe>,
    view: [f32; 3],
    geometry_normal: [f32; 3],
    prepared: bool,
}

impl CompiledLayeredResponse {
    pub fn compile(program: OpticalProgram) -> Result<Self, LayeredEvaluationError> {
        Self::compile_with_transport_budget(program, 64 * 1024)
    }

    /// Finite context-expansion budget. Shared nodes in different optical paths
    /// require distinct evaluations; offline callers may select a larger budget.
    pub fn compile_with_transport_budget(
        program: OpticalProgram,
        max_evaluations: usize,
    ) -> Result<Self, LayeredEvaluationError> {
        let mut indices = BTreeMap::new();
        let mut ops = Vec::new();
        let nodes: BTreeMap<_, _> = program.nodes().iter().map(|n| (n.id, &n.op)).collect();
        // The exterior medium is program metadata: it never occupies an input
        // slot, and only the outermost interfaces refract out of it.
        let exterior = program.exterior_medium();
        let exterior_facing = exterior.map(|_| exterior_facing_interfaces(&program));
        let exterior_ior = |interface: OpticalNodeId| match (exterior, exterior_facing.as_ref()) {
            (Some(exterior), Some(facing)) if facing.contains(&interface) => Some(exterior.ior()),
            _ => None,
        };
        // A parameter blend resolves its own authored payload. Its source
        // leaves are not separate BSDFs unless another response edge uses them.
        let mut active = alloc::collections::BTreeSet::new();
        let mut pending = vec![program.root()];
        while let Some(id) = pending.pop() {
            if !active.insert(id) {
                continue;
            }
            match nodes.get(&id).copied() {
                Some(OpticalOp::Mix { a, b, .. }) => pending.extend([*a, *b]),
                Some(OpticalOp::Layer { top, bottom, .. }) => pending.extend([*top, *bottom]),
                Some(OpticalOp::Coverage { surface, .. }) => pending.push(*surface),
                _ => {}
            }
        }
        // Match the parameter layout's source order, including shared sources.
        // Only compilation resolves node ids; preparation uses these dense slots.
        let mut input_nodes = Vec::new();
        let mut input_indices = BTreeMap::new();
        for node in program.nodes() {
            if matches!(
                node.op,
                OpticalOp::ScalarConstant { .. }
                    | OpticalOp::CoverageConstant { .. }
                    | OpticalOp::Interface { .. }
                    | OpticalOp::Medium { .. }
            ) {
                input_indices.insert(node.id, input_nodes.len());
                input_nodes.push(node.id);
            }
        }
        let input_slot = |id| {
            input_indices
                .get(&id)
                .copied()
                .ok_or(LayeredEvaluationError::MissingDependency(id))
        };
        for node in program.nodes() {
            let index = |id| {
                indices
                    .get(&id)
                    .copied()
                    .ok_or(LayeredEvaluationError::MissingDependency(id))
            };
            if !active.contains(&node.id) {
                continue;
            }
            let scalar = |id| match nodes.get(&id).copied() {
                Some(
                    OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value },
                ) => Ok(*value),
                _ => Err(LayeredEvaluationError::MissingDependency(id)),
            };
            let op = match node.op {
                OpticalOp::SurfaceClosure {
                    schema,
                    content_hash,
                } => Op::Terminal {
                    node: node.id,
                    schema,
                    hash: content_hash,
                },
                OpticalOp::ParameterBlend { .. } => Op::Parameters(node.id),
                OpticalOp::Mix { a, b, weight } => Op::Mix {
                    a: index(a)?,
                    b: index(b)?,
                    weight: scalar(weight)?,
                    weight_slot: input_slot(weight)?,
                },
                OpticalOp::Coverage { surface, mask } => Op::Coverage {
                    input: index(surface)?,
                    mask: scalar(mask)?,
                    mask_slot: input_slot(mask)?,
                },
                OpticalOp::Layer {
                    top,
                    bottom,
                    interface,
                    medium,
                } => {
                    let Some(OpticalOp::Interface { eta_a, eta_b }) =
                        nodes.get(&interface).copied()
                    else {
                        return Err(LayeredEvaluationError::MissingDependency(interface));
                    };
                    let Some(OpticalOp::Medium {
                        absorption,
                        thickness,
                    }) = nodes.get(&medium).copied()
                    else {
                        return Err(LayeredEvaluationError::MissingDependency(medium));
                    };
                    let interface_exterior = exterior_ior(interface);
                    let eta = match interface_exterior {
                        Some(exterior_ior) => {
                            if (*eta_a - exterior_ior).abs()
                                > EXTERIOR_IOR_TOLERANCE * exterior_ior.abs().max(1.0e-6)
                            {
                                return Err(LayeredEvaluationError::ExteriorMediumMismatch {
                                    interface,
                                    eta_a: *eta_a,
                                    exterior_ior,
                                });
                            }
                            *eta_b / exterior_ior
                        }
                        None => eta_b / eta_a,
                    };
                    if !eta.is_finite() || eta <= 0.0 {
                        return Err(LayeredEvaluationError::InvalidContext);
                    }
                    let _ = index(bottom)?;
                    Op::Layer {
                        top: index(top)?,
                        eta,
                        roughness: program.interface_roughness(interface),
                        normal_variance: program.interface_normal_variance(interface),
                        anisotropy: program.interface_anisotropy_or_isotropic(interface),
                        glint: program.interface_glint(interface),
                        sheen: program.interface_sheen(interface),
                        absorption: *absorption,
                        thickness: *thickness,
                        // Forward delta scaling, mirroring the generated
                        // `layer_sct` register: only the share of the
                        // collisions that redirects the flux behaves like the
                        // diffusion a two-flux model describes.
                        scattering: program
                            .medium_scattering(medium)
                            .map_or(0.0, |scattering| scattering.forward_scattering()),
                        interface_slot: input_slot(interface)?,
                        medium_slot: input_slot(medium)?,
                        exterior_ior: interface_exterior,
                        film: program.interface_film(interface),
                        incident_ior: *eta_a,
                    }
                }
                _ => continue,
            };
            indices.insert(node.id, ops.len());
            ops.push(op);
        }
        let transport =
            DirectionalTransportPlan::compile(&program, max_evaluations).map_err(|error| {
                match error {
                    prism_render_material::OpticalCodegenError::SourceTooLarge => {
                        LayeredEvaluationError::TransportBudgetExceeded
                    }
                    _ => LayeredEvaluationError::InvalidContext,
                }
            })?;
        let transport_ops = transport
            .nodes
            .iter()
            .map(|n| indices[&program.nodes()[n.source].id])
            .collect::<Vec<_>>();
        let scope_ops = transport
            .scopes
            .iter()
            .map(|scope| {
                scope
                    .layer
                    .map(|source| indices[&program.nodes()[source].id])
            })
            .collect::<Vec<_>>();
        let root = transport.root;
        Ok(Self {
            program,
            ops: ops.into(),
            input_nodes: input_nodes.into(),
            root,
            transport: Arc::new(transport),
            transport_ops: transport_ops.into(),
            scope_ops: scope_ops.into(),
            exterior_beam: exterior
                .filter(|exterior| exterior.has_absorption())
                .map_or([1.0; 3], |exterior| exterior.beer_transmittance()),
            spectrum: FilmSpectrum::ThreeChannel,
        })
    }

    pub fn program(&self) -> &OpticalProgram {
        &self.program
    }

    /// Film evaluation mode of every filmed interface in this response.
    pub fn film_spectrum(&self) -> FilmSpectrum {
        self.spectrum
    }

    /// Opts this response into spectral film evaluation.
    ///
    /// The mode is not part of the optical program or of the transport plan, so
    /// switching it only changes how a filmed interface evaluates its Airy
    /// response — every other coefficient, and the whole non-filmed path, stays
    /// bit-identical. [`FilmSpectrum::ThreeChannel`] restores the default.
    ///
    /// A response must be prepared after switching modes for the view-side
    /// scopes to be re-evaluated; `prepare` is idempotent per shading point and
    /// is what recomputes them.
    pub fn with_film_spectrum(mut self, spectrum: FilmSpectrum) -> Self {
        self.spectrum = spectrum;
        self
    }

    /// Structural work counts for this compiled response.
    pub fn transport_cost(&self) -> LayeredTransportCost {
        let terminal_evaluations = self
            .transport
            .nodes
            .iter()
            .filter(|node| matches!(node.op, TransportOp::Terminal))
            .count();
        let mut path_branches = Vec::with_capacity(self.transport.scopes.len());
        for (index, scope) in self.transport.scopes.iter().enumerate() {
            let branches = if index == 0 {
                1
            } else {
                path_branches[scope.parent] * scope.branch_count as u64
            };
            path_branches.push(branches);
        }
        LayeredTransportCost {
            operations: self.ops.len(),
            transport_nodes: self.transport.nodes.len(),
            transport_scopes: self.transport.scopes.len(),
            terminal_evaluations,
            leaf_branches: path_branches.iter().copied().max().unwrap_or(1),
        }
    }

    pub fn workspace(&self) -> LayeredWorkspace {
        LayeredWorkspace {
            layout: self.ops.clone(),
            ops: self.ops.to_vec(),
            terminals: vec![None; self.ops.len()],
            values: vec![Value::default(); self.transport.nodes.len()],
            normals: vec![[0.0; 3]; self.ops.len()],
            contexts: vec![None; self.transport.nodes.len()],
            scopes: vec![ScopeState::default(); self.transport.scopes.len()],
            layer_optics: vec![LayerOptics::default(); self.ops.len()],
            descriptors: vec![LobeDescriptor::default(); self.transport.nodes.len()],
            layer_descriptors: vec![LobeDescriptor::default(); self.ops.len()],
            scope_lobes: vec![ScopeLobe::default(); self.transport.scopes.len()],
            view: [0.0; 3],
            geometry_normal: [0.0; 3],
            prepared: false,
        }
    }

    /// All sampling must succeed before the workspace becomes executable.
    /// A failed update invalidates the previous point rather than reusing it.
    /// This static path restores authored optical defaults after runtime use.
    pub fn prepare<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
    ) -> Result<(), LayeredEvaluationError> {
        self.prepare_inner(workspace, provider, context, None)
    }

    /// Snapshot runtime scalar, coverage, interface and medium inputs into an
    /// existing workspace. Terminals still come from the sampling provider.
    /// The block must belong to this exact authored program, even if another
    /// program has the same executable layout hash. Failure clears preparation.
    /// No block is retained: edits take effect on the next preparation only.
    pub fn prepare_with_inputs<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
        inputs: &DirectionalParameterBlock,
    ) -> Result<(), LayeredEvaluationError> {
        self.prepare_inner(workspace, provider, context, Some(inputs))
    }

    fn prepare_inner<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
        inputs: Option<&DirectionalParameterBlock>,
    ) -> Result<(), LayeredEvaluationError> {
        workspace.prepared = false;
        if !Arc::ptr_eq(&workspace.layout, &self.ops) {
            return Err(LayeredEvaluationError::WorkspaceMismatch);
        }
        if let Some(inputs) = inputs {
            if !inputs.layout().matches(&self.program)
                || inputs.inputs().len() != self.input_nodes.len()
                || inputs.layout().inputs().len() != self.input_nodes.len()
                || inputs
                    .layout()
                    .inputs()
                    .iter()
                    .zip(self.input_nodes.iter())
                    .any(|(slot, node)| slot.node != *node)
            {
                return Err(LayeredEvaluationError::InputLayoutMismatch);
            }
        }
        if !finite3(context.position)
            || !finite3(context.frame.view)
            || !finite3(context.geometry_normal)
            || dot(context.geometry_normal, context.geometry_normal) < 1.0e-12
            || dot(context.frame.view, context.frame.view) < 1.0e-12
            || !context.uv.iter().all(|v| v.is_finite())
            || context
                .uv_footprint
                .is_some_and(|d| !d.iter().flatten().all(|v| v.is_finite()))
            || context
                .uv_footprint_area
                .is_some_and(|a| !a.is_finite() || a < 0.0)
        {
            return Err(LayeredEvaluationError::InvalidContext);
        }
        workspace.ops.copy_from_slice(&self.ops);
        if let Some(inputs) = inputs {
            // The block's setters already admit the physical ranges. Check the
            // expected source types here before making the workspace executable.
            let inputs = inputs.inputs();
            for op in &mut workspace.ops {
                match op {
                    Op::Mix {
                        weight,
                        weight_slot,
                        ..
                    } => {
                        let DirectionalInputValue::Scalar(value) = inputs[*weight_slot] else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *weight = value;
                    }
                    Op::Coverage {
                        mask, mask_slot, ..
                    } => {
                        let DirectionalInputValue::Coverage(value) = inputs[*mask_slot] else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *mask = value;
                    }
                    Op::Layer {
                        eta,
                        roughness,
                        normal_variance,
                        absorption,
                        thickness,
                        interface_slot,
                        medium_slot,
                        exterior_ior,
                        incident_ior,
                        ..
                    } => {
                        let DirectionalInputValue::Interface {
                            eta_a,
                            eta_b,
                            roughness: roughness_value,
                            normal_variance: variance_value,
                        } = inputs[*interface_slot]
                        else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        let DirectionalInputValue::Medium {
                            absorption: value,
                            thickness: depth,
                        } = inputs[*medium_slot]
                        else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *eta = match *exterior_ior {
                            Some(exterior_ior) => {
                                if (eta_a - exterior_ior).abs()
                                    > EXTERIOR_IOR_TOLERANCE * exterior_ior.abs().max(1.0e-6)
                                {
                                    return Err(
                                        LayeredEvaluationError::ExteriorMediumMismatch {
                                            interface: self.input_nodes[*interface_slot],
                                            eta_a,
                                            exterior_ior,
                                        },
                                    );
                                }
                                eta_b / exterior_ior
                            }
                            None => eta_b / eta_a,
                        };
                        // The film makes the interface power depend on the
                        // absolute indices, so the incident one has to follow
                        // the live interface value as well.
                        *incident_ior = eta_a;
                        *roughness = roughness_value;
                        *normal_variance = variance_value;
                        *absorption = value;
                        *thickness = depth;
                    }
                    _ => {}
                }
            }
        }
        // Geometric specular anti-aliasing: the authored (and possibly
        // overridden) normal variance widens the GGX width of its interface.
        // Filtering here, once, means every consumer below — lobe normals,
        // branch weights, internal return factors, the albedo chain and the
        // continuous interface lobe — sees the same filtered width. A zero
        // variance is the exact identity.
        for op in &mut workspace.ops {
            if let Op::Layer {
                roughness,
                normal_variance,
                ..
            } = op
            {
                *roughness = filtered_layer_roughness(*roughness, *normal_variance);
            }
        }
        workspace.view = normalize_or(context.frame.view, [0.0; 3]);
        workspace.geometry_normal = normalize_or(context.geometry_normal, [0.0; 3]);
        for (index, op) in self.ops.iter().enumerate() {
            let resolved = match op {
                Op::Terminal { node, schema, hash } => {
                    Some((*node, provider.terminal(*schema, *hash, context)))
                }
                Op::Parameters(node) => Some((
                    *node,
                    provider.parameter_blend(&self.program, *node, inputs, context),
                )),
                _ => None,
            };
            if let Some((node, terminal)) = resolved {
                let terminal = terminal.ok_or(LayeredEvaluationError::MissingTerminal(node))?;
                validate_terminal(terminal)
                    .map_err(|()| LayeredEvaluationError::InvalidTerminal(node))?;
                let n = normalize_or(terminal.normal, [0.0; 3]);
                let t = normalize_or(
                    sub(terminal.tangent, mul_scalar(n, dot(terminal.tangent, n))),
                    [0.0; 3],
                );
                if dot(t, t) < 0.5 {
                    return Err(LayeredEvaluationError::InvalidTerminal(node));
                }
                let frame = ShadingFrame {
                    normal: n,
                    view: workspace.view,
                    tangent: t,
                    bitangent: cross(n, t),
                };
                workspace.terminals[index] = Some(SampledTerminal { terminal, frame });
            }
        }
        // Boundary frames are geometry/parameter values, independent of view.
        for (index, op) in workspace.ops.iter().enumerate() {
            workspace.normals[index] = match *op {
                Op::Terminal { .. } | Op::Parameters(_) => {
                    workspace.terminals[index].unwrap().frame.normal
                }
                Op::Mix { a, b, weight, .. } => {
                    if weight == 0.0 {
                        workspace.normals[a]
                    } else if weight == 1.0 {
                        workspace.normals[b]
                    } else {
                        workspace.geometry_normal
                    }
                }
                Op::Coverage { input, .. } => workspace.normals[input],
                Op::Layer { top, .. } => workspace.normals[top],
            };
        }
        for index in 0..workspace.ops.len() {
            if let Op::Layer {
                top,
                eta,
                roughness,
                absorption,
                scattering,
                thickness,
                film,
                incident_ior,
                ..
            } = workspace.ops[index]
            {
                workspace.layer_optics[index] = layer_optics(
                    workspace.normals[top],
                    eta,
                    roughness,
                    absorption,
                    scattering,
                    thickness,
                    film,
                    incident_ior,
                );
            }
        }
        workspace.scopes[0] = ScopeState {
            view: workspace.view,
            view_open: true,
            exit: [1.0; 3],
            ..Default::default()
        };
        for (scope_index, scope) in self.transport.scopes.iter().enumerate().skip(1) {
            let parent = workspace.scopes[scope.parent];
            let Op::Layer {
                top,
                eta,
                roughness,
                anisotropy,
                glint,
                absorption,
                scattering,
                thickness,
                film,
                incident_ior,
                ..
            } = workspace.ops[self.scope_ops[scope_index].unwrap()]
            else {
                unreachable!()
            };
            let macro_normal = workspace.normals[top];
            // The same perturbed interface normal is used for both
            // directions. A per-direction "facing" tilt would make the view
            // and light paths sample different normals and break reciprocity.
            let interface_normal = if scope.branch_count > 1 {
                if roughness > 0.0 {
                    perturb_interface_normal(
                        macro_normal,
                        interface_lobe_normal(
                            roughness,
                            anisotropy,
                            glint,
                            scope.branch,
                            scope.branch_count,
                        ),
                    )
                } else {
                    macro_normal
                }
            } else {
                perturb_interface_normal(macro_normal, [0.0, 0.0, 1.0])
            };
            let mapped = map_interface_spectrum(
                parent.view,
                interface_normal,
                eta,
                absorption,
                scattering,
                thickness,
                incident_ior,
                film,
                self.spectrum,
            )?;
            let weights = interface_branch_weight_spectrum(
                parent.view,
                macro_normal,
                interface_normal,
                &mapped,
                eta,
                branch_weight_roughness(roughness, anisotropy, glint),
                absorption,
                scattering,
                thickness,
                true,
                incident_ior,
                film,
                self.spectrum,
            );
            workspace.scopes[scope_index] = ScopeState {
                view: mapped.direction,
                exit: weights.unwrap_or([0.0; 3]),
                lobe_weight: scope.lobe_weight,
                view_open: parent.view_open && weights.is_some(),
                ..Default::default()
            };
        }
        for (index, node) in self.transport.nodes.iter().enumerate() {
            if matches!(node.op, TransportOp::Terminal) {
                let sampled = workspace.terminals[self.transport_ops[index]].unwrap();
                let frame = ShadingFrame {
                    view: workspace.scopes[node.scope].view,
                    ..sampled.frame
                };
                workspace.contexts[index] = Some(PreparedTerminal {
                    terminal: sampled.terminal,
                    frame,
                    pre: principled_pre(&sampled.terminal.surface, &frame),
                });
            }
        }
        for lobe in &mut workspace.scope_lobes {
            *lobe = ScopeLobe::default();
        }
        for (index, node) in self.transport.nodes.iter().enumerate() {
            workspace.descriptors[index] = match node.op {
                TransportOp::Terminal => {
                    let terminal = workspace.contexts[index].unwrap().terminal;
                    LobeDescriptor {
                        specular: terminal.surface.metallic.clamp(0.0, 1.0),
                        roughness: terminal.surface.perceptual_roughness.clamp(0.0, 1.0),
                    }
                }
                TransportOp::Mix { a, b } => {
                    let Op::Mix { weight, .. } = workspace.ops[self.transport_ops[index]] else {
                        unreachable!()
                    };
                    let a = workspace.descriptors[a];
                    let b = workspace.descriptors[b];
                    LobeDescriptor {
                        specular: a.specular * (1.0 - weight) + b.specular * weight,
                        roughness: a.roughness * (1.0 - weight) + b.roughness * weight,
                    }
                }
                TransportOp::Coverage { input } => workspace.descriptors[input],
                TransportOp::Layer {
                    bottom, bottom_scope, ..
                } => {
                    let descriptor = workspace.descriptors[bottom];
                    workspace.scope_lobes[bottom_scope].bottom = descriptor;
                    workspace.layer_descriptors[self.transport_ops[index]] = descriptor;
                    descriptor
                }
            };
        }
        for index in 0..workspace.ops.len() {
            if matches!(workspace.ops[index], Op::Layer { .. }) {
                let profile = workspace.layer_optics[index].profile;
                workspace.layer_optics[index].lobe_return =
                    lobe_table(&profile, workspace.layer_descriptors[index].roughness);
            }
        }
        for index in 1..workspace.scopes.len() {
            let descriptor = workspace.scope_lobes[index].bottom;
            if descriptor.specular <= 0.0 {
                continue;
            }
            let Some(layer_op) = self.scope_ops[index] else {
                continue;
            };
            let cosine = dot(workspace.scopes[index].view, workspace.normals[layer_op]);
            workspace.scope_lobes[index].view_lobe = lobe_return(
                &workspace.layer_optics[layer_op],
                cosine,
                descriptor.roughness,
            );
        }
        workspace.prepared = true;
        Ok(())
    }

    /// Evaluates one analytic or sampled incident direction. Radiance remains
    /// linear and unpremultiplied; geometric coverage is returned separately.
    /// Emission is not repeated for each light and is obtained via `emission`.
    pub fn evaluate_direct(
        &self,
        workspace: &mut LayeredWorkspace,
        light: DirectLightSample,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        self.check_workspace(workspace)?;
        if !finite3(light.direction)
            || dot(light.direction, light.direction) < 1.0e-12
            || !nonnegative3(light.illuminance)
            || !light.visibility.is_finite()
            || !(0.0..=1.0).contains(&light.visibility)
        {
            return Err(LayeredEvaluationError::InvalidLight);
        }
        let direction = normalize_or(light.direction, workspace.geometry_normal);
        self.evaluate_values(
            workspace,
            Some(DirectLightSample { direction, ..light }),
            budget,
        )?;
        let result = workspace.values[self.root];
        Ok(ResponseOutput {
            direct: result.direct,
            transmission: result.transmission,
            alpha: result.coverage,
            ..Default::default()
        })
    }

    /// Sources cross overlying media once on their way to the view. Calling
    /// this separately avoids adding emission once per incident light.
    pub fn emission(
        &self,
        workspace: &mut LayeredWorkspace,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        self.check_workspace(workspace)?;
        self.evaluate_values(workspace, None, budget)?;
        let value = workspace.values[self.root];
        Ok(ResponseOutput {
            emission: value.emission,
            alpha: value.coverage,
            ..Default::default()
        })
    }

    /// Integrates a bounded set of directional/point/area/environment samples
    /// supplied by the lighting integrator. Samples must already contain their
    /// estimator weights. Emission is evaluated once even for an empty set.
    pub fn integrate_direct_samples(
        &self,
        workspace: &mut LayeredWorkspace,
        samples: impl IntoIterator<Item = DirectLightSample>,
        max_samples: usize,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        let mut output = self.emission(workspace, budget)?;
        for (index, sample) in samples.into_iter().enumerate() {
            if index >= max_samples {
                return Err(LayeredEvaluationError::SampleBudgetExceeded);
            }
            let value = self.evaluate_direct(workspace, sample, budget)?;
            output.direct = add(output.direct, value.direct);
            output.transmission = add(output.transmission, value.transmission);
        }
        if !nonnegative3(output.direct) || !nonnegative3(output.transmission) {
            return Err(LayeredEvaluationError::InvalidResult);
        }
        Ok(output)
    }

    fn check_workspace(&self, workspace: &LayeredWorkspace) -> Result<(), LayeredEvaluationError> {
        if !Arc::ptr_eq(&workspace.layout, &self.ops) {
            return Err(LayeredEvaluationError::WorkspaceMismatch);
        }
        if !workspace.prepared {
            return Err(LayeredEvaluationError::NotPrepared);
        }
        Ok(())
    }

    fn evaluate_values(
        &self,
        workspace: &mut LayeredWorkspace,
        light: Option<DirectLightSample>,
        budget: &LobeSampleBudget,
    ) -> Result<(), LayeredEvaluationError> {
        if let Some(light) = light {
            workspace.scopes[0].light = light.direction;
            workspace.scopes[0].light_open = true;
            workspace.scopes[0].entry = [1.0; 3];
            for (index, scope) in self.transport.scopes.iter().enumerate().skip(1) {
                let parent = workspace.scopes[scope.parent];
                let Op::Layer {
                    top,
                    eta,
                    roughness,
                    anisotropy,
                    glint,
                    absorption,
                    scattering,
                    thickness,
                    film,
                    incident_ior,
                    ..
                } = workspace.ops[self.scope_ops[index].unwrap()]
                else {
                    unreachable!()
                };
                let macro_normal = workspace.normals[top];
                let interface_normal = if scope.branch_count > 1 {
                    if roughness > 0.0 {
                        perturb_interface_normal(
                            macro_normal,
                            interface_lobe_normal(
                                roughness,
                                anisotropy,
                                glint,
                                scope.branch,
                                scope.branch_count,
                            ),
                        )
                    } else {
                        macro_normal
                    }
                } else {
                    perturb_interface_normal(macro_normal, [0.0, 0.0, 1.0])
                };
                let mapped = map_interface_spectrum(
                    parent.light,
                    interface_normal,
                    eta,
                    absorption,
                    scattering,
                    thickness,
                    incident_ior,
                    film,
                    self.spectrum,
                )?;
                let weights = interface_branch_weight_spectrum(
                    parent.light,
                    macro_normal,
                    interface_normal,
                    &mapped,
                    eta,
                    branch_weight_roughness(roughness, anisotropy, glint),
                    absorption,
                    scattering,
                    thickness,
                    false,
                    incident_ior,
                    film,
                    self.spectrum,
                );
                workspace.scopes[index].light = mapped.direction;
                workspace.scopes[index].light_open = parent.light_open && weights.is_some();
                workspace.scopes[index].entry = weights.unwrap_or([0.0; 3]);
            }
        }
        for (index, node) in self.transport.nodes.iter().enumerate() {
            let source = self.transport_ops[index];
            let scope = workspace.scopes[node.scope];
            let value = match node.op {
                TransportOp::Terminal => {
                    let prepared =
                        workspace.contexts[index].ok_or(LayeredEvaluationError::NotPrepared)?;
                    let terminal = prepared.terminal;
                    let mut value = Value {
                        beam_in: terminal.beam_transmittance,
                        beam_out: terminal.beam_transmittance,
                        albedo: clamp_unit3(mul_scalar(
                            terminal.surface.base_color,
                            terminal.surface.base_weight.clamp(0.0, 1.0),
                        )),
                        coverage: terminal.surface.geometry_opacity,
                        emission: if scope.view_open {
                            terminal.surface.emissive
                        } else {
                            [0.0; 3]
                        },
                        ..Default::default()
                    };
                    if let Some(light) = light.filter(|_| scope.view_open && scope.light_open) {
                        let light = DirectLightSample {
                            direction: scope.light,
                            ..light
                        };
                        // Prevent a perturbed layer normal from leaking reflected light
                        // through the back of the actual geometry.
                        let mut channels = evaluate_principled_direct_channels_with_budget(
                            terminal.surface,
                            prepared.frame,
                            light,
                            &prepared.pre,
                            budget,
                        );
                        if dot(light.direction, workspace.geometry_normal) <= 0.0
                            || dot(scope.view, workspace.geometry_normal) <= 0.0
                        {
                            channels.direct = [0.0; 3];
                        }
                        value.direct = channels.direct;
                        value.transmission = channels.transmission;
                    }
                    value
                }
                TransportOp::Mix { a, b } => {
                    let Op::Mix { weight, .. } = workspace.ops[source] else {
                        unreachable!()
                    };
                    let a = workspace.values[a];
                    let b = workspace.values[b];
                    Value {
                        direct: mix3(a.direct, b.direct, weight),
                        transmission: mix3(a.transmission, b.transmission, weight),
                        emission: mix3(a.emission, b.emission, weight),
                        beam_in: mix3(a.beam_in, b.beam_in, weight),
                        beam_out: mix3(a.beam_out, b.beam_out, weight),
                        albedo: mix3(a.albedo, b.albedo, weight),
                        coverage: a.coverage * (1.0 - weight) + b.coverage * weight,
                    }
                }
                TransportOp::Coverage { input } => {
                    let Op::Coverage { mask, .. } = workspace.ops[source] else {
                        unreachable!()
                    };
                    Value {
                        coverage: workspace.values[input].coverage * mask,
                        ..workspace.values[input]
                    }
                }
                TransportOp::Layer {
                    top: top_index,
                    bottom,
                    bottom_scope,
                    previous,
                } => {
                    let Op::Layer {
                        eta,
                        roughness,
                        anisotropy,
                        glint,
                        sheen,
                        absorption,
                        thickness,
                        scattering,
                        film,
                        incident_ior,
                        ..
                    } = workspace.ops[source]
                    else {
                        unreachable!()
                    };
                    let top = workspace.values[top_index];
                    let bottom = workspace.values[bottom];
                    let branch_scope = workspace.scopes[bottom_scope];
                    let weight = branch_scope.lobe_weight;
                    let outgoing = branch_scope.exit;
                    let incoming = light.map_or([1.0; 3], |_| branch_scope.entry);
                    let entry = mul(top.beam_in, incoming);
                    let exit = mul(top.beam_out, outgoing);
                    // Bounded interlayer multiple scattering: every internal
                    // return factor is the directional Fresnel reflectance
                    // integrated against the two-way medium attenuation. The
                    // one-term series 1/(1 - albedo * E) accounts for repeated
                    // return/re-reflect trips of the diffuse-ish bottom
                    // subtree. It only rescales the round-trip transmission
                    // into the bottom subtree, so emission, beams and coverage
                    // keep their single-pass semantics.
                    let optics = workspace.layer_optics[source];
                    let bottom_descriptor = workspace.scope_lobes[bottom_scope].bottom;
                    let specular = bottom_descriptor.specular.clamp(0.0, 1.0);
                    let view_lobe = workspace.scope_lobes[bottom_scope].view_lobe;
                    let light_lobe = if light.is_some() && specular > 0.0 {
                        let cosine = dot(branch_scope.light, workspace.normals[source]);
                        lobe_return(&optics, cosine, bottom_descriptor.roughness)
                    } else {
                        [0.0; 3]
                    };
                    let mut gain = [1.0f32; 3];
                    for channel in 0..3 {
                        let return_factor = optics.return_factor[channel];
                        let effective = if light.is_some() {
                            return_factor * (1.0 - specular)
                                + view_lobe[channel].min(light_lobe[channel]) * specular
                        } else {
                            return_factor
                        };
                        gain[channel] =
                            multiple_scattering_gain(bottom.albedo[channel], effective);
                    }
                    let round_trip = mul(mul_scalar(mul(entry, exit), weight), gain);
                    let previous_value = previous.map(|index| workspace.values[index]);
                    let base_direct = previous_value.map_or(top.direct, |v| v.direct);
                    let base_transmission =
                        previous_value.map_or(top.transmission, |v| v.transmission);
                    let base_emission = previous_value.map_or(top.emission, |v| v.emission);
                    let base_beam_in = previous_value.map_or([0.0; 3], |v| v.beam_in);
                    let base_beam_out = previous_value.map_or([0.0; 3], |v| v.beam_out);
                    let base_coverage =
                        previous_value.map_or(top.coverage * bottom.coverage, |v| v.coverage);
                    let mut direct = add(base_direct, mul(round_trip, bottom.direct));
                    // Continuous rough-interface reflection: a single GGX /
                    // Smith / dielectric-Fresnel lobe evaluated at (view,
                    // light) on the macro normal. It is a distinct lobe, not a
                    // branch, so it is added once (first branch) and never
                    // multiplied by the branch weight. Smooth interfaces keep
                    // their delta reflectance and remain transmission-only in
                    // continuous evaluation.
                    if previous.is_none() && self.transport.scopes[bottom_scope].branch == 0 {
                        if let Some(light_sample) =
                            light.filter(|_| scope.view_open && scope.light_open)
                        {
                            let normal = workspace.normals[self.transport_ops[top_index]];
                            if roughness > 0.0
                                && dot(scope.light, workspace.geometry_normal) > 0.0
                                && dot(scope.view, workspace.geometry_normal) > 0.0
                            {
                                let response = interface_reflection_beam_anisotropic_spectrum(
                                    normal,
                                    scope.view,
                                    scope.light,
                                    eta,
                                    roughness,
                                    anisotropy,
                                    glint,
                                    incident_ior,
                                    film,
                                    self.spectrum,
                                );
                                if response.into_iter().any(|value| value > 0.0) {
                                    let beam = mul(top.beam_in, top.beam_out);
                                    let reflected = core::array::from_fn(|channel: usize| {
                                        let scale = response[channel] * light_sample.visibility;
                                        beam[channel]
                                            * light_sample.illuminance[channel]
                                            * scale
                                    });
                                    direct = add(direct, reflected);
                                }
                            }
                            // Fibre ("cloth sheen") lobe: a second scatterer on
                            // the *same* interface, so it is added whether or
                            // not the GGX lobe is active (a cloth interface may
                            // well be authored at roughness zero and rely on
                            // the fibre lobe alone). Both lobes are scaled by
                            // their own authored strength (`Fresnel` vs
                            // `sheen.weight`), which is the additive
                            // combination a stack with glint *and* sheen needs.
                            if let Some(sheen) = sheen {
                                if dot(scope.light, workspace.geometry_normal) > 0.0
                                    && dot(scope.view, workspace.geometry_normal) > 0.0
                                {
                                    let response =
                                        interface_sheen_beam(normal, scope.view, scope.light, sheen);
                                    if response > 0.0 {
                                        let beam = mul(top.beam_in, top.beam_out);
                                        let scale = response * light_sample.visibility;
                                        let reflected = core::array::from_fn(|channel: usize| {
                                            beam[channel]
                                                * light_sample.illuminance[channel]
                                                * scale
                                        });
                                        direct = add(direct, reflected);
                                    }
                                }
                            }
                            // Medium back-scatter: the second outlet of a
                            // scattering layer's medium (its two-flux `R`).
                            // It rides the same mount point as the fibre lobe
                            // and the same `beam * illuminance * visibility`
                            // shape, but it is not an interface lobe: it is
                            // added for every crossed layer whose medium
                            // scatters, including a smooth one, so the
                            // reflectance share the collapse used to book into
                            // the forward beam lands here instead. A medium with
                            // `sigma_s == 0` has no reflectance and emits
                            // nothing.
                            if scattering > 0.0
                                && dot(scope.light, workspace.geometry_normal) > 0.0
                                && dot(scope.view, workspace.geometry_normal) > 0.0
                            {
                                let response = interface_medium_reflection_beam(
                                    normal,
                                    scope.view,
                                    scope.light,
                                    eta,
                                    absorption,
                                    scattering,
                                    thickness,
                                );
                                if response.iter().any(|channel| *channel > 0.0) {
                                    let beam = mul(top.beam_in, top.beam_out);
                                    let reflected = core::array::from_fn(|channel: usize| {
                                        beam[channel]
                                            * light_sample.illuminance[channel]
                                            * response[channel]
                                            * light_sample.visibility
                                    });
                                    direct = add(direct, reflected);
                                }
                            }
                        }
                    }
                    // Hemisphere flux balance of the layer: exterior diffuse
                    // reflectance plus the light that enters, bounces inside
                    // (geometric series over the hemispherical return) and
                    // escapes again. For a lossless Lambertian substrate this
                    // is exactly one at unit albedo; for an index-matched
                    // interface it reduces to the absorbed one-way round trip.
                    let eta_sq = eta * eta;
                    let mut albedo = [0.0f32; 3];
                    for channel in 0..3 {
                        let entry = eta_sq * optics.escape[channel];
                        let diffuse_gain = multiple_scattering_gain(
                            bottom.albedo[channel],
                            optics.return_factor[channel],
                        );
                        let transmitted = entry
                            * optics.escape[channel]
                            * bottom.albedo[channel]
                            * diffuse_gain;
                        albedo[channel] = clamp01(
                            optics.diffuse_reflectance[channel] + transmitted,
                        );
                    }
                    Value {
                        direct,
                        transmission: add(
                            base_transmission,
                            mul(round_trip, bottom.transmission),
                        ),
                        emission: add(
                            base_emission,
                            mul_scalar(mul(exit, bottom.emission), weight),
                        ),
                        // The lobe weight belongs to the branch selection: it
                        // multiplies every branch-level contribution exactly
                        // once. direct/transmission/emission/beam_out already
                        // carry it through `round_trip`/`weighted_exit`; beam_in
                        // must carry the same weight so a nested rough layer
                        // averages its light-side beam instead of summing all
                        // lobes (which would scale nested energy by the lobe
                        // count).
                        beam_in: add(
                            base_beam_in,
                            mul(mul_scalar(entry, weight), bottom.beam_in),
                        ),
                        beam_out: add(
                            base_beam_out,
                            mul(mul_scalar(exit, weight), bottom.beam_out),
                        ),
                        albedo,
                        coverage: base_coverage,
                    }
                }
            };
            if !nonnegative3(value.direct)
                || !nonnegative3(value.transmission)
                || !nonnegative3(value.emission)
                || !value.coverage.is_finite()
                || !(0.0..=1.0).contains(&value.coverage)
            {
                return Err(LayeredEvaluationError::InvalidResult);
            }
            workspace.values[index] = value;
        }
        // Radiance leaving the outermost interface crosses the declared
        // exterior medium on its way to the view. The authored thickness is
        // that exterior path length, so no geometric distance is invented; an
        // absent medium or a non-absorbing one leaves every channel at exactly
        // one and the response bit-identical.
        if self.exterior_beam != [1.0; 3] {
            let value = &mut workspace.values[self.root];
            value.direct = mul(value.direct, self.exterior_beam);
            value.transmission = mul(value.transmission, self.exterior_beam);
            value.emission = mul(value.emission, self.exterior_beam);
        }
        Ok(())
    }
}

/// CPU resolve adapter for analytic directional and punctual illumination.
/// Other incident fields require the lighting owner's sampling/integration
/// policy, so this adapter rejects them instead of silently omitting energy.
/// It can be installed in `CpuResponseRegistry` for an admitted program; this
/// does not establish equivalence with that program's GPU executable.
pub struct AnalyticLayeredCpuResponse<P> {
    program: CompiledLayeredResponse,
    provider: P,
    workspace: RefCell<LayeredWorkspace>,
    budget: LobeSampleBudget,
    max_lights: usize,
}

fn geometry_uv_footprint(
    geometry: &crate::SurfaceSampleGeometry,
) -> Result<Option<[[f32; 2]; 2]>, LayeredEvaluationError> {
    if !geometry.uv_gradients.iter().all(|value| value.is_finite()) {
        return Err(LayeredEvaluationError::InvalidContext);
    }
    match geometry.gradients_valid {
        0 => Ok(None),
        1 => {
            let [dxu, dxv, dyu, dyv] = geometry.uv_gradients;
            Ok(Some([[dxu, dxv], [dyu, dyv]]))
        }
        _ => Err(LayeredEvaluationError::InvalidContext),
    }
}

impl<P: LayeredSurfaceProvider> AnalyticLayeredCpuResponse<P> {
    pub fn new(
        program: CompiledLayeredResponse,
        provider: P,
        budget: LobeSampleBudget,
        max_lights: usize,
    ) -> Self {
        let workspace = RefCell::new(program.workspace());
        Self {
            program,
            provider,
            workspace,
            budget,
            max_lights,
        }
    }
}

impl<P: LayeredSurfaceProvider> crate::CpuResponseEvaluator for AnalyticLayeredCpuResponse<P> {
    fn evaluate(
        &self,
        context: crate::CpuResponseContext<'_>,
    ) -> Result<ResponseOutput, crate::CpuResponseError> {
        let lighting = context.lighting;
        if !lighting.area.is_empty()
            || lighting.image_based.is_some()
            || lighting.ambient != [0.0; 3]
            || !context.uv_footprint_area.is_finite()
            || context.uv_footprint_area < 0.0
            || lighting
                .directional
                .len()
                .checked_add(lighting.punctual.len())
                .is_none_or(|n| n > self.max_lights)
        {
            return Err(crate::CpuResponseError::EvaluationFailed);
        }
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)?;
        let geometry = LayeredShadingContext {
            frame: context.frame,
            geometry_normal: context.geometry.normal,
            position: context.position,
            uv: context.geometry.uv,
            uv_footprint: geometry_uv_footprint(&context.geometry)
                .map_err(|_| crate::CpuResponseError::EvaluationFailed)?,
            uv_footprint_area: (context.uv_footprint_area > 0.0)
                .then_some(context.uv_footprint_area),
        };
        self.program
            .prepare(&mut workspace, &self.provider, &geometry)
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)?;
        let samples = lighting
            .directional
            .iter()
            .map(|l| DirectLightSample {
                direction: l.direction,
                illuminance: l.illuminance,
                visibility: l.visibility,
            })
            .chain(
                lighting
                    .punctual
                    .iter()
                    .filter_map(|l| l.sample(context.position)),
            );
        self.program
            .integrate_direct_samples(&mut workspace, samples, self.max_lights, &self.budget)
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)
    }
}

#[derive(Clone, Copy)]
struct InterfaceMapping {
    direction: [f32; 3],
    beam: [f32; 3],
    inverse_eta_sq: f32,
    angular_ratio: f32,
    open: bool,
}

// Directions point away from the scattering point, on either side of the
// virtual boundary. Incoming irradiance changes by cos_i/cos_t; outgoing
// radiance changes by 1/eta². Keeping these factors separate avoids applying
// a power transmittance as a BRDF or losing the solid-angle Jacobian.
fn map_interface(
    direction: [f32; 3],
    normal: [f32; 3],
    eta: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    incident_ior: f32,
    film: Option<ThinFilm>,
) -> Result<InterfaceMapping, LayeredEvaluationError> {
    map_interface_spectrum(
        direction,
        normal,
        eta,
        absorption,
        scattering,
        thickness,
        incident_ior,
        film,
        FilmSpectrum::ThreeChannel,
    )
}

/// [`map_interface`] with an explicit film evaluation mode.
fn map_interface_spectrum(
    direction: [f32; 3],
    normal: [f32; 3],
    eta: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    incident_ior: f32,
    film: Option<ThinFilm>,
    spectrum: FilmSpectrum,
) -> Result<InterfaceMapping, LayeredEvaluationError> {
    let cosine = dot(direction, normal).min(1.0);
    let mut mapping = InterfaceMapping {
        direction: normal,
        beam: [0.0; 3],
        inverse_eta_sq: 1.0,
        angular_ratio: 0.0,
        open: false,
    };
    if cosine <= 0.0 {
        return Ok(mapping);
    }
    let inverse_eta = 1.0 / eta;
    let inverse_eta_sq = inverse_eta * inverse_eta;
    if !inverse_eta_sq.is_finite() || inverse_eta_sq == 0.0 {
        return Err(LayeredEvaluationError::InvalidContext);
    }
    let sin2_t = (1.0 - cosine * cosine) * inverse_eta_sq;
    if sin2_t >= 1.0 {
        return Ok(mapping);
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let angular_ratio = cosine / cos_t;
    let refracted = add(
        mul_scalar(sub(direction, mul_scalar(normal, cosine)), inverse_eta),
        mul_scalar(normal, cos_t),
    );
    if !angular_ratio.is_finite() || !finite3(refracted) || dot(refracted, refracted) < 1e-12 {
        return Err(LayeredEvaluationError::InvalidResult);
    }
    mapping.direction = normalize_or(refracted, normal);
    mapping.beam = match film {
        Some(film) => film_beam_spectrum(
            incident_ior,
            eta,
            film,
            cosine,
            absorption,
            scattering,
            thickness,
            cos_t,
            spectrum,
        ),
        None => interface_beam(cosine, eta, absorption, scattering, thickness),
    };
    mapping.inverse_eta_sq = inverse_eta_sq;
    mapping.angular_ratio = angular_ratio;
    mapping.open = true;
    Ok(mapping)
}

/// One-way power transmission of a filmed interface: the coherent film
/// transmittance at the incident angle times the medium absorption along the
/// refracted path. The film is lossless, so `film_beam + film_reflectance`
/// stays exactly one per channel and absorption only adds a bound.
fn film_beam(
    incident_ior: f32,
    eta: f32,
    film: ThinFilm,
    cosine: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    cos_t: f32,
) -> [f32; 3] {
    film_beam_spectrum(
        incident_ior,
        eta,
        film,
        cosine,
        absorption,
        scattering,
        thickness,
        cos_t,
        FilmSpectrum::ThreeChannel,
    )
}

/// [`film_beam`] with an explicit film evaluation mode.
#[allow(clippy::too_many_arguments)]
fn film_beam_spectrum(
    incident_ior: f32,
    eta: f32,
    film: ThinFilm,
    cosine: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    cos_t: f32,
    spectrum: FilmSpectrum,
) -> [f32; 3] {
    let transmittance =
        spectrum.transmittance(incident_ior, eta * incident_ior, film, cosine.min(1.0));
    // Two-flux transmittance: a scattering layer's forward beam is only the `T`
    // outlet, the `R` outlet is the medium reflection lobe.
    let medium = if scattering > 0.0 {
        medium_two_flux(absorption, scattering, thickness, cos_t, false).0
    } else {
        medium_collapse(absorption, scattering, thickness, cos_t, false)
    };
    core::array::from_fn(|channel| transmittance[channel] * medium[channel])
}

/// One-way power transmission. The explicit eta ratio belongs to this Layer
/// boundary; callers must not encode the same interface again in the beam
/// coefficient. Total internal reflection closes the path before division.
///
/// `scattering` is the medium's scalar `sigma_s`; zero reproduces the historic
/// absorption-only Beer term bit for bit.
fn interface_beam(
    cosine: f32,
    eta: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
) -> [f32; 3] {
    if cosine <= 0.0 {
        return [0.0; 3];
    }
    let cosine = cosine.min(1.0);
    let sin2_t = (1.0 - cosine * cosine) / (eta * eta);
    if sin2_t >= 1.0 {
        return [0.0; 3];
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    // This is an arbitrary two-sided IOR ratio. The OpenPBR surface helper
    // clamps its material IOR above one and is invalid for an exiting medium.
    let rs = (cosine - eta * cos_t) / (cosine + eta * cos_t).max(1.0e-6);
    let rp = (eta * cosine - cos_t) / (eta * cosine + cos_t).max(1.0e-6);
    let transmission = 1.0 - 0.5 * (rs * rs + rp * rp);
    // Two-flux transmittance, matching `prism_layer_interface_beam_scatter` on
    // the GPU, which multiplies the same Fresnel factor by `prism_layer_medium_beam`.
    let medium = if scattering > 0.0 {
        medium_two_flux(absorption, scattering, thickness, cos_t, false).0
    } else {
        medium_collapse(absorption, scattering, thickness, cos_t, false)
    };
    core::array::from_fn(|c| transmission * medium[c])
}

/// Collapsed single-scatter medium response over one straight-through path.
///
/// This is an APPROXIMATION, not a random walk. Exact single scattering would
/// redistribute the in-scattered energy over the whole sphere and the multiple
/// scattering tail would need a full walk; here the scattered share is folded
/// back onto the straight-through lobe by its isotropic (Lambertian)
/// equivalent, which conserves energy but not angular distribution. With
/// `sigma_t = sigma_a + sigma_s`, `tau = sigma_t * thickness`,
/// `T = exp(-tau / cos)` and the single-scattering albedo `a = sigma_s /
/// sigma_t` the result is
/// `T + a * (1 - T)`: the transmitted share plus the isotropic in-scattered
/// share (equivalently `1 - (sigma_a / sigma_t) * (1 - T)`). `a == 1` (pure
/// scattering) is exactly one and `sigma_s == 0` reduces to the legacy
/// absorption-only Beer term. `twice` doubles the optical depth for the
/// incident-plus-reflected path of the hemisphere quadrature.
///
/// The collapse books the whole non-elastic share into the forward beam, so it
/// is only used where there is no reflectance outlet to book it in: the
/// absorption-only beam and the interlayer flux-balance quadrature. The
/// straight-through scattering beams use [`medium_two_flux`], whose `T` and `R`
/// split that share between the two outlets.
fn medium_collapse(
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    cosine: f32,
    twice: bool,
) -> [f32; 3] {
    let scattering = if scattering > 0.0 { scattering } else { 0.0 };
    // Division, not a reciprocal multiply: with `scattering == 0` this is the
    // exact legacy expression `exp(-sigma_a * thickness / cos)`.
    let cosine = cosine.max(1.0e-6);
    core::array::from_fn(|c| {
        let sigma_t = absorption[c] + scattering;
        let tau = sigma_t * thickness;
        let transmit = if !(tau > 0.0) {
            1.0
        } else if twice {
            prism_math::ops::exp(-2.0 * tau / cosine)
        } else {
            prism_math::ops::exp(-tau / cosine)
        };
        let albedo = if sigma_t > 0.0 { scattering / sigma_t } else { 0.0 };
        transmit + albedo * (1.0 - transmit)
    })
}

/// Kubelka-Munk two-flux slab: `(transmittance, reflectance)`, both per channel.
///
/// The collapse of [`medium_collapse`] answers with one number per channel, so
/// every non-elastic photon has to end up in the forward beam. A slab that can
/// also answer backwards needs two numbers: with `sigma_a` per channel,
/// `sigma_s` the scalar scattering coefficient, `sigma_t = sigma_a + sigma_s`
/// and the in-slab optical distance `L = thickness * (twice ? 2 : 1) / cos`,
/// the two-flux solution for the slab albedo `a_0 = sigma_s / sigma_t` is
///
/// - `a_0 >= 1` (no absorption): with `sd = sigma_s * L`,
///   `T = sd / (1 + sd)` and `R = 1 / (1 + sd)`;
/// - otherwise, with `a = 1 / a_0`, `b = sqrt(a^2 - 1)`, `sd = sigma_s * L`,
///   `den = a * sinh(b * sd) + b * cosh(b * sd)`:
///   `T = b / den` and `R = sinh(b * sd) / den`.
///
/// Both outlets are bounded by construction, `T + R <= 1` for every input
/// (`T + R == 1` exactly at `a_0 == 1`), so splitting the scattered share
/// between them cannot create energy. `sigma_s == 0` keeps the historic
/// absorption-only Beer term, expression-identical to [`medium_collapse`] with
/// `scattering == 0`, so a purely absorbing layer keeps its exact bits: the
/// `cosine <= 0` early-out is deliberately only on the scattering branch,
/// where the collapse's degenerate corner is not reachable.
fn medium_two_flux(
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    cosine: f32,
    twice: bool,
) -> ([f32; 3], [f32; 3]) {
    let scattering = if scattering > 0.0 { scattering } else { 0.0 };
    if !(scattering > 0.0) {
        // Division, not a reciprocal multiply, and the same `!(tau > 0.0)`
        // guard: with `scattering == 0` this is bit-for-bit the legacy
        // `exp(-sigma_a * thickness / cos)`.
        let cosine = cosine.max(1.0e-6);
        let transmit = core::array::from_fn(|channel| {
            let tau = absorption[channel] * thickness;
            if !(tau > 0.0) {
                1.0
            } else if twice {
                prism_math::ops::exp(-2.0 * tau / cosine)
            } else {
                prism_math::ops::exp(-tau / cosine)
            }
        });
        return (transmit, [0.0; 3]);
    }
    if !(cosine > 0.0) {
        return ([0.0; 3], [0.0; 3]);
    }
    let cosine = cosine.max(1.0e-6);
    let path = thickness * if twice { 2.0 } else { 1.0 } / cosine;
    let mut transmit = [0.0; 3];
    let mut reflect = [0.0; 3];
    for channel in 0..3 {
        let sigma_t = absorption[channel] + scattering;
        if !(sigma_t > 0.0) {
            transmit[channel] = 1.0;
            continue;
        }
        let albedo = scattering / sigma_t;
        let sd = scattering * path;
        let (t, r) = if albedo >= 1.0 {
            (sd / (1.0 + sd), 1.0 / (1.0 + sd))
        } else {
            let a = 1.0 / albedo;
            let b = prism_math::ops::sqrt(a * a - 1.0);
            // `sinh`/`cosh` are composed from `exp` so the CPU and the WGSL
            // twin evaluate the same expression tree instead of depending on
            // each backend's library entry points. Above `b * sd ~ 80` the f32
            // pair overflows; the ratio it feeds tends to the semi-infinite-slab
            // limit `(0, a - b)` there, which the saturated value reproduces to
            // within f32 noise.
            let f = (b * sd).min(80.0);
            let ex = prism_math::ops::exp(f);
            let sh = 0.5 * (ex - 1.0 / ex);
            let ch = 0.5 * (ex + 1.0 / ex);
            let den = a * sh + b * ch;
            (b / den, sh / den)
        };
        transmit[channel] = if t.is_finite() { t.max(0.0) } else { 0.0 };
        reflect[channel] = if r.is_finite() { r.max(0.0) } else { 0.0 };
    }
    (transmit, reflect)
}

/// Rough internal reflectance averaged over an 8-point NDF quadrature.
///
/// With `h` an NDF quantile and `x_c` the internal incident direction of
/// cosine `c`, this is `E_NDF[F(c_h, 1/eta) * G2(c, c_l) * (x·h)/(c * (n·h))]`
/// restricted to reflected directions with `c_l = 2(c·h)(h·n) - c > 0`. The
/// `G1` factor of the VNDF weight cancels against the NDF density. It is
/// symmetric with the transmission branch weight used by the scope states.
fn rough_internal_reflectance(
    macro_normal: [f32; 3],
    cosine: f32,
    roughness: f32,
    eta: f32,
) -> f32 {
    const SAMPLES: usize = 8;
    if !(cosine > 1.0e-6) || !(eta > 0.0) || !eta.is_finite() {
        return 0.0;
    }
    let helper = if macro_normal[2].abs() >= 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let tangent = normalize_or(cross(helper, macro_normal), [1.0, 0.0, 0.0]);
    let sin_theta = (1.0 - cosine * cosine).max(0.0).sqrt();
    let incident = add(
        mul_scalar(tangent, sin_theta),
        mul_scalar(macro_normal, cosine),
    );
    let inverse_eta = 1.0 / eta;
    let mut sum = 0.0f32;
    for sample in 0..SAMPLES {
        let half = perturb_interface_normal(
            macro_normal,
            ggx_lobe_normal(roughness, sample, SAMPLES),
        );
        let cos_h = dot(incident, half);
        let cos_nh = dot(macro_normal, half);
        if !(cos_h > 1.0e-6) || !(cos_nh > 1.0e-6) {
            continue;
        }
        let cos_l = 2.0 * cos_h * cos_nh - cosine;
        if !(cos_l > 1.0e-6) {
            continue;
        }
        let fresnel =
            (1.0 - interface_beam(cos_h.min(1.0), inverse_eta, [0.0; 3], 0.0, 0.0)[0]).clamp(0.0, 1.0);
        let geometry = smith_g2(cosine, cos_l.min(1.0), roughness);
        let term = fresnel * geometry * (cos_h / (cosine * cos_nh));
        if term.is_finite() && term > 0.0 {
            sum += term;
        }
    }
    (sum / SAMPLES as f32).clamp(0.0, 1.0)
}

/// Ordered internal optics of one interface / medium pair.
///
/// `E = integral_0^1 R_in(c) exp(-2 sigma d / c) 2c dc` with `R_in` the
/// unpolarized dielectric reflectance for a ray travelling inside the layer
/// and `c` its internal cosine. The interval is split at the critical angle
/// `c_crit = sqrt(1 - 1/eta^2)` (when `eta > 1`); each part is integrated
/// with an 8-point midpoint rule after removing the critical-angle
/// square-root singularity. Smooth interfaces use the analytic Fresnel
/// reflectance directly; rough interfaces replace it with
/// [`rough_internal_reflectance`] at the same 16 cosine samples. The same
/// scheme is emitted verbatim in WGSL, keeping CPU and GPU numerically
/// identical while every loop bound stays a compile-time constant (8 + 8).
///
/// The quadrature also yields the internal flux that escapes the layer
/// (`escape = integral (1 - R_in(c)) exp(-sigma d / c) 2c dc`) and the lossless
/// exterior hemisphere reflectance (`R_hem = 1 - eta^2 (1 - E0)`). Both feed
/// the hemisphere flux-balance albedo proxy, which is exact for a Lambertian
/// substrate and stays bounded for every roughness, absorption and eta.
/// Denominator of the interface/slab reflection series `1 - R * reflection`.
///
/// A scattering slab that answers backwards by `back` feeds the interface
/// again, so the flux that keeps travelling towards the same outlet is
/// `1 / (1 - back * reflection)`: a geometric series in "slab back-scatter times
/// interface reflectance". `back == 0` yields exactly `1.0`, so an
/// absorption-only layer keeps the historic bits. The floor keeps a grazing
/// cell (both factors near one) from exploding.
fn medium_series(back: f32, reflection: f32) -> f32 {
    (1.0 - (back * reflection).clamp(0.0, 0.999)).max(1.0e-3)
}

fn layer_optics(
    macro_normal: [f32; 3],
    eta: f32,
    roughness: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    film: Option<ThinFilm>,
    incident_ior: f32,
) -> LayerOptics {
    const STEPS: usize = 8;
    let mut optics = LayerOptics::default();
    if !(eta > 0.0) || !eta.is_finite() {
        return optics;
    }
    let rough = roughness > 1.0e-6;
    // A film makes the interface reflectance chromatic. For a smooth interface
    // the Airy response is the exact per-channel power reflectance; for a rough
    // one the scalar internal GGX integral is tinted by the Airy/bare ratio at
    // the macro cosine (see the closure below). Either way the hemisphere
    // quadrature carries three channels and the multiple-scattering gain it
    // feeds is tinted by the film. The GPU emits the same shape, see
    // `layer_ol_*` in `directional_codegen/transport.rs`.
    let reflectance = |cosine: f32| -> [f32; 3] {
        // The quadrature asks for the reflectance seen from *inside* the layer
        // (the same convention as the bare `1 - interface_beam` below), so the
        // layer's own index is the incident medium and the historic `1 / eta`
        // ratio decides the exit index. A lossless film's reflectance is
        // reciprocal, so evaluating the same stack from this side is exact in
        // power.
        let bare = (1.0
            - interface_beam(cosine.max(1.0e-6), 1.0 / eta, [0.0; 3], 0.0, 0.0)[0])
        .clamp(0.0, 1.0);
        if let Some(film) = film {
            let airy =
                FilmSpectrum::ThreeChannel.reflectance(eta * incident_ior, incident_ior, film, cosine);
            if !rough {
                return airy;
            }
            // A rough filmed interface has no closed-form per-channel integral,
            // so the scalar GGX internal integral is tinted by the Airy/bare
            // reflectance ratio at the macro cosine. The ratio is only taken
            // while the bare interface actually transmits (`bare > 0.02`);
            // beyond the critical angle the interface is a mirror and the film
            // cannot tint it. A zero-thickness film keeps ratio == 1 exactly.
            let scalar = rough_internal_reflectance(macro_normal, cosine, roughness, eta);
            if bare > 0.02 {
                return core::array::from_fn(|channel| {
                    let tint = (airy[channel] / bare).clamp(0.0, 8.0);
                    (scalar * tint).clamp(0.0, 1.0)
                });
            }
            return [scalar; 3];
        }
        let scalar = if rough {
            rough_internal_reflectance(macro_normal, cosine, roughness, eta)
        } else {
            bare
        };
        [scalar; 3]
    };
    // Optical depth is the total extinction `sigma_t * thickness`. A scattering
    // layer integrates the two-flux transmittance, matching the `layer_ol_*`
    // hemisphere quadrature on the GPU, which evaluates the same table with
    // `prism_layer_medium_beam` / `_twice`; the reflectance outlet is the
    // medium reflection lobe and never enters this forward-table. `scattering
    // == 0` reproduces the historic absorption-only `exp(-2 sigma_a d / c)` /
    // `exp(-sigma_a d / c)` exactly through [`medium_collapse`].
    let depth = [
        (absorption[0] + scattering) * thickness,
        (absorption[1] + scattering) * thickness,
        (absorption[2] + scattering) * thickness,
    ];
    let albedo = [
        if depth[0] > 0.0 {
            scattering / (absorption[0] + scattering)
        } else {
            0.0
        },
        if depth[1] > 0.0 {
            scattering / (absorption[1] + scattering)
        } else {
            0.0
        },
        if depth[2] > 0.0 {
            scattering / (absorption[2] + scattering)
        } else {
            0.0
        },
    ];
    let attenuation = |channel: usize, cosine: f32, twice: bool| -> f32 {
        if scattering > 0.0 {
            // Two-flux transmittance, matching `prism_layer_medium_beam` /
            // `prism_layer_medium_beam_twice` on the GPU, which build this same
            // quadrature in `directional_codegen/transport.rs` (`layer_ol_*`).
            return medium_two_flux(absorption, scattering, thickness, cosine, twice).0[channel];
        }
        let d = depth[channel];
        if d <= 0.0 {
            1.0
        } else {
            let exponent = if twice { -2.0 } else { -1.0 };
            let transmit = (exponent * d / cosine.max(1.0e-6)).exp();
            transmit + albedo[channel] * (1.0 - transmit)
        }
    };
    let mut accumulate = |cosine: f32, weight: f32, e0: &mut [f32; 3]| -> [f32; 3] {
        let reflection = reflectance(cosine);
        for channel in 0..3 {
            e0[channel] += weight * reflection[channel];
        }
        for channel in 0..3 {
            let transmission = 1.0 - reflection[channel];
            // A slab that scatters also answers backwards, so the flux this
            // cell carries towards the interface is not simply `T` times the
            // interface transmission: the back-scattered share `R` folds the
            // beam into the interface again and returns, which is a geometric
            // series in `R * reflection`. Without the series the internal
            // multiple reflection is dropped and a high-albedo slab
            // under-escapes; with it the two outlets stay a partition of the
            // same flux. `R == 0` divides by exactly `1.0`, so an
            // absorption-only layer keeps its historic bits.
            let back = if scattering > 0.0 {
                medium_two_flux(absorption, scattering, thickness, cosine, false).1[channel]
            } else {
                0.0
            };
            let series = medium_series(back, reflection[channel]);
            optics.return_factor[channel] +=
                weight * reflection[channel] * attenuation(channel, cosine, true) / series;
            optics.escape[channel] +=
                weight * transmission * attenuation(channel, cosine, false) / series;
        }
        reflection
    };
    let mut e0 = [0.0f32; 3];
    if eta > 1.0 {
        let critical = (1.0 - 1.0 / (eta * eta)).max(0.0).sqrt();
        let part_weight = critical * critical / STEPS as f32;
        for step in 0..STEPS {
            let v = (step as f32 + 0.5) / STEPS as f32;
            let cosine = critical * v.sqrt();
            accumulate(cosine, part_weight, &mut e0);
        }
    }
    // u = cos^2(exterior): c(u) = sqrt(1 - (1-u)/eta^2), 2c dc = du/eta^2.
    let lower = (1.0 - eta * eta).max(0.0);
    for step in 0..STEPS {
        let u = lower + (1.0 - lower) * ((step as f32 + 0.5) / STEPS as f32);
        let cosine = (1.0 - (1.0 - u) / (eta * eta)).max(0.0).sqrt();
        let weight = (1.0 - lower) / (STEPS as f32 * eta * eta);
        accumulate(cosine, weight, &mut e0);
    }
    optics.diffuse_reflectance = core::array::from_fn(|channel| {
        (1.0 - eta * eta * (1.0 - e0[channel])).clamp(0.0, 1.0)
    });
    for channel in 0..3 {
        optics.return_factor[channel] = optics.return_factor[channel].clamp(0.0, 0.999);
        optics.escape[channel] = optics.escape[channel].clamp(0.0, 1.0);
    }
    for (index, node) in optics.profile.iter_mut().enumerate() {
        let cosine = (index as f32 + 0.5) / PROFILE_NODES as f32;
        let reflection = reflectance(cosine);
        for channel in 0..3 {
            let back = if scattering > 0.0 {
                medium_two_flux(absorption, scattering, thickness, cosine, false).1[channel]
            } else {
                0.0
            };
            let series = medium_series(back, reflection[channel]);
            node[channel] = reflection[channel] * attenuation(channel, cosine, true) / series;
        }
    }
    optics
}

/// Linear interpolation in the cell-centered internal-return profile.
fn interpolate_profile(profile: &[[f32; 3]; PROFILE_NODES], cosine: f32) -> [f32; 3] {
    let position = (cosine * PROFILE_NODES as f32 - 0.5).clamp(0.0, (PROFILE_NODES - 1) as f32);
    let lower = position.floor() as usize;
    let fraction = position - lower as f32;
    let upper = (lower + 1).min(PROFILE_NODES - 1);
    let mut result = [0.0f32; 3];
    for channel in 0..3 {
        result[channel] =
            profile[lower][channel] * (1.0 - fraction) + profile[upper][channel] * fraction;
    }
    result
}

/// Geometric specular anti-aliasing: widen one layer's GGX width by its
/// authored normal variance.
///
/// This is the single entry point for that filtering: every consumer of a
/// layer's roughness (lobe normals, branch weights, internal return factors,
/// the albedo chain and the continuous interface lobe) is fed the filtered
/// value, so they all agree on one GGX width.
///
/// The variance is an authored `σ²`-like quantity in `[0, 1]`; the capped
/// kernel roughness `min(2σ², KAPPA_MAX)` is added to the squared GGX width by
/// the shared specular-AA reference, so this function contributes no new math.
/// A zero (or non-finite) variance is the exact identity: the raw perceptual
/// roughness is returned unchanged, because `sqrt(r²) != r` in `f32` for some
/// inputs and the unfiltered path must stay bit-exact.
fn filtered_layer_roughness(roughness: f32, normal_variance: f32) -> f32 {
    if !roughness.is_finite() {
        return 0.0;
    }
    let base = roughness.clamp(0.0, 1.0);
    if !normal_variance.is_finite() || normal_variance <= 0.0 {
        return base;
    }
    // `alpha` is the squared perceptual roughness here, which is exactly the
    // `alpha` the internal optics helpers reconstruct as `roughness * roughness`.
    let alpha = (base * base).max(1.0e-4);
    let filtered = filter_alpha_sq(alpha, normal_variance, SPECULAR_AA_KAPPA_MAX);
    filtered.max(0.0).sqrt().clamp(0.0, 1.0)
}

/// Average of the internal return over an isotropic GGX lobe of the bottom
/// surface, evaluated with a deterministic 8x8 (NDF quantile, azimuth) grid.
///
/// For a Lambertian bottom this is only ever blended with weight zero (its
/// series stays the exact hemispherical `return_factor`); for a specular or
/// metallic bottom it is the actual distribution of returning light, so the
/// interlayer series no longer assumes a hemispherical diffuse return.
fn lobe_average(profile: &[[f32; 3]; PROFILE_NODES], cosine: f32, roughness: f32) -> [f32; 3] {
    let mut result = [0.0f32; 3];
    if !(cosine > 1.0e-6) || !cosine.is_finite() || !roughness.is_finite() {
        return result;
    }
    let c = cosine.min(1.0);
    let sin_theta = (1.0 - c * c).max(0.0).sqrt();
    let alpha = (roughness.clamp(0.0, 1.0) * roughness.clamp(0.0, 1.0)).max(1.0e-4);
    let alpha_sq = alpha * alpha;
    let mut denominator = 0.0f32;
    for sample in 0..LOBE_SAMPLES {
        let quantile = sample / LOBE_AZIMUTHS;
        let azimuth = sample % LOBE_AZIMUTHS;
        let u1 = ((quantile as f32 + 0.5) / LOBE_QUANTILES as f32).clamp(1.0e-6, 1.0 - 1.0e-6);
        let phi = core::f32::consts::TAU * (azimuth as f32 + 0.5) / LOBE_AZIMUTHS as f32;
        let cos_half = ((1.0 - u1) / (1.0 + (alpha_sq - 1.0) * u1)).max(0.0).sqrt();
        let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
        let cos_phi = prism_math::ops::cos(phi);
        let cos_xh = sin_theta * sin_half * cos_phi + c * cos_half;
        if !(cos_xh > 1.0e-6) {
            continue;
        }
        let outgoing = 2.0 * cos_xh * cos_half - c;
        if !(outgoing > 1.0e-6) {
            continue;
        }
        let geometry = smith_g2(c, outgoing.min(1.0), roughness);
        if !(geometry > 0.0) {
            continue;
        }
        let weight = geometry / (cos_xh * cos_xh);
        let sample_value = interpolate_profile(profile, outgoing);
        for channel in 0..3 {
            result[channel] += weight * sample_value[channel];
        }
        denominator += weight;
    }
    if denominator > 0.0 {
        for channel in 0..3 {
            result[channel] = (result[channel] / denominator).clamp(0.0, 1.0);
        }
    } else {
        result = [0.0; 3];
    }
    result
}

/// Cell-centered lobe-averaged internal return at an internal cosine.
fn lobe_return(optics: &LayerOptics, cosine: f32, roughness: f32) -> [f32; 3] {
    if !(cosine > 1.0e-6) || !cosine.is_finite() || !roughness.is_finite() {
        return [0.0; 3];
    }
    interpolate_profile(&optics.lobe_return, cosine)
}

/// Tabulate [`lobe_average`] at the cell centers for one bottom roughness.
fn lobe_table(profile: &[[f32; 3]; PROFILE_NODES], roughness: f32) -> [[f32; 3]; PROFILE_NODES] {
    let mut table = [[0.0; 3]; PROFILE_NODES];
    for (index, node) in table.iter_mut().enumerate() {
        let cosine = (index as f32 + 0.5) / PROFILE_NODES as f32;
        *node = lobe_average(profile, cosine, roughness);
    }
    table
}

/// Physical single-scatter branch weight for one side of a rough interface.
///
/// Given the incident direction `x` (view or light, in the parent scope), the
/// macro normal `n`, the sampled interface half vector `h` and the refracted
/// direction `t` from [`map_interface`], the per-side amplitude is
/// `(1 - F(x·h)) * G2(cos_x, cos_t) * (x·h) / (cos_x * (n·h)) * attenuation`.
/// The view side additionally carries `1/eta^2` (radiance conversion) and the
/// light side carries `cos_light / cos_t` (irradiance measure change), so the
/// product of the two sides is symmetric in (view, light) and equals the
/// reference VNDF-sampled GGX single-scatter transmission integrand with the
/// shared NDF quadrature weight applied once. Smooth interfaces (`h = n`)
/// reduce exactly to the analytic Fresnel/absorption beam. An index-matched
/// interface (`eta == 1`) is a lossless refraction identity (absorption
/// only). Returns `None` when the branch is closed or grazing-degenerate.
fn interface_branch_weight(
    direction: [f32; 3],
    macro_normal: [f32; 3],
    interface_normal: [f32; 3],
    mapped: &InterfaceMapping,
    eta: f32,
    roughness: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    view: bool,
    incident_ior: f32,
    film: Option<ThinFilm>,
) -> Option<[f32; 3]> {
    interface_branch_weight_spectrum(
        direction,
        macro_normal,
        interface_normal,
        mapped,
        eta,
        roughness,
        absorption,
        scattering,
        thickness,
        view,
        incident_ior,
        film,
        FilmSpectrum::ThreeChannel,
    )
}

/// [`interface_branch_weight`] with an explicit film evaluation mode.
#[allow(clippy::too_many_arguments)]
fn interface_branch_weight_spectrum(
    direction: [f32; 3],
    macro_normal: [f32; 3],
    interface_normal: [f32; 3],
    mapped: &InterfaceMapping,
    eta: f32,
    roughness: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
    view: bool,
    incident_ior: f32,
    film: Option<ThinFilm>,
    spectrum: FilmSpectrum,
) -> Option<[f32; 3]> {
    if !mapped.open || !(eta > 0.0) || !eta.is_finite() {
        return None;
    }
    let cos_x = dot(direction, macro_normal);
    let cos_t = dot(mapped.direction, macro_normal);
    let cos_nh = dot(macro_normal, interface_normal);
    let cos_xh = dot(direction, interface_normal);
    if !(cos_x > 1.0e-6) || !(cos_t > 1.0e-6) || !(cos_nh > 1.0e-6) || !(cos_xh > 0.0) {
        return None;
    }
    let attenuation = |channel: usize| -> f32 {
        if scattering > 0.0 {
            // Two-flux transmittance, matching `prism_layer_branch_weight_scatter`
            // on the GPU, which scales the same microfacet factor by
            // `prism_layer_medium_beam`.
            return medium_two_flux(absorption, scattering, thickness, cos_t, false).0[channel];
        }
        let sigma_t = absorption[channel] + scattering;
        let depth = sigma_t * thickness;
        if depth <= 0.0 {
            1.0
        } else {
            let transmit = prism_math::ops::exp(-depth / cos_t.max(1.0e-6));
            let albedo = if sigma_t > 0.0 { scattering / sigma_t } else { 0.0 };
            transmit + albedo * (1.0 - transmit)
        }
    };
    if eta == 1.0 && film.is_none() {
        let weights = core::array::from_fn(|channel| attenuation(channel).clamp(0.0, 1.0));
        return Some(weights);
    }
    let geometry = smith_g2(cos_x.min(1.0), cos_t.min(1.0), roughness);
    let ratio = if view {
        cos_xh / (cos_x * cos_nh)
    } else {
        cos_xh / (cos_nh * cos_t.max(1.0e-6))
    };
    let mut result = [0.0f32; 3];
    match film {
        Some(film) => {
            // A lossless film is an index-matched refraction identity too, but
            // it still reflects: its power response is per channel, so the
            // scalar microfacet factor is applied channel-wise.
            let transmittance = spectrum.transmittance(
                incident_ior,
                eta * incident_ior,
                film,
                cos_xh.min(1.0),
            );
            let scale = geometry * ratio * if view { mapped.inverse_eta_sq } else { 1.0 };
            for channel in 0..3 {
                result[channel] =
                    transmittance[channel].clamp(0.0, 1.0) * scale * attenuation(channel);
            }
        }
        None => {
            let transmission =
                interface_beam(cos_xh.min(1.0), eta, [0.0; 3], 0.0, 0.0)[0].clamp(0.0, 1.0);
            let weight = transmission
                * geometry
                * ratio
                * if view { mapped.inverse_eta_sq } else { 1.0 };
            if !weight.is_finite() || weight < 0.0 {
                return None;
            }
            for channel in 0..3 {
                result[channel] = weight * attenuation(channel);
            }
        }
    }
    if !finite3(result) || !nonnegative3(result) {
        return None;
    }
    Some(result)
}

/// Gain of the geometric series of internal returns (one bounded term).
fn multiple_scattering_gain(albedo: f32, return_factor: f32) -> f32 {
    (1.0 - albedo.clamp(0.0, 1.0) * return_factor.clamp(0.0, 0.999))
        .max(1.0e-3)
        .recip()
}

/// Continuous dielectric reflection lobe response `f * cos(light, n)`.
///
/// GGX NDF, height-correlated Smith G2 and two-polarization Fresnel evaluated
/// at the half vector. It is symmetric in (view, light). Smooth interfaces
/// (`roughness <= 0`) have no continuous lobe: their reflection is a delta
/// and handled outside continuous evaluation.
fn interface_reflection_response(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    eta: f32,
    roughness: f32,
) -> f32 {
    interface_reflection_beam(normal, view, light, eta, roughness, 1.0, None)[0]
}

/// Tangent-space interface lobe normal for a branch index.
///
/// The isotropic case delegates to [`ggx_lobe_normal`], which keeps every
/// pre-anisotropy interface bit-identical; an anisotropic interface samples the
/// same deterministic lobe coordinates through the elongated GGX slope
/// distribution and rotates them by the authored tangent-frame rotation.
///
/// A glinted interface keeps the very same lobe coordinates but feeds them the
/// roughness of the sub-lobe that lobe index belongs to (see
/// [`InterfaceGlintGgx::samples_glint`]), so the sequence is deterministic and
/// the CPU and the generated shader pick the same sub-lobe for the same index.
fn interface_lobe_normal(
    roughness: f32,
    anisotropy: InterfaceAnisotropy,
    glint: Option<InterfaceGlint>,
    index: usize,
    count: usize,
) -> [f32; 3] {
    let sampled = match glint.filter(|glint| !glint.is_identity()) {
        Some(glint) => {
            InterfaceGlintGgx::from_roughness(roughness, glint).sampled_roughness(index, count)
        }
        None => roughness,
    };
    if anisotropy.is_isotropic() {
        return ggx_lobe_normal(sampled, index, count);
    }
    InterfaceAnisotropyGgx::new(sampled, anisotropy.anisotropy, anisotropy.rotation)
        .lobe_normal(index, count)
}

/// Roughness handed to the shared, deliberately isotropic energy integrals.
///
/// The per-branch split, the internal return factor and the
/// multiple-scattering gain stay isotropic: an anisotropic interface is
/// evaluated with its equivalent isotropic roughness (the geometric-mean GGX
/// alpha), so anisotropy redistributes the highlight shape without changing the
/// per-branch energy split. Making those integrals anisotropic would need new
/// shader primitives and would exceed the 64 KiB generated-source budget.
fn branch_weight_roughness(
    roughness: f32,
    anisotropy: InterfaceAnisotropy,
    glint: Option<InterfaceGlint>,
) -> f32 {
    // A glinted interface collapses to the equivalent isotropic roughness of
    // its mixture first, so the shared energy integrals see one scalar lobe
    // exactly as they do for anisotropy. The identity is not stored, so the
    // glint-free path keeps the authored roughness untouched.
    let roughness = match glint.filter(|glint| !glint.is_identity()) {
        Some(glint) => {
            InterfaceGlintGgx::from_roughness(roughness, glint).equivalent_isotropic_roughness()
        }
        None => roughness,
    };
    if anisotropy.is_isotropic() {
        return roughness;
    }
    InterfaceAnisotropyGgx::new(roughness, anisotropy.anisotropy, anisotropy.rotation)
        .equivalent_isotropic_roughness()
}

/// GGX alpha of a perceptual roughness, matching [`ggx_ndf`]'s remap.
///
/// The floor is the one the isotropic helpers apply inside the NDF, so
/// plugging [`InterfaceGlintGgx::glint_roughness`] back into [`ggx_ndf`]
/// reproduces `glint_alpha` exactly.
fn glint_alpha_of(roughness: f32) -> f32 {
    let r = roughness.clamp(0.0, 1.0);
    (r * r).max(1.0e-4)
}

/// Isotropic GGX normal distribution written in alpha space; the formula is the
/// one [`ggx_ndf`] uses, so a mixture term reproduces it bit for bit.
fn ggx_ndf_alpha(n_dot_h: f32, alpha: f32) -> f32 {
    if n_dot_h <= 0.0 {
        return 0.0;
    }
    let alpha = alpha.max(1.0e-4);
    let alpha2 = alpha * alpha;
    let c = n_dot_h.min(1.0);
    let denominator = c * c * (alpha2 - 1.0) + 1.0;
    alpha2 / (core::f32::consts::PI * denominator * denominator).max(1.0e-8)
}

/// Height-correlated Smith GGX term written in alpha space; the formula is the
/// one [`smith_g2`] uses.
fn smith_g2_alpha(cos_i: f32, cos_o: f32, alpha: f32) -> f32 {
    if cos_i <= 0.0 || cos_o <= 0.0 {
        return 0.0;
    }
    let lambda = |cos_theta: f32| -> f32 {
        let c = cos_theta.clamp(0.0, 1.0);
        if c <= 1.0e-6 {
            return 1.0e6;
        }
        let tan2 = (1.0 - c * c) / (c * c);
        0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
    };
    1.0 / (1.0 + lambda(cos_i) + lambda(cos_o))
}

/// Two-scale ("glint") interface lobe of the reference evaluator.
///
/// Mirrors [`InterfaceAnisotropyGgx`] for the interface glint mixture: it keeps
/// the authored geometry in GGX alpha space and exposes the normal
/// distribution, the Smith term, the deterministic sub-lobe selection and the
/// equivalent isotropic roughness of the mixture, so the reference evaluator
/// and the generated WGSL share one arithmetic.
///
/// **Mixture:** the interface reflects as `(1 - density)` of the authored lobe
/// and `density` of the narrowed "glitter" lobe. Both sub-lobes are normalised
/// GGX lobes sharing one sample direction, so the lobe weight is the convex
/// combination
///
/// ```text
/// weight(h) = (1 - density) * D_base(h) * G_base(v, l)
///           +      density  * D_glint(h) * G_glint(v, l)
/// ```
///
/// evaluated at the *sampled* half vector `h`. A convex combination of two
/// unit-normalised lobes can never exceed the larger of the two, so the
/// interface stays energy bounded (its white-furnace integral never exceeds the
/// authored single lobe's). Adding two *independently normalised* lobes instead
/// would double count the shared quadrature weight and could exceed unit
/// energy.
///
/// **Sub-lobe selection:** [`Self::samples_glint`] depends only on the lobe
/// index and the quadrature count, mirroring the baked `layer_lobe_*` tables
/// and the compile-time glint literals of the generated shader. There is no RNG
/// and no per-pixel state, so the CPU and the GPU choose the same sub-lobe for
/// the same index and every sequence is reproducible.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceGlintGgx {
    /// Authored GGX alpha of the base lobe, in `[1.0e-4, 1.0]`.
    pub base_alpha: f32,
    /// GGX alpha of the glitter sub-lobe, `base_alpha * scale`.
    pub glint_alpha: f32,
    /// Fraction of the micro-surface that mirrors with `glint_alpha`.
    pub density: f32,
}

impl InterfaceGlintGgx {
    /// Smallest alpha the mixture reasons in.
    pub const MIN_ALPHA: f32 = 1.0e-4;

    /// Builds the mixture from two alphas and a density.
    ///
    /// Every input is clamped into its valid range, so a malformed authoring
    /// value can never produce a NaN lobe; the constructors upstream already
    /// validate, this is the total fallback.
    pub fn new(base_alpha: f32, glint_alpha: f32, density: f32) -> Self {
        let clamp_alpha = |alpha: f32| -> f32 {
            if alpha.is_finite() {
                alpha.clamp(Self::MIN_ALPHA, 1.0)
            } else {
                Self::MIN_ALPHA
            }
        };
        Self {
            base_alpha: clamp_alpha(base_alpha),
            glint_alpha: clamp_alpha(glint_alpha),
            density: if density.is_finite() {
                density.clamp(0.0, 1.0)
            } else {
                0.0
            },
        }
    }

    /// Builds the mixture of `roughness` narrowed by `glint.scale`.
    ///
    /// The narrowing happens in alpha space (`alpha * scale`), which is exactly
    /// the authored contract, so the glitter sub-lobe's perceptual roughness is
    /// `sqrt(glint_alpha)`.
    pub fn from_roughness(roughness: f32, glint: InterfaceGlint) -> Self {
        let base = glint_alpha_of(roughness);
        Self::new(base, base * glint.scale, glint.density)
    }

    /// Returns whether the mixture names the single-lobe interface exactly.
    pub fn is_glint_free(self) -> bool {
        self.density == 0.0 || self.glint_alpha == self.base_alpha
    }

    /// Perceptual roughness of the base sub-lobe.
    pub fn base_roughness(self) -> f32 {
        self.base_alpha.sqrt()
    }

    /// Perceptual roughness of the glitter sub-lobe.
    pub fn glint_roughness(self) -> f32 {
        self.glint_alpha.sqrt()
    }

    /// Perceptual roughness the sub-lobe `index` of `count` samples.
    pub fn sampled_roughness(self, index: usize, count: usize) -> f32 {
        if self.samples_glint(index, count) {
            self.glint_roughness()
        } else {
            self.base_roughness()
        }
    }

    /// Returns whether lobe `index` of `count` belongs to the glitter sub-lobe.
    ///
    /// The quadrature lobes carry uniform weights, so assigning the lobes whose
    /// midpoint falls below `density` to the glitter sub-lobe represents the
    /// authored fraction to within one lobe, deterministically: the choice is a
    /// pure function of `(index, count, density)` with no random number
    /// generator and no per-pixel state, so it is identical on the CPU and in
    /// the generated shader.
    pub fn samples_glint(self, index: usize, count: usize) -> bool {
        if count == 0 || self.is_glint_free() {
            return false;
        }
        ((index as f32) + 0.5) / (count as f32) < self.density
    }

    /// Mixture normal distribution: `(1 - d) * D_base + d * D_glint`.
    pub fn ndf(self, n_dot_h: f32) -> f32 {
        (1.0 - self.density) * ggx_ndf_alpha(n_dot_h, self.base_alpha)
            + self.density * ggx_ndf_alpha(n_dot_h, self.glint_alpha)
    }

    /// Mixture height-correlated Smith term: `(1 - d) * G_base + d * G_glint`.
    pub fn smith_g2(self, cos_view: f32, cos_light: f32) -> f32 {
        (1.0 - self.density) * smith_g2_alpha(cos_view, cos_light, self.base_alpha)
            + self.density * smith_g2_alpha(cos_view, cos_light, self.glint_alpha)
    }

    /// Lobe weight at the sampled half vector, i.e. the exact `D * G` product
    /// the Fresnel/film term multiplies.
    pub fn lobe_product(self, n_dot_h: f32, cos_view: f32, cos_light: f32) -> f32 {
        (1.0 - self.density)
            * ggx_ndf_alpha(n_dot_h, self.base_alpha)
            * smith_g2_alpha(cos_view, cos_light, self.base_alpha)
            + self.density
                * ggx_ndf_alpha(n_dot_h, self.glint_alpha)
                * smith_g2_alpha(cos_view, cos_light, self.glint_alpha)
    }

    /// Equivalent isotropic roughness of the mixture, `sqrt(alpha_mix)` with
    /// `alpha_mix = (1 - d) * base_alpha + d * glint_alpha`.
    ///
    /// Used by the deliberately isotropic shared integrals (the per-branch
    /// energy split, the internal return factor and the multiple-scattering
    /// gain), exactly like [`InterfaceAnisotropyGgx`]'s equivalent roughness.
    pub fn equivalent_isotropic_roughness(self) -> f32 {
        ((1.0 - self.density) * self.base_alpha + self.density * self.glint_alpha).sqrt()
    }

    /// Tangent-space lobe normal of sub-lobe choice `index` of `count`.
    pub fn lobe_normal(self, index: usize, count: usize) -> [f32; 3] {
        ggx_lobe_normal(self.sampled_roughness(index, count), index, count)
    }
}

/// Interface-level fibre ("cloth sheen") lobe return, in the same
/// `BRDF * cos(light, n)` convention as [`interface_reflection_beam`], so a
/// caller adds it straight onto the mirror response.
///
/// The fibre model is the engine's existing cloth sheen, not a second
/// approximation of one: the Charlie NDF ([`charlie_ndf`]) is the fibre
/// normal distribution, [`charlie_visibility`] is the Estevez-Kulla Charlie
/// Smith term (it already carries the `1 / (4 n.v n.l)` geometry factor), and
/// the fibre weight is the Schlick rim `(1 - n.v)^5` with `F0 = 0` scaled by
/// the authored `weight`. That is exactly the `D * V * F * cos_l` product of
/// [`crate::gi::env_brdf::sheen_clearcoat::sheen_brdf`]; the only difference is
/// that the sheen sits on a layered interface here, so it takes the interface
/// normal and returns the `cos_l`-weighted response the transport accumulates.
///
/// The return is finite and non-negative for every input: a non-positive
/// cosine or `weight` returns zero, the Smith denominator is guarded like the
/// emitted WGSL, and the final value falls back to zero when the product
/// overflows. This is the CPU mirror of `prism_layer_sheen_lobe`.
fn interface_sheen_beam(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    sheen: InterfaceSheen,
) -> f32 {
    let cos_v = dot(view, normal);
    let cos_l = dot(light, normal);
    if !(cos_v > 0.0) || !(cos_l > 0.0) || !(sheen.weight > 0.0) {
        return 0.0;
    }
    let roughness = sheen.roughness;
    let weight = sheen.weight;
    if !roughness.is_finite() || !weight.is_finite() {
        return 0.0;
    }
    // `charlie_visibility` is the engine's existing Estevez-Kulla term: it
    // clamps both cosines to `[1e-4, 1]`, floors the roughness at
    // `MIN_SHEEN_ROUGHNESS` and guards the denominator, so grazing
    // configurations stay finite.
    let visibility = charlie_visibility(cos_v, cos_l, roughness);
    let half = normalize_or(add(view, light), normal);
    let cos_h = dot(half, normal);
    let ndf = charlie_ndf(cos_h, roughness);
    // Schlick Fresnel with `F0 = 0` evaluated at the *fibre half vector*: the
    // fibre term of a cloth sheen. Being a function of the half vector only, it
    // is symmetric in (view, light) — so the lobe stays reciprocal, unlike a
    // rim keyed on the view cosine — and it is pointwise `<= 1`, which is what
    // keeps the hemisphere integral below `weight * E_sheen`.
    let rim = 1.0 - cos_h.clamp(0.0, 1.0);
    let fibre = rim * rim * rim * rim * rim;
    let lobe = weight * fibre * ndf * visibility * cos_l;
    if lobe.is_finite() {
        lobe.max(0.0)
    } else {
        0.0
    }
}

/// Diffuse back-scatter of the layer's medium, in the same `BRDF * cos(light, n)`
/// convention as `interface_reflection_beam`.
///
/// A scattering layer has two outlets for the share that is not elastically
/// transmitted: the forward beam ([`medium_two_flux`]'s `T`, used by
/// [`interface_beam`]) and this lobe (`R`). Without it the collapse's
/// reflectance share has nowhere to go and a scattering medium reads
/// implausibly dark in reflection.
///
/// The lobe is per channel: a medium whose absorption is chromatic reflects a
/// different amount in each channel, and averaging the three used to throw that
/// away. The slab cosine is the geometric mean `sqrt(cos_v * cos_l)` of the two
/// path cosines rather than `cos_v`: the lobe must be symmetric in
/// `(view, light)` (with the `cos_l` of the `BRDF * cos_l` convention divided
/// out), and it still equals the true cosine at normal incidence and whenever
/// `view == light`.
///
/// Fresnel transmission of both interface crossings is folded in as
/// `t_v * t_l` from [`interface_beam`] with no medium inside, so the lobe is
/// bounded: `R <= 1`, `cos_l / PI <= 1 / PI` and `t_v * t_l <= 1` give a
/// response below `1 / PI` in every channel. Non-positive cosines, a
/// non-positive or non-finite scattering coefficient or IOR, and any non-finite
/// product return zero. This is the CPU mirror of
/// `prism_layer_medium_reflection`.
fn interface_medium_reflection_beam(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    eta: f32,
    absorption: [f32; 3],
    scattering: f32,
    thickness: f32,
) -> [f32; 3] {
    let cos_v = dot(view, normal);
    let cos_l = dot(light, normal);
    if !(cos_v > 0.0) || !(cos_l > 0.0) || !(scattering > 0.0) || !scattering.is_finite() {
        return [0.0; 3];
    }
    if !(eta > 0.0) || !eta.is_finite() || !thickness.is_finite() {
        return [0.0; 3];
    }
    let cosine = (cos_v * cos_l).max(0.0).sqrt().max(1.0e-4);
    let (_, reflect) = medium_two_flux(absorption, scattering, thickness, cosine, false);
    // No medium inside either brick: this is the bare Fresnel transmission of
    // the two crossings, and with zero absorption the thickness drops out.
    let t_v = interface_beam(cos_v, eta, [0.0; 3], 0.0, 0.0)[0];
    let t_l = interface_beam(cos_l, eta, [0.0; 3], 0.0, 0.0)[0];
    let scale = (cos_l / core::f32::consts::PI) * t_v * t_l;
    core::array::from_fn(|channel| {
        let lobe = reflect[channel] * scale;
        if lobe.is_finite() {
            lobe.max(0.0)
        } else {
            0.0
        }
    })
}

/// Unpolarized continuous reflection lobe response, per channel because a film
/// makes the Fresnel term chromatic.
fn interface_reflection_beam(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    eta: f32,
    roughness: f32,
    incident_ior: f32,
    film: Option<ThinFilm>,
) -> [f32; 3] {
    interface_reflection_beam_anisotropic(
        normal,
        view,
        light,
        eta,
        roughness,
        InterfaceAnisotropy::ISOTROPIC,
        incident_ior,
        film,
    )
}

/// Continuous reflection lobe response of an interface with anisotropy.
///
/// The isotropic case is delegated to the exact scalar GGX/Smith terms; an
/// anisotropic interface evaluates the anisotropic NDF and the
/// height-correlated anisotropic Smith term in the same tangent frame.
fn interface_reflection_beam_anisotropic(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    eta: f32,
    roughness: f32,
    anisotropy: InterfaceAnisotropy,
    incident_ior: f32,
    film: Option<ThinFilm>,
) -> [f32; 3] {
    interface_reflection_beam_anisotropic_spectrum(
        normal,
        view,
        light,
        eta,
        roughness,
        anisotropy,
        None,
        incident_ior,
        film,
        FilmSpectrum::ThreeChannel,
    )
}

/// [`interface_reflection_beam_anisotropic`] with an explicit film mode.
///
/// `glint` replaces the single microfacet weight `D * G` by the two-scale
/// mixture; see [`InterfaceGlintGgx`] for why that stays energy bounded.
fn interface_reflection_beam_anisotropic_spectrum(
    normal: [f32; 3],
    view: [f32; 3],
    light: [f32; 3],
    eta: f32,
    roughness: f32,
    anisotropy: InterfaceAnisotropy,
    glint: Option<InterfaceGlint>,
    incident_ior: f32,
    film: Option<ThinFilm>,
    spectrum: FilmSpectrum,
) -> [f32; 3] {
    if !(roughness > 0.0) || !(eta > 0.0) {
        return [0.0; 3];
    }
    let cos_light = dot(light, normal);
    let cos_view = dot(view, normal);
    if cos_light <= 0.0 || cos_view <= 0.0 {
        return [0.0; 3];
    }
    let half = normalize_or(add(view, light), normal);
    let n_dot_h = dot(normal, half);
    let v_dot_h = dot(view, half);
    if n_dot_h <= 0.0 || v_dot_h <= 0.0 {
        return [0.0; 3];
    }
    let ci = cos_light.min(1.0).max(1.0e-6);
    let co = cos_view.min(1.0).max(1.0e-6);
    // Isotropic interfaces keep the exact scalar terms they had; an
    // anisotropic interface replaces them with the anisotropic NDF and the
    // height-correlated Smith term of the same tangent frame, so the lobe is
    // elongated along the rotated anisotropy axis while staying reciprocal in
    // the macro normal. Factored as a closure so both glint sub-lobes reuse the
    // *same* half vector and tangent frame.
    let product = |roughness: f32| -> f32 {
        if anisotropy.is_isotropic() {
            ggx_ndf(n_dot_h, roughness) * smith_g2(ci, co, roughness)
        } else {
            let ggx =
                InterfaceAnisotropyGgx::new(roughness, anisotropy.anisotropy, anisotropy.rotation);
            let (tangent, bitangent, unit_normal) = tangent_frame(normal);
            let local = |direction: [f32; 3]| {
                [
                    dot(direction, tangent),
                    dot(direction, bitangent),
                    dot(direction, unit_normal),
                ]
            };
            ggx.ndf(local(half)) * ggx.smith_g2(local(view), local(light))
        }
    };
    // **Energy.** The glint mixture is the convex combination of the two
    // *complete* `D * G` weights, both evaluated at the sampled half vector:
    //
    //     (1 - d) * D_base(h) * G_base(v, l) + d * D_glint(h) * G_glint(v, l)
    //
    // Both sub-lobes are unit-normalised GGX lobes, so the combination is
    // bounded by the larger of the two weights and its white-furnace integral
    // can never exceed the authored single lobe's. Summing two independently
    // normalised lobes instead would double count the quadrature weight and
    // could exceed unit energy. A glint-free interface (or one whose mixture
    // is the identity) evaluates exactly `product(roughness)`, i.e. the old
    // single lobe bit-for-bit.
    let distribution_times_geometry = match glint.filter(|glint| !glint.is_identity()) {
        Some(glint) => {
            let mixture = InterfaceGlintGgx::from_roughness(roughness, glint);
            (1.0 - mixture.density) * product(mixture.base_roughness())
                + mixture.density * product(mixture.glint_roughness())
        }
        None => product(roughness),
    };
    let mut response = [0.0f32; 3];
    match film {
        Some(film) => {
            // Interference replaces the single-interface Fresnel term by the
            // coherent film reflectance, evaluated at the microfacet half
            // vector like the bare Fresnel term it replaces.
            let reflectance =
                spectrum.reflectance(incident_ior, eta * incident_ior, film, v_dot_h);
            let scale = distribution_times_geometry * cos_light / (4.0 * ci * co);
            for channel in 0..3 {
                let value = scale * reflectance[channel];
                response[channel] = if value.is_finite() && value > 0.0 {
                    value
                } else {
                    0.0
                };
            }
        }
        None => {
            let fresnel = fresnel_dielectric(v_dot_h, 1.0, eta);
            let value = distribution_times_geometry * fresnel * cos_light / (4.0 * ci * co);
            if value.is_finite() && value > 0.0 {
                response = [value; 3];
            }
        }
    }
    response
}

fn clamp01(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn clamp_unit3(color: [f32; 3]) -> [f32; 3] {
    [clamp01(color[0]), clamp01(color[1]), clamp01(color[2])]
}

fn finite3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}
fn nonnegative3(value: [f32; 3]) -> bool {
    value.into_iter().all(|v| v.is_finite() && v >= 0.0)
}

fn validate_terminal(terminal: LayeredTerminal) -> Result<(), ()> {
    let s = terminal.surface;
    let colors = [
        s.base_color,
        s.specular_color,
        s.transmission_color,
        s.transmission_scatter,
        s.emissive,
        s.coat_color,
        s.fuzz_color,
        s.subsurface_color,
        s.subsurface_radius_scale,
    ];
    let scalars = [
        s.base_weight,
        s.diffuse_roughness,
        s.metallic,
        s.perceptual_roughness,
        s.specular_weight,
        s.specular_ior,
        s.transmission,
        s.index_of_refraction,
        s.dispersion,
        s.thin_walled,
        s.geometry_opacity,
        s.transmission_scatter_anisotropy,
        s.transmission_dispersion_abbe_number,
        s.coat_darkening,
        s.scatter_anisotropy,
        s.ambient_occlusion,
        s.clearcoat,
        s.clearcoat_roughness,
        s.coat_ior,
        s.coat_roughness_anisotropy,
        s.sheen,
        s.fuzz_roughness,
        s.subsurface,
        s.subsurface_radius,
        s.thickness,
        s.anisotropy,
        s.anisotropy_rotation,
        s.normal_variance,
        s.iridescence,
        s.iridescence_thickness_nm,
        s.iridescence_ior,
        s.glint_weight,
        s.glint_roughness,
        s.glint_density,
        s.glint_bin_half_width,
        s.glint_state,
        s.glint_cell[0],
        s.glint_cell[1],
        s.glint_footprint_area,
    ];
    if colors.into_iter().all(nonnegative3)
        && scalars.into_iter().all(f32::is_finite)
        && [
            s.coat_normal,
            s.coat_tangent,
            terminal.normal,
            terminal.tangent,
        ]
        .into_iter()
        .all(finite3)
        && dot(terminal.normal, terminal.normal) > 1.0e-12
        && dot(terminal.tangent, terminal.tangent) > 1.0e-12
        && terminal
            .beam_transmittance
            .into_iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(&v))
        && (0.0..=1.0).contains(&s.geometry_opacity)
        && s.specular_ior > 0.0
        && s.index_of_refraction > 0.0
    {
        Ok(())
    } else {
        Err(())
    }
}

#[cfg(test)]
mod tests;
