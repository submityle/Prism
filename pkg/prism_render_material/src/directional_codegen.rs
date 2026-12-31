//! Static per-direction lowering of the admitted optical graph.
//!
//! This compiler emits calls to the renderer's shared OpenPBR primitive. It
//! does not contain another BRDF, interpret graph rows on the GPU or reuse a
//! finished single-surface lighting response as a substitute for layer BSDFs.
//! Terminal values here are immutable package inputs; runtime instance slots
//! require their own validated binding layout rather than changing this source.

use crate::{
    directional_parameters::DirectionalInputValue, ClosureSchemaId, ExteriorMedium,
    GpuSurfaceParameters, OpticalCodegenError, OpticalNodeId, OpticalOp, OpticalProgram,
    EXTERIOR_IOR_TOLERANCE,
};
use alloc::{collections::BTreeMap, format, string::String};

mod blend;
pub use blend::blend_openpbr_terminals;
mod coverage;
mod transport;
pub use coverage::{
    compile_bound_directional_coverage_body, compile_directional_optical_coverage_body,
};
pub use transport::exterior_facing_interfaces;

#[cfg(test)]
#[path = "../text/unit/runtime_parameter_blend.rs"]
mod runtime_blend_tests;

/// Independent terminal parameters frozen into a static material package.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalOpticalTerminal {
    pub parameters: GpuSurfaceParameters,
    /// Tangent-space shading frame; transformed by the actual sampled frame.
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    /// Remaining one-way beam transport, excluding the explicit Layer boundary.
    pub beam_transmittance: [f32; 3],
}

/// Geometric coverage of an optical terminal, after texture sampling and
/// parameter-domain interpolation. This does not classify an owning material:
/// ordinary Opaque source alpha remains a payload in the visibility contract.
/// Check operands before multiplication so zero opacity cannot hide bad alpha.
pub fn terminal_geometry_coverage(opacity: f32, alpha: f32) -> Result<f32, OpticalCodegenError> {
    if !opacity.is_finite()
        || !alpha.is_finite()
        || !(0.0..=1.0).contains(&opacity)
        || !(0.0..=1.0).contains(&alpha)
    {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    Ok(opacity * alpha)
}

impl DirectionalOpticalTerminal {
    pub fn new(
        parameters: GpuSurfaceParameters,
        beam_transmittance: [f32; 3],
    ) -> Result<Self, OpticalCodegenError> {
        let terminal = Self {
            parameters,
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance,
        };
        terminal.validate()?;
        Ok(terminal)
    }

    pub(crate) fn validate(&self) -> Result<(), OpticalCodegenError> {
        let words: &[f32] = bytemuck::cast_slice(core::slice::from_ref(&self.parameters));
        let n2: f32 = self.normal.iter().map(|v| v * v).sum();
        let t2: f32 = self.tangent.iter().map(|v| v * v).sum();
        let d: f32 = self
            .normal
            .iter()
            .zip(self.tangent)
            .map(|(a, b)| a * b)
            .sum();
        if !words
            .iter()
            .chain(self.normal.iter())
            .chain(self.tangent.iter())
            .all(|v| v.is_finite())
            || !n2.is_finite()
            || !t2.is_finite()
            || n2 <= 1.0e-12
            || t2 - d * d / n2 <= 1.0e-12
            || !self
                .beam_transmittance
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            || terminal_geometry_coverage(
                self.parameters.geometry_opacity,
                self.parameters.base_color[3],
            )
            .is_err()
            || self.parameters.specular_ior <= 0.0
            || self.parameters.index_of_refraction <= 0.0
            || !matches!(self.parameters.thin_walled, 0.0 | 1.0)
        {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        // The analytic primitive has no table-binding contract for measured BRDFs.
        if self.parameters.measured_weight != 0.0 || self.parameters.glint_weight != 0.0 {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        Ok(())
    }
}

pub trait DirectionalOpticalResolver {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<DirectionalOpticalTerminal>;
    /// Resolve authored fields before lighting. A response-space lerp is invalid.
    fn parameter_blend(
        &self,
        program: &OpticalProgram,
        node: OpticalNodeId,
    ) -> Option<DirectionalOpticalTerminal>;
    /// Explicit runtime interpolation contract for a terminal schema. Unknown
    /// or nonlinear custom schemas must remain unsupported rather than being
    /// mistaken for dense OpenPBR fields.
    fn parameter_blend_schema(
        &self,
        _schema: ClosureSchemaId,
    ) -> Option<DirectionalParameterBlendSchema> {
        None
    }
}

/// Trusted, versioned parameter-domain operations available to static lowering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DirectionalParameterBlendSchema {
    /// Dense OpenPBR fields, linear authored-value interpolation, normalized
    /// common-space frames, and matching discrete thin-wall state internally.
    OpenPbrSurface,
}

impl<F: Fn(ClosureSchemaId, u64) -> Option<DirectionalOpticalTerminal>> DirectionalOpticalResolver
    for F
{
    fn terminal(&self, schema: ClosureSchemaId, hash: u64) -> Option<DirectionalOpticalTerminal> {
        self(schema, hash)
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
    ) -> Option<DirectionalOpticalTerminal> {
        None
    }
}

/// Compile-time lowering options of the directional response body.
///
/// The defaults are the shipping behaviour, so every existing entry point keeps
/// its recorded generated bytes; a caller opts into a spectral film evaluation
/// explicitly. The mode is a compile-time choice because the representative
/// wavelengths and their CIE weights are baked as literal `vec4<f32>` registers
/// instead of being uploaded per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectionalCodegenOptions {
    /// How a filmed interface evaluates its Airy response.
    pub film_spectrum: crate::spectral::FilmSpectrum,
}

/// Emit an optical function body returning a complete directional response.
/// Generated graph work is straight-line; only the bounded analytic-light list
/// is looped. Per-terminal view terms are hoisted out of that loop.
pub fn compile_directional_optical_response_body(
    program: &OpticalProgram,
    resolver: &impl DirectionalOpticalResolver,
) -> Result<String, OpticalCodegenError> {
    compile_directional(program, Some(resolver), None, DirectionalCodegenOptions::default())
}

/// [`compile_directional_optical_response_body`] with explicit compile options.
pub fn compile_directional_optical_response_body_with(
    program: &OpticalProgram,
    resolver: &impl DirectionalOpticalResolver,
    options: DirectionalCodegenOptions,
) -> Result<String, OpticalCodegenError> {
    compile_directional(program, Some(resolver), None, options)
}

/// Runtime parameters use a checked span and a frozen layout. Neither current
/// values nor heap placement are emitted into executable source.
pub fn compile_bound_directional_response_body(
    program: &OpticalProgram,
    layout: &crate::directional_parameters::DirectionalParameterLayout,
) -> Result<String, OpticalCodegenError> {
    if !layout.matches(program) {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    compile_directional(program, None, Some(layout), DirectionalCodegenOptions::default())
}

/// [`compile_bound_directional_response_body`] with explicit compile options.
pub fn compile_bound_directional_response_body_with(
    program: &OpticalProgram,
    layout: &crate::directional_parameters::DirectionalParameterLayout,
    options: DirectionalCodegenOptions,
) -> Result<String, OpticalCodegenError> {
    if !layout.matches(program) {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    compile_directional(program, None, Some(layout), options)
}

fn compile_directional(
    program: &OpticalProgram,
    resolver: Option<&dyn DirectionalOpticalResolver>,
    layout: Option<&crate::directional_parameters::DirectionalParameterLayout>,
    options: DirectionalCodegenOptions,
) -> Result<String, OpticalCodegenError> {
    let indices: BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    let index = |id| {
        indices
            .get(&id)
            .copied()
            .ok_or(OpticalCodegenError::MissingDependency {
                node: program.root(),
                dependency: id,
            })
    };
    let transport =
        crate::directional_transport::DirectionalTransportPlan::compile(program, 64 * 1024)?;
    let kind = BoundProgramKind::Response;
    let mut source = kind.preamble();
    source.push_str(&format!("if(lighting.directional_count>1024u || lighting.punctual_count>1024u || lighting.area_count!=0u || lighting.environment.flags==2u || lighting.environment.flags==3u || any(lighting.diffuse_irradiance!=vec3<f32>(0.0)) || any(lighting.environment_radiance!=vec3<f32>(0.0))) {{return {};}}\nlet layer_geometry_normal = normalize(surface.geometry.normal);\nlet layer_view = normalize(surface.frame.view);\n", kind.invalid_variable()));
    // The exterior medium is program metadata: it never occupies a parameter
    // word and is emitted only when declared, so legacy programs keep their
    // original generated bytes.
    let exterior = program.exterior_medium();
    let exterior_facing = exterior.map(|_| exterior_facing_interfaces(program));
    let exterior_ior = |interface: OpticalNodeId| match (exterior, exterior_facing.as_ref()) {
        (Some(exterior), Some(facing)) if facing.contains(&interface) => Some(exterior.ior()),
        _ => None,
    };
    if let Some(exterior) = exterior {
        transport::emit_exterior_medium(&mut source, exterior);
    }
    if let Some(layout) = layout {
        emit_bound_validation(&mut source, layout, kind);
    }
    for (i, node) in program.nodes().iter().enumerate() {
        if let Some(layout) = layout {
            if let Some(slot) = layout.slots().iter().find(|slot| slot.node == node.id) {
                emit_bound_terminal(&mut source, i, slot, kind);
            } else if matches!(node.op, OpticalOp::SurfaceClosure { .. }) {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
            if let Some(slot) = layout.inputs().iter().find(|slot| slot.node == node.id) {
                // A bound interface reads its ratio at runtime, but its default
                // `eta_a` is the value used when no instance overrides it, so an
                // exterior mismatch there is a source-level error exactly like a
                // constant interface. Runtime overrides are guarded in WGSL and
                // in the CPU evaluator's `prepare_with_inputs`.
                if let (Some(exterior_ior), DirectionalInputValue::Interface { eta_a, .. }) =
                    (exterior_ior(node.id), slot.default)
                {
                    if (eta_a - exterior_ior).abs()
                        > EXTERIOR_IOR_TOLERANCE * exterior_ior.abs().max(1.0e-6)
                    {
                        return Err(OpticalCodegenError::ExteriorMediumMismatch {
                            interface: node.id,
                            eta_a,
                            exterior_ior,
                        });
                    }
                }
                emit_bound_input(
                    &mut source,
                    i,
                    slot,
                    exterior_ior(node.id),
                    program.interface_film(node.id),
                    kind,
                );
                // Scattering is immutable medium metadata rather than a
                // parameter word, so the bound body declares it as a constant
                // exactly like the static path. Only a scattering medium emits
                // the register, so absorption-only bound bodies keep their
                // bytes and every consumer that never reads it is unaffected.
                if let Some(scattering) = program.medium_scattering(node.id) {
                    // Forward delta scaling: the `g` fraction of the collisions
                    // does not redirect the flux, so only the remainder behaves
                    // like the diffusion a two-flux model describes. Baking the
                    // effective coefficient keeps `g` out of the per-pixel
                    // arithmetic and leaves `g == 0` bit-identical.
                    source.push_str(&format!(
                        "let layer_sct{i} = {:?};
",
                        scattering.forward_scattering()
                    ));
                }
                continue;
            }
            if matches!(
                node.op,
                OpticalOp::ScalarConstant { .. }
                    | OpticalOp::CoverageConstant { .. }
                    | OpticalOp::Interface { .. }
                    | OpticalOp::Medium { .. }
            ) {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
        }
        let terminal = if let Some(resolver) = resolver {
            match node.op {
                OpticalOp::SurfaceClosure {
                    schema,
                    content_hash,
                } => Some(resolver.terminal(schema, content_hash).ok_or(
                    OpticalCodegenError::MissingTerminal {
                        node: node.id,
                        schema,
                        content_hash,
                    },
                )?),
                OpticalOp::ParameterBlend { .. } => Some(
                    resolver
                        .parameter_blend(program, node.id)
                        .ok_or(OpticalCodegenError::ParameterBlendUnavailable { node: node.id })?,
                ),
                _ => None,
            }
        } else {
            None
        };
        if let Some(terminal) = terminal {
            terminal.validate()?;
            emit_terminal(&mut source, i, terminal)?;
        }
        match node.op {
            OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value } => {
                source.push_str(&format!("let layer_w{i} = {value:?};\n"))
            }
            OpticalOp::Interface { eta_a, eta_b } => {
                let eta = match exterior_ior(node.id) {
                    Some(exterior_ior) => {
                        // The top interface refracts out of the exterior
                        // medium; its authored `eta_a` must agree with it.
                        if (eta_a - exterior_ior).abs()
                            > EXTERIOR_IOR_TOLERANCE * exterior_ior.abs().max(1.0e-6)
                        {
                            return Err(OpticalCodegenError::ExteriorMediumMismatch {
                                interface: node.id,
                                eta_a,
                                exterior_ior,
                            });
                        }
                        eta_b / exterior_ior
                    }
                    None => eta_b / eta_a,
                };
                source.push_str(&format!("let layer_eta{i} = {:?};\n", eta));
                if let Some(film) = program.interface_film(node.id) {
                    // Absolute incident index of the film (the authored `eta_a`,
                    // which an exterior-facing interface must share with the
                    // declared exterior medium) plus the immutable film
                    // description. The film lives on the incident side, so the
                    // helpers are called with `eta_a` and `eta * eta_a` as
                    // absolute indices; nothing here is a runtime parameter.
                    source.push_str(&format!(
                        "let layer_film_in{i} = {:?}; let layer_film_ior{i} = {:?}; let layer_film_nm{i} = {:?};\n",
                        eta_a,
                        film.ior(),
                        film.thickness_nm()
                    ));
                }
                if program.is_rough_capable(node.id) {
                    let roughness = program.interface_roughness(node.id);
                    if !roughness.is_finite() || !(0.0..=1.0).contains(&roughness) {
                        return Err(OpticalCodegenError::InvalidTerminalPayload);
                    }
                    let variance = program.interface_normal_variance(node.id);
                    if !variance.is_finite() || !(0.0..=1.0).contains(&variance) {
                        return Err(OpticalCodegenError::InvalidTerminalPayload);
                    }
                    source.push_str(&format!("let layer_rough{i} = {roughness:?};\n"));
                    source.push_str(&format!("let layer_var{i} = {variance:?};\n"));
                    source.push_str(&filtered_roughness(i));
                }
            }
            OpticalOp::Medium {
                absorption,
                thickness,
            } => {
                source.push_str(&format!(
                    "let layer_abs{i} = {}; let layer_thickness{i} = {thickness:?};\n",
                    v3(absorption)
                ));
                // The scattering register is emitted only for a scattering
                // medium, so every absorption-only program keeps its exact
                // bytes (and its program hash already excluded the term).
                if let Some(scattering) = program.medium_scattering(node.id) {
                    source.push_str(&format!(
                        "let layer_sct{i} = {:?};\n",
                        scattering.forward_scattering()
                    ));
                }
            }
            OpticalOp::SurfaceClosure { .. } => {}
            OpticalOp::ParameterBlend { a, b, weight } => {
                if layout.is_some() {
                    emit_bound_parameter_blend(
                        &mut source,
                        i,
                        index(a)?,
                        index(b)?,
                        index(weight)?,
                        kind,
                    );
                }
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (index(a)?, index(b)?, index(weight)?);
                source.push_str(&format!("let layer_n{i} = select(select(layer_geometry_normal, layer_n{a}, layer_w{w} == 0.0), layer_n{b}, layer_w{w} == 1.0); let layer_c{i} = mix(layer_c{a},layer_c{b},layer_w{w});\n"));
            }
            OpticalOp::Coverage {
                surface: input,
                mask,
            } => {
                let (a, m) = (index(input)?, index(mask)?);
                source.push_str(&format!(
                    "let layer_n{i}=layer_n{a}; let layer_c{i}=layer_c{a}*layer_w{m};\n"
                ));
            }
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                medium,
            } => {
                let (a, b, _j, _m) = (
                    index(top)?,
                    index(bottom)?,
                    index(interface)?,
                    index(medium)?,
                );
                source.push_str(&format!(
                    "let layer_n{i}=layer_n{a}; let layer_c{i}=layer_c{a}*layer_c{b};\n"
                ));
            }
            OpticalOp::ColorConstant { .. } | OpticalOp::NormalConstant { .. } => {}
        }
        if source.len() > 64 * 1024 {
            return Err(OpticalCodegenError::SourceTooLarge);
        }
    }
    transport::emit_transport_with(&mut source, program, &indices, &transport, options)?;
    let root = index(program.root())?;
    let r = transport.root;
    // Radiance leaving the stack crosses the exterior medium on its way to the
    // camera. The authored thickness is the exterior path length; a zero
    // thickness or a non-absorbing exterior emits no term at all, so the
    // composed response stays byte- and bit-identical to the legacy one.
    let exterior_beam = match exterior {
        Some(exterior) if exterior.has_absorption() => "*layer_ext_beam",
        _ => "",
    };
    source.push_str(&format!("layer_direct+=layer_cd{r}; layer_transmission+=layer_ct{r};\n}}\nlet layer_response=RegisteredResponse(layer_direct{exterior_beam},vec3<f32>(0.0),vec3<f32>(0.0),layer_transmission{exterior_beam},layer_ce{r}{exterior_beam},layer_c{root});\nlet layer_valid=all(layer_direct>=vec3<f32>(0.0)) && all(layer_transmission>=vec3<f32>(0.0)) && all(layer_ce{r}>=vec3<f32>(0.0)) && prism_optical_finite(layer_direct.x+layer_direct.y+layer_direct.z+layer_transmission.x+layer_transmission.y+layer_transmission.z+layer_ce{r}.x+layer_ce{r}.y+layer_ce{r}.z);\nreturn RegisteredOpticalResponse(vec3<f32>(0.0),vec3<f32>(0.0),layer_c{root},layer_valid,layer_response,true);\n"));
    // Compact the whole body, not just the transport tail: the bound terminal
    // payload accounts for most of the generated bytes per layer, and WGSL does
    // not require the spaces around its punctuation.
    source = transport::compact_wgsl(&source);
    if source.len() > 64 * 1024 {
        return Err(OpticalCodegenError::SourceTooLarge);
    }
    Ok(source)
}

fn v3(v: [f32; 3]) -> String {
    format!("vec3<f32>({:?},{:?},{:?})", v[0], v[1], v[2])
}

/// Specular-anti-aliasing lobe widening of one rough-capable interface.
///
/// `layer_fa{i}` is the filtered GGX alpha in the same squared-perceptual
/// roughness units the transport emitter uses everywhere else, and
/// `layer_fr{i}` is the matching perceptual roughness handed to the shared
/// primitive helpers (branch weight, geometry, reflection lobe), which all
/// re-derive their alpha from it.
///
/// The `select` keeps a zero variance bit-exact: `sqrt(r * r)` is not always
/// exactly `r` in `f32`, so the unfiltered roughness is passed through
/// untouched instead of round-tripping through the filtered alpha.
fn filtered_roughness(i: usize) -> String {
    format!(
        "let layer_fa{i} = prism_layer_filtered_alpha_sq(layer_rough{i}, layer_var{i});\n\
         let layer_fr{i} = select(layer_rough{i}, sqrt(clamp(layer_fa{i}, 0.0, 1.0)), layer_var{i} > 0.0);\n"
    )
}

/// A program kind that shares the bound-parameter lowering helpers.
///
/// A rejected instance binding returns a zero-initialised registered value
/// whose `valid` flag is false. The preamble declaration and *every* early
/// `return` are generated from the same table entry, so a program kind cannot
/// return a variable that its own preamble never declared.
///
/// `Response` is also the only kind that runs the transport emitters; those
/// emit `return iv;` directly and are never reachable from `Coverage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundProgramKind {
    /// Light-context response body: consumes the lighting aggregate.
    Response,
    /// Geometry-coverage body: no light context, no beam transport.
    Coverage,
}

impl BoundProgramKind {
    /// The variable an invalid binding returns, as declared by [`Self::preamble`].
    const fn invalid_variable(self) -> &'static str {
        match self {
            Self::Response => "iv",
            Self::Coverage => "layer_invalid",
        }
    }

    /// The registered type of [`Self::invalid_variable`]. Emitted only into the
    /// preamble, but kept beside the name so both halves of the return
    /// contract live in one place.
    const fn invalid_type(self) -> &'static str {
        match self {
            Self::Response => "RegisteredOpticalResponse",
            Self::Coverage => "RegisteredOpticalCoverage",
        }
    }

    /// Body preamble: the invalid value, declared before any validation runs.
    fn preamble(self) -> String {
        format!("var {}: {};\n", self.invalid_variable(), self.invalid_type())
    }
}

fn emit_bound_validation(
    out: &mut String,
    layout: &crate::directional_parameters::DirectionalParameterLayout,
    kind: BoundProgramKind,
) {
    let invalid = kind.invalid_variable();
    out.push_str(&format!(
        "if(!prism_layer_block_matches(custom,{}u,{}u,{}u)) {{return {invalid};}}\n",
        layout.hash() as u32,
        (layout.hash() >> 32) as u32,
        layout.word_count()
    ));
    out.push_str("var lte=custom.header.texture_count;\n");
    for slot in layout.slots() {
        let offset = slot.offset_words + slot.surface_words + 9;
        out.push_str(&format!("let lts{offset}=prism_layer_parameter_word(custom,{offset}u); let ltc{offset}=prism_layer_parameter_word(custom,{}u); if(lts{offset}!=lte || ltc{offset}>32u || lte>128u || ltc{offset}>128u-lte) {{return {invalid};}} lte+=ltc{offset};\n", offset+1));
    }
    out.push_str(&format!("if(lte!=prism_layer_parameter_word(custom,9u)) {{return {invalid};}}\n"));
}

fn emit_bound_input(
    out: &mut String,
    i: usize,
    slot: &crate::directional_parameters::DirectionalInputSlot,
    exterior_ior: Option<f32>,
    film: Option<crate::optical::ThinFilm>,
    kind: BoundProgramKind,
) {
    let invalid = kind.invalid_variable();
    use crate::directional_parameters::DirectionalInputValue;
    let offset = slot.offset_words;
    for lane in 0..4 {
        out.push_str(&format!(
            "let layer_input{i}_{lane}=prism_layer_parameter_word(custom,{}u);\n",
            offset + lane
        ));
    }
    match slot.default {
        DirectionalInputValue::Scalar(_) | DirectionalInputValue::Coverage(_) => {
            out.push_str(&format!("let layer_w{i}=bitcast<f32>(layer_input{i}_0); if(!prism_optical_finite(layer_w{i}) || layer_w{i}<0.0 || layer_w{i}>1.0 || (layer_input{i}_1|layer_input{i}_2|layer_input{i}_3)!=0u) {{return {invalid};}}\n"));
        }
        DirectionalInputValue::Interface { .. } => {
            // When the outer side of this interface is the declared exterior
            // medium, the ratio is derived from that medium (making the
            // authored `eta_a` assumption explicit) and a runtime `eta_a`
            // outside the shared tolerance is a hard validation failure. The
            // `None` branch keeps the legacy relative ratio byte-for-byte.
            let (eta, guard) = match exterior_ior {
                Some(_) => (
                    format!("let layer_eta{i}=layer_eta_b{i}/layer_ext_ior; let layer_eta2_{i}=layer_eta{i}*layer_eta{i}; "),
                    format!(
                        "if(abs(layer_eta_a{i}-layer_ext_ior)>{:?}*max(abs(layer_ext_ior),1.0e-6)) {{return {invalid};}} ",
                        EXTERIOR_IOR_TOLERANCE
                    ),
                ),
                None => (
                    format!("let layer_eta{i}=layer_eta_b{i}/layer_eta_a{i}; let layer_eta2_{i}=layer_eta{i}*layer_eta{i}; "),
                    String::new(),
                ),
            };
            // A filmed interface reads its absolute incident index from the
            // instance (the CPU pass updates `incident_ior` the same way) and
            // keeps the film itself immutable, exactly like the static path.
            let film_reads = match film {
                Some(film) => format!(
                    "let layer_film_in{i}=layer_eta_a{i}; let layer_film_ior{i}={:?}; let layer_film_nm{i}={:?}; ",
                    film.ior(),
                    film.thickness_nm()
                ),
                None => String::new(),
            };
            let reads = format!("let layer_eta_a{i}=bitcast<f32>(layer_input{i}_0); let layer_eta_b{i}=bitcast<f32>(layer_input{i}_1); {film_reads}");
            if slot.rough_capable {
                out.push_str(&format!("{reads}{eta}let layer_rough{i}=bitcast<f32>(layer_input{i}_2); let layer_var{i}=bitcast<f32>(layer_input{i}_3); {guard}if(!prism_optical_finite(layer_eta_a{i}) || !prism_optical_finite(layer_eta_b{i}) || !prism_optical_finite(layer_eta{i}) || !prism_optical_finite(layer_eta2_{i}) || layer_eta_a{i}<1.17549435e-38 || layer_eta_b{i}<1.17549435e-38 || layer_eta2_{i}<1.17549435e-38 || !prism_optical_finite(layer_rough{i}) || layer_rough{i}<0.0 || layer_rough{i}>1.0 || !prism_optical_finite(layer_var{i}) || layer_var{i}<0.0 || layer_var{i}>1.0) {{return {invalid};}}\n{filtered}", filtered = filtered_roughness(i)));
            } else {
                out.push_str(&format!("{reads}{eta}{guard}if(!prism_optical_finite(layer_eta_a{i}) || !prism_optical_finite(layer_eta_b{i}) || !prism_optical_finite(layer_eta{i}) || !prism_optical_finite(layer_eta2_{i}) || layer_eta_a{i}<1.17549435e-38 || layer_eta_b{i}<1.17549435e-38 || layer_eta2_{i}<1.17549435e-38 || (layer_input{i}_2|layer_input{i}_3)!=0u) {{return {invalid};}}\n"));
            }
        }
        DirectionalInputValue::Medium { .. } => {
            out.push_str(&format!("let layer_abs{i}=vec3<f32>(bitcast<f32>(layer_input{i}_0),bitcast<f32>(layer_input{i}_1),bitcast<f32>(layer_input{i}_2)); let layer_thickness{i}=bitcast<f32>(layer_input{i}_3); let layer_depth{i}=layer_abs{i}*layer_thickness{i}; if(!prism_optical_finite(layer_abs{i}.x) || !prism_optical_finite(layer_abs{i}.y) || !prism_optical_finite(layer_abs{i}.z) || !prism_optical_finite(layer_thickness{i}) || !prism_optical_finite(layer_depth{i}.x) || !prism_optical_finite(layer_depth{i}.y) || !prism_optical_finite(layer_depth{i}.z) || any(layer_abs{i}<vec3<f32>(0.0)) || layer_thickness{i}<0.0) {{return {invalid};}}\n"));
        }
    }
}

fn emit_terminal(
    out: &mut String,
    i: usize,
    t: DirectionalOpticalTerminal,
) -> Result<(), OpticalCodegenError> {
    let p = t.parameters;
    let coverage = terminal_geometry_coverage(p.geometry_opacity, p.base_color[3])?;
    out.push_str(&format!("let lnn{i}={}; let ltt{i}={};\nlet layer_n{i}=normalize(surface.frame.tangent*lnn{i}.x+surface.frame.bitangent*lnn{i}.y+surface.frame.normal*lnn{i}.z);\nlet layer_tangent_raw{i}=surface.frame.tangent*ltt{i}.x+surface.frame.bitangent*ltt{i}.y+surface.frame.normal*ltt{i}.z;\nlet ltg{i}=normalize(layer_tangent_raw{i}-layer_n{i}*dot(layer_tangent_raw{i},layer_n{i}));\nlet layer_f{i}=RegisteredFrame(layer_n{i},layer_view,ltg{i},cross(layer_n{i},ltg{i}));\nvar layer_s{i}:RegisteredSurface;\n",v3(t.normal),v3(t.tangent)));
    macro_rules! scalar { ($($name:ident = $value:expr),* $(,)?) => { $(out.push_str(&format!("layer_s{i}.{}={:?};\n",stringify!($name),$value));)* }; }
    macro_rules! color { ($($name:ident = $value:expr),* $(,)?) => { $(out.push_str(&format!("layer_s{i}.{}={};\n",stringify!($name),v3($value)));)* }; }
    let rgb = |v: [f32; 4]| [v[0], v[1], v[2]];
    scalar! {base_weight=p.base_weight,diffuse_roughness=p.base_diffuse_roughness,metallic=p.base_metalness,
    perceptual_roughness=p.specular_roughness,specular_weight=p.specular_weight,specular_ior=p.specular_ior,
    transmission=p.transmission_weight,index_of_refraction=p.index_of_refraction,dispersion=p.transmission_dispersion_scale,
    thin_walled=p.thin_walled,transmission_scatter_anisotropy=p.transmission_scatter_anisotropy,
    transmission_dispersion_abbe_number=p.transmission_dispersion_abbe_number,coat_darkening=p.coat_darkening,
    scatter_anisotropy=p.subsurface_scatter_anisotropy,ambient_occlusion=p.ambient_occlusion,
    clearcoat=p.coat_weight,clearcoat_roughness=p.coat_roughness,coat_ior=p.coat_ior,
    coat_roughness_anisotropy=p.coat_roughness_anisotropy,sheen=p.fuzz_weight,fuzz_roughness=p.fuzz_roughness,
    subsurface=p.subsurface_weight,subsurface_radius=p.subsurface_radius,thickness=p.thickness,
    anisotropy=p.anisotropy,anisotropy_rotation=p.anisotropy_rotation,normal_variance=0.0_f32,
    iridescence=p.thin_film_weight,iridescence_thickness_nm=p.thin_film_thickness*1000.0,
    iridescence_ior=p.thin_film_ior,glint_weight=p.glint_weight,glint_roughness=p.glint_roughness,
    glint_density=p.glint_density,glint_bin_half_width=p.glint_bin_half_width,glint_state=-1.0_f32,glint_footprint_area=0.0_f32}
    color! {base_color=rgb(p.base_color),specular_color=rgb(p.specular_color),transmission_color=rgb(p.transmission_color),
    transmission_scatter=rgb(p.transmission_scatter),coat_color=rgb(p.coat_color),coat_normal=[0.0;3],
    fuzz_color=rgb(p.fuzz_color),subsurface_color=rgb(p.subsurface_color),subsurface_radius_scale=rgb(p.subsurface_radius_scale),
    emissive=rgb(p.emission_color).map(|v|v*p.emission_luminance)}
    out.push_str(&format!("layer_s{i}.coat_tangent=ltg{i}; layer_s{i}.glint_cell=surface.geometry.uv;\nlet layer_beam{i}={}; let layer_o{i}=layer_beam{i}; let layer_e{i}=layer_s{i}.emissive; let layer_c{i}={coverage:?};\n",v3(t.beam_transmittance)));
    Ok(())
}

fn emit_bound_terminal(
    out: &mut String,
    i: usize,
    slot: &crate::directional_parameters::DirectionalParameterSlot,
    kind: BoundProgramKind,
) {
    let invalid = kind.invalid_variable();
    let base = slot.offset_words;
    let count = slot.surface_words;
    let texture_offset = base + count + 9;
    let texture_count = texture_offset + 1;
    let v = |start| {
        format!("vec3<f32>(bitcast<f32>(prism_layer_parameter_word(custom,{}u)),bitcast<f32>(prism_layer_parameter_word(custom,{}u)),bitcast<f32>(prism_layer_parameter_word(custom,{}u)))",base+count+start,base+count+start+1,base+count+start+2)
    };
    out.push_str(&format!("var lw{i}:array<u32,{}>;\nfor(var lwi{i}=0u;lwi{i}<{count}u;lwi{i}+=1u) {{let word=prism_layer_parameter_word(custom,{base}u+lwi{i}); if(!prism_optical_finite(bitcast<f32>(word))) {{return {invalid};}} lw{i}[lwi{i}]=word;}}\nlet lp{i}=prism_layer_decode_surface(lw{i},{}u);\nlet lnn{i}={}; let ltt{i}={}; let layer_beam{i}={};\n",
        crate::SURFACE_MAX_WORDS, crate::directional_parameters::DIRECTIONAL_PARAMETER_LOBES.bits(),v(0),v(3),v(6)));
    out.push_str(&format!("if(!prism_layer_frame_valid(lnn{i},ltt{i},layer_beam{i}) || !prism_layer_terminal_coverage(lp{i}.geometry_opacity,lp{i}.base_color.w).valid || lp{i}.specular_ior<=0.0 || lp{i}.index_of_refraction<=0.0 || (lp{i}.thin_walled!=0.0 && lp{i}.thin_walled!=1.0)) {{return {invalid};}}\nlet lfn{i}=normalize(surface.frame.tangent*lnn{i}.x+surface.frame.bitangent*lnn{i}.y+surface.frame.normal*lnn{i}.z);\nlet ltr{i}=surface.frame.tangent*ltt{i}.x+surface.frame.bitangent*ltt{i}.y+surface.frame.normal*ltt{i}.z;\nlet ltg{i}=normalize(ltr{i}-lfn{i}*dot(ltr{i},lfn{i}));\nlet lbf{i}=RegisteredFrame(lfn{i},layer_view,ltg{i},cross(lfn{i},ltg{i}));\nlet lsm{i}=prism_layer_sample(lp{i},lbf{i},surface.geometry,custom,prism_layer_parameter_word(custom,{texture_offset}u),prism_layer_parameter_word(custom,{texture_count}u)); if(!lsm{i}.valid) {{return {invalid};}} let layer_s{i}=lsm{i}.sample; let layer_f{i}=lsm{i}.frame; let layer_n{i}=layer_f{i}.normal; let layer_values{i}=lsm{i}.parameters;\nlet layer_e{i}=layer_s{i}.emissive; let layer_c{i}=lsm{i}.coverage; let layer_o{i}=layer_beam{i};\n"));
}

fn emit_bound_parameter_blend(
    out: &mut String,
    i: usize,
    a: usize,
    b: usize,
    w: usize,
    kind: BoundProgramKind,
) {
    let invalid = kind.invalid_variable();
    out.push_str(&format!("if(layer_w{w}>0.0 && layer_w{w}<1.0 && layer_values{a}.thin_walled!=layer_values{b}.thin_walled) {{return {invalid};}}\nvar lp{i}=lp{a};\n"));
    for field in crate::SURFACE_FIELDS {
        let name = field.surface_field;
        if name == "thin_walled" {
            out.push_str(&format!("lp{i}.{name}=select(layer_values{a}.{name},layer_values{b}.{name},layer_w{w}==1.0);\n"));
        } else {
            out.push_str(&format!("lp{i}.{name}=layer_values{a}.{name}*(1.0-layer_w{w})+layer_values{b}.{name}*layer_w{w};\n"));
        }
    }
    out.push_str(&format!("let layer_values{i}=prism_layer_registered_parameters(lp{i});\nlet layer_blend_n{i}=mix(layer_n{a},layer_n{b},layer_w{w}); let layer_blend_t{i}=mix(layer_f{a}.tangent,layer_f{b}.tangent,layer_w{w}); let layer_beam{i}=mix(layer_beam{a},layer_beam{b},layer_w{w});\nif(!prism_layer_frame_valid(layer_blend_n{i},layer_blend_t{i},layer_beam{i})) {{return {invalid};}}\nlet layer_n{i}=normalize(layer_blend_n{i}); let layer_bt{i}=normalize(layer_blend_t{i}-layer_n{i}*dot(layer_blend_t{i},layer_n{i})); let layer_f{i}=RegisteredFrame(layer_n{i},layer_view,layer_bt{i},cross(layer_n{i},layer_bt{i}));\nvar layer_s{i}=prism_layer_surface(lp{i},layer_f{i});\nlayer_s{i}.normal_variance=mix(layer_s{a}.normal_variance,layer_s{b}.normal_variance,layer_w{w}); layer_s{i}.coat_tangent=layer_bt{i};\nlet layer_cn_a{i}=select(layer_s{a}.coat_normal,layer_n{a},dot(layer_s{a}.coat_normal,layer_s{a}.coat_normal)<1e-12); let layer_cn_b{i}=select(layer_s{b}.coat_normal,layer_n{b},dot(layer_s{b}.coat_normal,layer_s{b}.coat_normal)<1e-12); let layer_cn{i}=mix(layer_cn_a{i},layer_cn_b{i},layer_w{w}); if(dot(layer_cn{i},layer_cn{i})<1e-12) {{return {invalid};}} layer_s{i}.coat_normal=normalize(layer_cn{i});\nif(layer_w{w}==0.0) {{layer_s{i}=layer_s{a};}} if(layer_w{w}==1.0) {{layer_s{i}=layer_s{b};}}\nlet layer_e{i}=layer_s{i}.emissive; let layer_coverage{i}=prism_layer_terminal_coverage(lp{i}.geometry_opacity,lp{i}.base_color.w); if(!layer_coverage{i}.valid) {{return {invalid};}} let layer_c{i}=layer_coverage{i}.coverage; let layer_o{i}=layer_beam{i};\n"));
}

#[cfg(test)]
mod tests;
