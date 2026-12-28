//! Static lowering for admitted optical programs.
//!
//! The runtime never interprets [`OpticalProgram`] rows.  This module resolves
//! terminal payloads at publication time and emits a bounded, straight-line
//! response function.  A changed terminal payload therefore produces a new
//! executable source and cannot silently reuse an old material program.

use alloc::{collections::BTreeMap, format, string::String, vec::Vec};

use crate::optical::{ClosureSchemaId, OpticalNode, OpticalNodeId, OpticalOp, OpticalProgram};

/// ABI fragment shared by the optical static response functions.
pub const OPTICAL_RESPONSE_ABI: &str = r#"
struct RegisteredOpticalCoverage {
    coverage: f32,
    valid: bool,
}
struct RegisteredLayerSample {
    sample: RegisteredSurface,
    frame: RegisteredFrame,
    coverage: f32,
    valid: bool,
    parameters: RegisteredParameters,
}
struct RegisteredOpticalResponse {
    reflectance: vec3<f32>,
    transmittance: vec3<f32>,
    coverage: f32,
    valid: bool,
    response: RegisteredResponse,
    directional: bool,
}
fn prism_optical_finite(value: f32) -> bool {
    return ((bitcast<u32>(value) >> 23u) & 255u) != 255u;
}
fn prism_layer_terminal_coverage(opacity: f32, alpha: f32) -> RegisteredOpticalCoverage {
    var out: RegisteredOpticalCoverage;
    if !prism_optical_finite(opacity) || !prism_optical_finite(alpha)
        || opacity < 0.0 || opacity > 1.0 || alpha < 0.0 || alpha > 1.0 {
        return out;
    }
    return RegisteredOpticalCoverage(opacity * alpha, true);
}
"#;

/// A terminal transport payload frozen into one static optical program.
///
/// Values are transport fractions, not surface parameters.  The generated
/// response applies them to the existing response channels; this keeps the
/// optical graph independent from the OpenPBR surface ABI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalTerminalPayload {
    /// Fraction returned toward the incident side.
    pub reflectance: [f32; 3],
    /// Fraction returned toward the far side.
    pub transmittance: [f32; 3],
}

impl OpticalTerminalPayload {
    /// Creates a validated terminal payload.
    pub fn new(
        reflectance: [f32; 3],
        transmittance: [f32; 3],
    ) -> Result<Self, OpticalCodegenError> {
        let payload = Self {
            reflectance,
            transmittance,
        };
        payload.validate()?;
        Ok(payload)
    }

    fn validate(self) -> Result<(), OpticalCodegenError> {
        for channel in 0..3 {
            let reflectance = self.reflectance[channel];
            let transmittance = self.transmittance[channel];
            if !reflectance.is_finite()
                || !transmittance.is_finite()
                || reflectance < 0.0
                || transmittance < 0.0
                || reflectance + transmittance > 1.00001
            {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
        }
        Ok(())
    }
}

/// Resolves an authored terminal into the payload that is frozen into the
/// static shader package.
pub trait OpticalTerminalResolver {
    /// Returns the payload for the exact schema/content identity.
    fn resolve_terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<OpticalTerminalPayload>;

    /// Resolves a parameter blend node in its full program context.
    ///
    /// Implementors must evaluate authored parameters in this context and
    /// return a transport payload frozen into the static shader package.
    /// Returning `None` is an explicit fail-closed rejection; there is no
    /// response-space or legacy hook fallback.
    fn resolve_parameter_blend_program(
        &self,
        program: &OpticalProgram,
        node: &OpticalNode,
    ) -> Option<OpticalTerminalPayload>;
}

impl<F> OpticalTerminalResolver for F
where
    F: Fn(ClosureSchemaId, u64) -> Option<OpticalTerminalPayload>,
{
    fn resolve_terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<OpticalTerminalPayload> {
        self(schema, content_hash)
    }

    fn resolve_parameter_blend_program(
        &self,
        _program: &OpticalProgram,
        _node: &OpticalNode,
    ) -> Option<OpticalTerminalPayload> {
        None
    }
}

/// Failure while lowering an optical program into static response source.
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalCodegenError {
    /// A terminal was not present in the immutable resolver snapshot.
    MissingTerminal {
        /// Node containing the terminal.
        node: OpticalNodeId,
        /// Terminal schema identity.
        schema: ClosureSchemaId,
        /// Terminal content identity.
        content_hash: u64,
    },
    /// A terminal payload violated the passive transport contract.
    InvalidTerminalPayload,
    /// A schema-aware parameter evaluator was not available for this blend.
    ParameterBlendUnavailable {
        /// Node containing the parameter blend.
        node: OpticalNodeId,
    },
    /// A graph operation is not expressible by the static response ABI.
    UnsupportedOperation {
        /// Node containing the unsupported operation.
        node: OpticalNodeId,
        /// Stable operation name.
        operation: &'static str,
    },
    /// A dependency was not present in canonical dependency-first order.
    MissingDependency {
        /// Node requesting the dependency.
        node: OpticalNodeId,
        /// Missing dependency identity.
        dependency: OpticalNodeId,
    },
    /// The generated source would exceed the finite package source budget.
    SourceTooLarge,
    /// The outermost interface does not sit in the declared exterior medium.
    ///
    /// The real-time evaluators derive the top interface ratio from the
    /// exterior IOR, so a mismatched authored `eta_a` is a hard error rather
    /// than a silently different ratio.
    ExteriorMediumMismatch {
        /// Interface node whose outside medium disagrees with the exterior.
        interface: OpticalNodeId,
        /// Authored index of refraction outside the interface.
        eta_a: f32,
        /// Declared exterior medium index of refraction.
        exterior_ior: f32,
    },
}

// `ExteriorMediumMismatch` carries floats, so `Eq` cannot be derived. Both
// payloads are validated finite positive values (interface construction and
// `ExteriorMedium::validate` reject NaN and infinity), so float equality is a
// genuine equivalence relation on the reachable subset and `Eq` is sound.
impl Eq for OpticalCodegenError {}

impl core::fmt::Display for OpticalCodegenError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingTerminal {
                node,
                schema,
                content_hash,
            } => write!(
                formatter,
                "optical node {} terminal schema {} content {} is unresolved",
                node.get(),
                schema.get(),
                content_hash
            ),
            Self::InvalidTerminalPayload => formatter.write_str("invalid passive terminal payload"),
            Self::ParameterBlendUnavailable { node } => write!(
                formatter,
                "optical node {} has no schema-aware ParameterBlend evaluator",
                node.get(),
            ),
            Self::UnsupportedOperation { node, operation } => {
                write!(
                    formatter,
                    "optical node {} uses unsupported {}",
                    node.get(),
                    operation
                )
            }
            Self::MissingDependency { node, dependency } => write!(
                formatter,
                "optical node {} is missing dependency {}",
                node.get(),
                dependency.get()
            ),
            Self::SourceTooLarge => {
                formatter.write_str("generated optical response source is too large")
            }
            Self::ExteriorMediumMismatch {
                interface,
                eta_a,
                exterior_ior,
            } => write!(
                formatter,
                "interface {} eta_a {} does not match the declared exterior IOR {}",
                interface.get(),
                eta_a,
                exterior_ior
            ),
        }
    }
}

impl core::error::Error for OpticalCodegenError {}

/// Lowers one admitted optical program into a function body compatible with
/// the registered response ABI.
pub fn compile_optical_response_body<R: OpticalTerminalResolver>(
    program: &OpticalProgram,
    resolver: &R,
) -> Result<String, OpticalCodegenError> {
    let mut codegen = Codegen {
        program,
        resolver,
        lines: Vec::new(),
        indices: program
            .nodes()
            .iter()
            .enumerate()
            .map(|(index, node)| (node.id, index))
            .collect(),
    };
    codegen.emit_program()?;
    let body = codegen.finish()?;
    if body.len() > 64 * 1024 {
        return Err(OpticalCodegenError::SourceTooLarge);
    }
    Ok(body)
}

/// Emits geometry coverage for a static transport graph. Terminal transport
/// fractions never become geometric alpha; only explicit Coverage/Mix/Layer
/// topology contributes. The entry has no access to a lighting context.
pub fn compile_optical_coverage_body<R: OpticalTerminalResolver>(
    program: &OpticalProgram,
    resolver: &R,
) -> Result<String, OpticalCodegenError> {
    let indices: BTreeMap<_, _> = program.nodes().iter().enumerate()
        .map(|(i, node)| (node.id, i)).collect();
    let index = |dependency| indices.get(&dependency).copied().ok_or(
        OpticalCodegenError::MissingDependency { node: program.root(), dependency }
    );
    let mut out = String::new();
    for (i, node) in program.nodes().iter().enumerate() {
        match node.op {
            OpticalOp::SurfaceClosure { schema, content_hash } => {
                resolver.resolve_terminal(schema, content_hash).ok_or(
                    OpticalCodegenError::MissingTerminal { node: node.id, schema, content_hash }
                )?.validate()?;
                out.push_str(&format!("let coverage_c{i}=1.0;\n"));
            }
            OpticalOp::ParameterBlend { .. } => {
                resolver.resolve_parameter_blend_program(program, node).ok_or(
                    OpticalCodegenError::ParameterBlendUnavailable { node: node.id }
                )?.validate()?;
                out.push_str(&format!("let coverage_c{i}=1.0;\n"));
            }
            OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value } => {
                out.push_str(&format!("let coverage_w{i}={};\n", literal(value)?));
            }
            OpticalOp::Coverage { surface, mask } => {
                let (a, w) = (index(surface)?, index(mask)?);
                out.push_str(&format!("let coverage_c{i}=coverage_c{a}*coverage_w{w};\n"));
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (index(a)?, index(b)?, index(weight)?);
                out.push_str(&format!("let coverage_c{i}=mix(coverage_c{a},coverage_c{b},coverage_w{w});\n"));
            }
            OpticalOp::Layer { top, bottom, .. } => {
                let (a, b) = (index(top)?, index(bottom)?);
                out.push_str(&format!("let coverage_c{i}=coverage_c{a}*coverage_c{b};\n"));
            }
            OpticalOp::Interface { .. }
            | OpticalOp::Medium { .. }
            | OpticalOp::ColorConstant { .. }
            | OpticalOp::NormalConstant { .. } => {}
        }
    }
    let root = index(program.root())?;
    out.push_str(&format!("return RegisteredOpticalCoverage(coverage_c{root},true);\n"));
    if out.len() > 64 * 1024 { return Err(OpticalCodegenError::SourceTooLarge); }
    Ok(out)
}

/// Emits one named optical function for the runtime linker.
#[must_use]
pub fn optical_response_function(index: u32, body: &str) -> String {
    format!(
        "fn prism_native_optical_p{index}(surface: RegisteredSurfaceData, lighting: RegisteredLightingContext, view: RegisteredView, custom: RegisteredCustomData) -> RegisteredOpticalResponse {{\n{body}\n}}\n"
    )
}

struct Codegen<'a, R> {
    program: &'a OpticalProgram,
    resolver: &'a R,
    lines: Vec<String>,
    indices: BTreeMap<OpticalNodeId, usize>,
}

impl<R: OpticalTerminalResolver> Codegen<'_, R> {
    fn emit_program(&mut self) -> Result<(), OpticalCodegenError> {
        self.lines.push(
            "let optical_cos_i = clamp(abs(dot(surface.frame.normal, surface.frame.view)), 0.000001, 1.0);"
                .into(),
        );
        for node in self.program.nodes() {
            self.emit_node(node)?;
        }
        let root = self.value_name(self.program.root(), "r")?;
        let root_t = self.value_name(self.program.root(), "t")?;
        let root_c = self.value_name(self.program.root(), "c")?;
        self.lines.push(format!(
            "var optical_result = RegisteredOpticalResponse({root}, {root_t}, clamp({root_c}, 0.0, 1.0), true, RegisteredResponse(), false);"
        ));
        self.lines.push(
            "optical_result.valid = all(optical_result.reflectance >= vec3<f32>(0.0)) && all(optical_result.transmittance >= vec3<f32>(0.0)) && all(optical_result.reflectance + optical_result.transmittance <= vec3<f32>(1.00001)) && prism_optical_finite(optical_result.coverage);"
                .into(),
        );
        self.lines.push("return optical_result;".into());
        Ok(())
    }

    fn finish(&self) -> Result<String, OpticalCodegenError> {
        Ok(self.lines.join("\n"))
    }

    fn emit_node(&mut self, node: &crate::optical::OpticalNode) -> Result<(), OpticalCodegenError> {
        let id = self.code_index(node.id)?;
        match &node.op {
            OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value } => {
                self.lines
                    .push(format!("let optical_v{id} = {};", literal(*value)?));
                if matches!(&node.op, OpticalOp::CoverageConstant { .. }) {
                    self.lines.push(format!(
                        "let optical_c{id} = clamp(optical_v{id}, 0.0, 1.0);"
                    ));
                }
            }
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            } => {
                let payload = self
                    .resolver
                    .resolve_terminal(*schema, *content_hash)
                    .ok_or(OpticalCodegenError::MissingTerminal {
                        node: node.id,
                        schema: *schema,
                        content_hash: *content_hash,
                    })?;
                payload.validate()?;
                self.emit_payload(id, payload)?;
            }
            OpticalOp::ColorConstant { value } => {
                self.lines.push(format!(
                    "let optical_color{id} = {};",
                    vec3_literal(*value)?
                ));
            }
            OpticalOp::NormalConstant { value } => {
                self.lines.push(format!(
                    "let optical_normal{id} = {};",
                    vec3_literal(*value)?
                ));
            }
            OpticalOp::Mix { a, b, weight } => {
                let a_r = self.value_name(*a, "r")?;
                let a_t = self.value_name(*a, "t")?;
                let a_c = self.value_name(*a, "c")?;
                let b_r = self.value_name(*b, "r")?;
                let b_t = self.value_name(*b, "t")?;
                let b_c = self.value_name(*b, "c")?;
                let weight = self.scalar_name(*weight)?;
                self.lines.push(format!(
                    "let optical_r{id} = clamp(mix({a_r}, {b_r}, {weight}), vec3<f32>(0.0), vec3<f32>(1.0)); let optical_t{id} = clamp(mix({a_t}, {b_t}, {weight}), vec3<f32>(0.0), vec3<f32>(1.0)); let optical_c{id} = clamp(mix({a_c}, {b_c}, {weight}), 0.0, 1.0);"
                ));
            }
            OpticalOp::Coverage { surface, mask } => {
                let surface_r = self.value_name(*surface, "r")?;
                let surface_t = self.value_name(*surface, "t")?;
                let surface_c = self.value_name(*surface, "c")?;
                let mask = self.scalar_name(*mask)?;
                self.lines.push(format!(
                    "let optical_r{id} = {surface_r}; let optical_t{id} = {surface_t}; let optical_c{id} = clamp({surface_c} * {mask}, 0.0, 1.0);"
                ));
            }
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                medium,
            } => {
                let interface_eta_a = self.interface_name(*interface, "a")?;
                let interface_eta_b = self.interface_name(*interface, "b")?;
                let medium_absorption = self.medium_name(*medium, "a")?;
                let medium_thickness = self.medium_name(*medium, "t")?;
                let top_r = self.value_name(*top, "r")?;
                let top_t = self.value_name(*top, "t")?;
                let top_c = self.value_name(*top, "c")?;
                let bottom_r = self.value_name(*bottom, "r")?;
                let bottom_t = self.value_name(*bottom, "t")?;
                let bottom_c = self.value_name(*bottom, "c")?;
                self.lines.push(format!(
                    "let optical_sin2_t{id} = (1.0 - optical_cos_i * optical_cos_i) * {interface_eta_a} * {interface_eta_a} / max({interface_eta_b} * {interface_eta_b}, 0.000001); let optical_tir{id} = optical_sin2_t{id} >= 1.0; let optical_cos_t{id} = sqrt(max(1.0 - optical_sin2_t{id}, 0.0));"
                ));
                self.lines.push(format!(
                    "let optical_front_rs{id} = ({interface_eta_a} * optical_cos_i - {interface_eta_b} * optical_cos_t{id}) / max({interface_eta_a} * optical_cos_i + {interface_eta_b} * optical_cos_t{id}, 0.000001); let optical_front_rp{id} = ({interface_eta_b} * optical_cos_i - {interface_eta_a} * optical_cos_t{id}) / max({interface_eta_b} * optical_cos_i + {interface_eta_a} * optical_cos_t{id}, 0.000001); let optical_front_f{id} = select(0.5 * (optical_front_rs{id} * optical_front_rs{id} + optical_front_rp{id} * optical_front_rp{id}), 1.0, optical_tir{id});"
                ));
                self.lines.push(format!(
                    "let optical_back_rs{id} = ({interface_eta_b} * optical_cos_t{id} - {interface_eta_a} * optical_cos_i) / max({interface_eta_b} * optical_cos_t{id} + {interface_eta_a} * optical_cos_i, 0.000001); let optical_back_rp{id} = ({interface_eta_a} * optical_cos_t{id} - {interface_eta_b} * optical_cos_i) / max({interface_eta_a} * optical_cos_t{id} + {interface_eta_b} * optical_cos_i, 0.000001); let optical_back_f{id} = select(0.5 * (optical_back_rs{id} * optical_back_rs{id} + optical_back_rp{id} * optical_back_rp{id}), 1.0, optical_tir{id});"
                ));
                self.lines.push(format!(
                    "let optical_distance{id} = {medium_thickness} / max(optical_cos_t{id}, 0.000001); let optical_attenuation{id} = select(exp(-{medium_absorption} * optical_distance{id}), vec3<f32>(0.0), optical_tir{id}); let optical_round_trip{id} = optical_front_f{id} * optical_back_f{id}; let optical_interface_den{id} = max(vec3<f32>(1.0) - optical_round_trip{id} * optical_attenuation{id} * optical_attenuation{id}, vec3<f32>(0.000001)); let optical_interface_r{id} = clamp(vec3<f32>(optical_front_f{id}) + vec3<f32>((1.0 - optical_front_f{id}) * (1.0 - optical_front_f{id}) * optical_back_f{id}) * optical_attenuation{id} * optical_attenuation{id} / optical_interface_den{id}, vec3<f32>(0.0), vec3<f32>(1.0)); let optical_interface_t{id} = clamp(vec3<f32>((1.0 - optical_front_f{id}) * (1.0 - optical_back_f{id})) * optical_attenuation{id} / optical_interface_den{id}, vec3<f32>(0.0), vec3<f32>(1.0));"
                ));
                self.lines.push(format!(
                    "let optical_inner_den{id} = max(vec3<f32>(1.0) - optical_interface_r{id} * {bottom_r}, vec3<f32>(0.000001)); let optical_inner_r{id} = clamp(optical_interface_r{id} + optical_interface_t{id} * optical_interface_t{id} * {bottom_r} / optical_inner_den{id}, vec3<f32>(0.0), vec3<f32>(1.0)); let optical_inner_t{id} = clamp(optical_interface_t{id} * {bottom_t} / optical_inner_den{id}, vec3<f32>(0.0), vec3<f32>(1.0)); let optical_r{id} = clamp({top_r} + {top_t} * {top_t} * optical_inner_r{id} / max(vec3<f32>(1.0) - {top_r} * optical_inner_r{id}, vec3<f32>(0.000001)), vec3<f32>(0.0), vec3<f32>(1.0)); let optical_t{id} = clamp({top_t} * optical_inner_t{id} / max(vec3<f32>(1.0) - {top_r} * optical_inner_r{id}, vec3<f32>(0.000001)), vec3<f32>(0.0), vec3<f32>(1.0)); let optical_c{id} = clamp({top_c} * {bottom_c}, 0.0, 1.0);"
                ));
            }
            OpticalOp::Interface { eta_a, eta_b } => {
                self.lines.push(format!(
                    "let optical_i{id}_a = {}; let optical_i{id}_b = {};",
                    literal(*eta_a)?,
                    literal(*eta_b)?,
                ));
            }
            OpticalOp::Medium {
                absorption,
                thickness,
            } => {
                self.lines.push(format!(
                    "let optical_m{id}_a = {}; let optical_m{id}_t = {};",
                    vec3_literal(*absorption)?,
                    literal(*thickness)?,
                ));
            }
            OpticalOp::ParameterBlend { .. } => {
                let payload = self
                    .resolver
                    .resolve_parameter_blend_program(self.program, node)
                    .ok_or(OpticalCodegenError::ParameterBlendUnavailable { node: node.id })?;
                payload.validate()?;
                self.emit_payload(id, payload)?;
            }
        }
        Ok(())
    }

    fn emit_payload(
        &mut self,
        id: usize,
        payload: OpticalTerminalPayload,
    ) -> Result<(), OpticalCodegenError> {
        self.lines.push(format!(
            "let optical_r{id} = {}; let optical_t{id} = {}; let optical_c{id} = 1.0;",
            vec3_literal(payload.reflectance)?,
            vec3_literal(payload.transmittance)?,
        ));
        Ok(())
    }

    fn scalar_name(&self, id: OpticalNodeId) -> Result<String, OpticalCodegenError> {
        let node = self.node(id)?;
        match node.op {
            OpticalOp::ScalarConstant { .. } | OpticalOp::CoverageConstant { .. } => {
                Ok(format!("optical_v{}", self.code_index(id)?))
            }
            _ => Err(OpticalCodegenError::UnsupportedOperation {
                node: id,
                operation: "non-scalar dependency",
            }),
        }
    }

    fn interface_name(&self, id: OpticalNodeId, side: &str) -> Result<String, OpticalCodegenError> {
        let node = self.node(id)?;
        if !matches!(node.op, OpticalOp::Interface { .. }) {
            return Err(OpticalCodegenError::UnsupportedOperation {
                node: id,
                operation: "non-interface dependency",
            });
        }
        Ok(format!("optical_i{}_{}", self.code_index(id)?, side))
    }

    fn medium_name(&self, id: OpticalNodeId, side: &str) -> Result<String, OpticalCodegenError> {
        let node = self.node(id)?;
        if !matches!(node.op, OpticalOp::Medium { .. }) {
            return Err(OpticalCodegenError::UnsupportedOperation {
                node: id,
                operation: "non-medium dependency",
            });
        }
        Ok(format!("optical_m{}_{}", self.code_index(id)?, side))
    }

    fn value_name(&self, id: OpticalNodeId, value: &str) -> Result<String, OpticalCodegenError> {
        let node = self.node(id)?;
        if !matches!(
            &node.op,
            OpticalOp::SurfaceClosure { .. }
                | OpticalOp::ParameterBlend { .. }
                | OpticalOp::Mix { .. }
                | OpticalOp::Layer { .. }
                | OpticalOp::Coverage { .. }
        ) {
            return Err(OpticalCodegenError::UnsupportedOperation {
                node: id,
                operation: "non-surface dependency",
            });
        }
        Ok(format!("optical_{value}{}", self.code_index(id)?))
    }

    fn code_index(&self, id: OpticalNodeId) -> Result<usize, OpticalCodegenError> {
        self.indices
            .get(&id)
            .copied()
            .ok_or(OpticalCodegenError::MissingDependency {
                node: self.program.root(),
                dependency: id,
            })
    }

    fn node(&self, id: OpticalNodeId) -> Result<&crate::optical::OpticalNode, OpticalCodegenError> {
        self.indices
            .get(&id)
            .and_then(|index| self.program.nodes().get(*index))
            .ok_or(OpticalCodegenError::MissingDependency {
                node: self.program.root(),
                dependency: id,
            })
    }
}

fn terminal_identity(
    program: &OpticalProgram,
    id: OpticalNodeId,
) -> Option<(ClosureSchemaId, u64)> {
    match program.nodes().iter().find(|node| node.id == id)?.op {
        OpticalOp::SurfaceClosure {
            schema,
            content_hash,
        } => Some((schema, content_hash)),
        _ => None,
    }
}

fn literal(value: f32) -> Result<String, OpticalCodegenError> {
    if !value.is_finite() {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    // Rust's shortest round-trip form preserves every finite f32, including
    // sub-nanometre coefficients; a fixed decimal precision silently zeroed
    // small absorption/thickness values and merged distinct executable keys.
    Ok(format!("{value:?}"))
}

fn vec3_literal(value: [f32; 3]) -> Result<String, OpticalCodegenError> {
    Ok(format!(
        "vec3<f32>({}, {}, {})",
        literal(value[0])?,
        literal(value[1])?,
        literal(value[2])?
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical::{OpticalGraphBuilder, OpticalProgram};

    fn fixture() -> OpticalProgram {
        let mut builder = OpticalGraphBuilder::new();
        let top = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 11)
            .unwrap();
        let bottom = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 22)
            .unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.2, 0.3, 0.4], 0.1).unwrap();
        let layer = builder.layer(top, bottom, interface, medium).unwrap();
        let mask = builder.coverage_mask(0.75).unwrap();
        let root = builder.coverage(layer, mask).unwrap();
        builder.finish(root, Default::default()).unwrap()
    }

    fn resolver(schema: ClosureSchemaId, content_hash: u64) -> Option<OpticalTerminalPayload> {
        if schema != ClosureSchemaId::new(7) {
            return None;
        }
        match content_hash {
            11 => OpticalTerminalPayload::new([0.2, 0.2, 0.2], [0.7, 0.7, 0.7]).ok(),
            22 => OpticalTerminalPayload::new([0.1, 0.1, 0.1], [0.8, 0.8, 0.8]).ok(),
            _ => None,
        }
    }

    struct ParameterResolver;

    impl OpticalTerminalResolver for ParameterResolver {
        fn resolve_terminal(
            &self,
            schema: ClosureSchemaId,
            content_hash: u64,
        ) -> Option<OpticalTerminalPayload> {
            resolver(schema, content_hash)
        }

        fn resolve_parameter_blend_program(
            &self,
            program: &OpticalProgram,
            node: &OpticalNode,
        ) -> Option<OpticalTerminalPayload> {
            let OpticalOp::ParameterBlend { a, b, weight } = node.op else {
                return None;
            };
            let (schema, a_content_hash) = terminal_identity(program, a)?;
            let (b_schema, b_content_hash) = terminal_identity(program, b)?;
            if schema != b_schema {
                return None;
            }
            let weight = program
                .nodes()
                .iter()
                .find(|candidate| candidate.id == weight)
                .and_then(|candidate| match candidate.op {
                    OpticalOp::ScalarConstant { value } => Some(value),
                    _ => None,
                })?;
            let a = resolver(schema, a_content_hash)?;
            let b = resolver(schema, b_content_hash)?;
            // This fixture stands in for a schema evaluator: the blend is
            // resolved before codegen, never emitted as response mixing.
            let reflectance = core::array::from_fn(|channel| {
                a.reflectance[channel] * (1.0 - weight) + b.reflectance[channel] * weight
            });
            let transmittance = core::array::from_fn(|channel| {
                a.transmittance[channel] * (1.0 - weight) + b.transmittance[channel] * weight
            });
            OpticalTerminalPayload::new(reflectance, transmittance).ok()
        }
    }

    #[test]
    fn lowers_layered_program_to_straight_line_source() {
        let source = compile_optical_response_body(&fixture(), &resolver).unwrap();
        assert!(source.contains("optical_interface_r"));
        assert!(source.contains("optical_result"));
        assert!(!source.contains("arrayLength"));
        assert!(!source.contains("loop"));

        let module = naga::front::wgsl::parse_str(&format!(
            "{}{}{}",
            crate::response_source::RESPONSE_FUNCTION_ABI,
            OPTICAL_RESPONSE_ABI,
            optical_response_function(0, &source),
        ))
        .expect("static optical response must parse as WGSL");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("static optical response must validate as WGSL");
    }

    #[test]
    fn missing_terminal_and_parameter_blend_fail_closed() {
        let mut builder = OpticalGraphBuilder::new();
        let terminal = builder
            .surface_with_content_hash(ClosureSchemaId::new(8), 99)
            .unwrap();
        let missing = builder.finish(terminal, Default::default()).unwrap();
        assert!(matches!(
            compile_optical_response_body(&missing, &resolver),
            Err(OpticalCodegenError::MissingTerminal { .. })
        ));

        let mut builder = OpticalGraphBuilder::new();
        let a = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 11)
            .unwrap();
        let b = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 22)
            .unwrap();
        let weight = builder.scalar(0.5).unwrap();
        let blend = builder.parameter_blend(a, b, weight).unwrap();
        let program = builder.finish(blend, Default::default()).unwrap();
        assert!(matches!(
            compile_optical_response_body(&program, &resolver),
            Err(OpticalCodegenError::ParameterBlendUnavailable { .. })
        ));
    }

    #[test]
    fn schema_aware_parameter_blend_is_lowered_before_response_codegen() {
        let mut builder = OpticalGraphBuilder::new();
        let a = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 11)
            .unwrap();
        let b = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 22)
            .unwrap();
        let weight = builder.scalar(0.5).unwrap();
        let blend = builder.parameter_blend(a, b, weight).unwrap();
        let program = builder.finish(blend, Default::default()).unwrap();

        let source = compile_optical_response_body(&program, &ParameterResolver).unwrap();
        assert!(source.contains("optical_r3"));
        assert!(!source.contains("mix("));
        let module = naga::front::wgsl::parse_str(&format!(
            "{}{}{}",
            crate::response_source::RESPONSE_FUNCTION_ABI,
            OPTICAL_RESPONSE_ABI,
            optical_response_function(0, &source),
        ))
        .expect("parameter-blended source must parse as WGSL");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("parameter-blended source must validate as WGSL");
    }

    #[test]
    fn shader_identifiers_follow_canonical_order_instead_of_author_node_ids() {
        use crate::optical::{OpticalGraph, OpticalNode};
        let original = fixture();
        let renamed: Vec<_> = original
            .nodes()
            .iter()
            .map(|node| {
                let remap = |id: OpticalNodeId| OpticalNodeId::new(id.get() + 100_000);
                let op = match node.op.clone() {
                    OpticalOp::Coverage { surface, mask } => OpticalOp::Coverage {
                        surface: remap(surface),
                        mask: remap(mask),
                    },
                    OpticalOp::Mix { a, b, weight } => OpticalOp::Mix {
                        a: remap(a),
                        b: remap(b),
                        weight: remap(weight),
                    },
                    OpticalOp::ParameterBlend { a, b, weight } => OpticalOp::ParameterBlend {
                        a: remap(a),
                        b: remap(b),
                        weight: remap(weight),
                    },
                    OpticalOp::Layer {
                        top,
                        bottom,
                        interface,
                        medium,
                    } => OpticalOp::Layer {
                        top: remap(top),
                        bottom: remap(bottom),
                        interface: remap(interface),
                        medium: remap(medium),
                    },
                    op => op,
                };
                OpticalNode::new(remap(node.id), op)
            })
            .collect();
        let renamed =
            OpticalGraph::new(renamed, OpticalNodeId::new(original.root().get() + 100_000))
                .unwrap()
                .admit(Default::default())
                .unwrap();
        assert_eq!(original.hash(), renamed.hash());
        assert_eq!(
            compile_optical_response_body(&original, &resolver).unwrap(),
            compile_optical_response_body(&renamed, &resolver).unwrap()
        );
    }

    #[test]
    fn literal_round_trips_small_coefficients_and_validates_in_wgsl() {
        for value in [1.0e-20_f32, 4.2e-10, 0.12345679, f32::MAX, -0.0] {
            let source = literal(value).unwrap();
            assert_eq!(source.parse::<f32>().unwrap().to_bits(), value.to_bits());
            let shader = format!("fn coefficient() -> f32 {{ return {source}; }}");
            let module = naga::front::wgsl::parse_str(&shader).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }
}
