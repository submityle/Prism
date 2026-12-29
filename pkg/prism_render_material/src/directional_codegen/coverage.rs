//! A separate geometry-coverage entry from the same admitted topology and
//! terminal contracts. No light context, BRDF preparation or optical beam is
//! evaluated. Resource validation still precedes a zero-coverage result.

use super::*;

pub fn compile_directional_optical_coverage_body(
    program: &OpticalProgram,
    resolver: &impl DirectionalOpticalResolver,
) -> Result<String, OpticalCodegenError> {
    compile_coverage(program, Some(resolver), None)
}

pub fn compile_bound_directional_coverage_body(
    program: &OpticalProgram,
    layout: &crate::directional_parameters::DirectionalParameterLayout,
) -> Result<String, OpticalCodegenError> {
    if !layout.matches(program) {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    compile_coverage(program, None, Some(layout))
}

fn compile_coverage(
    program: &OpticalProgram,
    resolver: Option<&dyn DirectionalOpticalResolver>,
    layout: Option<&crate::directional_parameters::DirectionalParameterLayout>,
) -> Result<String, OpticalCodegenError> {
    let indices: BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let index = |node| {
        indices
            .get(&node)
            .copied()
            .ok_or(OpticalCodegenError::MissingDependency {
                node: program.root(),
                dependency: node,
            })
    };
    // Coverage returns a registered *coverage* value on a rejected binding, so
    // its early returns and its preamble both come from the shared program-kind
    // table instead of repeating a response-only variable name.
    let kind = BoundProgramKind::Coverage;
    let mut out = kind.preamble();
    out.push_str("let layer_view=normalize(surface.frame.view);\n");
    if let Some(layout) = layout {
        emit_bound_validation(&mut out, layout, kind);
    }
    for (i, node) in program.nodes().iter().enumerate() {
        if let Some(layout) = layout {
            if let Some(slot) = layout.slots().iter().find(|slot| slot.node == node.id) {
                emit_bound_terminal(&mut out, i, slot, kind);
            } else if matches!(node.op, OpticalOp::SurfaceClosure { .. }) {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
            if let Some(slot) = layout.inputs().iter().find(|slot| slot.node == node.id) {
                // Coverage never transports a beam, so the film registers are
                // not read here and the coverage body stays byte-identical.
                emit_bound_input(&mut out, i, slot, None, None, kind);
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
        if let Some(resolver) = resolver {
            let terminal = match node.op {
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
            };
            if let Some(terminal) = terminal {
                terminal.validate()?;
                emit_terminal(&mut out, i, terminal)?;
            }
        }
        match node.op {
            OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value } => {
                out.push_str(&format!("let layer_w{i}={value:?};\n"));
            }
            OpticalOp::ParameterBlend { a, b, weight } if layout.is_some() => {
                emit_bound_parameter_blend(&mut out, i, index(a)?, index(b)?, index(weight)?, kind);
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (index(a)?, index(b)?, index(weight)?);
                out.push_str(&format!(
                    "let layer_c{i}=mix(layer_c{a},layer_c{b},layer_w{w});\n"
                ));
            }
            OpticalOp::Coverage { surface, mask } => {
                let (a, w) = (index(surface)?, index(mask)?);
                out.push_str(&format!("let layer_c{i}=layer_c{a}*layer_w{w};\n"));
            }
            OpticalOp::Layer { top, bottom, .. } => {
                let (a, b) = (index(top)?, index(bottom)?);
                out.push_str(&format!("let layer_c{i}=layer_c{a}*layer_c{b};\n"));
            }
            OpticalOp::SurfaceClosure { .. }
            | OpticalOp::ParameterBlend { .. }
            | OpticalOp::Interface { .. }
            | OpticalOp::Medium { .. }
            | OpticalOp::ColorConstant { .. }
            | OpticalOp::NormalConstant { .. } => {}
        }
        if out.len() > 64 * 1024 {
            return Err(OpticalCodegenError::SourceTooLarge);
        }
    }
    let root = index(program.root())?;
    out.push_str(&format!("let coverage_valid=prism_optical_finite(layer_c{root}) && layer_c{root}>=0.0 && layer_c{root}<=1.0;\nreturn RegisteredOpticalCoverage(layer_c{root},coverage_valid);\n"));
    if out.len() > 64 * 1024 {
        return Err(OpticalCodegenError::SourceTooLarge);
    }
    Ok(out)
}
