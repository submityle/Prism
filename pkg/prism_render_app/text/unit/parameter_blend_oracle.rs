// Test-only, bounded parameter-domain oracle. It rebuilds authored payloads
// before BSDF evaluation and intentionally never blends lighting responses.
use prism_render_material::directional_codegen::{
    blend_openpbr_terminals, DirectionalOpticalTerminal,
};
use prism_render_material::{ClosureSchemaId, OpticalNodeId, OpticalOp, OpticalProgram};

pub(super) fn resolve(
    program: &OpticalProgram,
    root: OpticalNodeId,
    inputs: Option<&prism_render_material::directional_parameters::DirectionalParameterBlock>,
    sample: &impl Fn(ClosureSchemaId, u64) -> Option<(DirectionalOpticalTerminal, f32)>,
) -> Option<(DirectionalOpticalTerminal, f32)> {
    fn walk(
        program: &OpticalProgram,
        id: OpticalNodeId,
        depth: usize,
        inputs: Option<&prism_render_material::directional_parameters::DirectionalParameterBlock>,
        sample: &impl Fn(ClosureSchemaId, u64) -> Option<(DirectionalOpticalTerminal, f32)>,
    ) -> Option<(DirectionalOpticalTerminal, f32)> {
        if depth > 64 {
            return None;
        }
        match program.nodes().iter().find(|n| n.id == id)?.op {
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            } => sample(schema, content_hash),
            OpticalOp::ParameterBlend { a, b, weight } => {
                let OpticalOp::ScalarConstant { value } =
                    program.nodes().iter().find(|n| n.id == weight)?.op
                else {
                    return None;
                };
                let value = if let Some(inputs) = inputs {
                    let index = inputs
                        .layout()
                        .inputs()
                        .iter()
                        .position(|slot| slot.node == weight)?;
                    let prism_render_material::directional_parameters::DirectionalInputValue::Scalar(v)=inputs.inputs()[index] else {return None;};
                    v
                } else {
                    value
                };
                let (a, va) = walk(program, a, depth + 1, inputs, sample)?;
                let (b, vb) = walk(program, b, depth + 1, inputs, sample)?;
                Some((
                    blend_openpbr_terminals(a, b, value).ok()?,
                    va * (1.0 - value) + vb * value,
                ))
            }
            _ => None,
        }
    }
    walk(program, root, 0, inputs, sample)
}
