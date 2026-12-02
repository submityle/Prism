//! The bound authoring path retains editable leaves and explicit schema laws.

use super::*;
use prism_render_material::directional_codegen::{
    DirectionalOpticalResolver, DirectionalOpticalTerminal, DirectionalParameterBlendSchema,
};
use prism_render_material::{
    ClosureSchemaId, MaterialNode, MaterialNodeId, MaterialValue, OpticalGraph, OpticalGraphBuilder,
};

fn artifact() -> MaterialArtifact {
    let document = crate::parse_materialx(r#"<materialx><nodegraph name="g"><open_pbr_surface name="surface"/></nodegraph></materialx>"#).unwrap();
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("g", "surface"),
        [],
    )
    .unwrap();
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(0.5).unwrap();
    let root = b.parameter_blend(a, z, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let mut graph = MaterialGraph::default();
    graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Constant(MaterialValue::Scalar(1.0)),
    );
    graph.output = Some(MaterialNodeId(0));
    graph.optical_graph =
        Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).unwrap());
    artifact.procedural_graph = Some(graph);
    artifact
}

struct Resolver;
impl DirectionalOpticalResolver for Resolver {
    fn terminal(&self, _: ClosureSchemaId, hash: u64) -> Option<DirectionalOpticalTerminal> {
        let mut p = prism_render_material::GpuSurfaceParameters::default();
        p.specular_roughness = if hash == 1 { 0.2 } else { 0.8 };
        DirectionalOpticalTerminal::new(p, [0.7; 3]).ok()
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: prism_render_material::OpticalNodeId,
    ) -> Option<DirectionalOpticalTerminal> {
        panic!("runtime blends must not call the static resolver or freeze its result")
    }
    fn parameter_blend_schema(
        &self,
        schema: ClosureSchemaId,
    ) -> Option<DirectionalParameterBlendSchema> {
        (schema == ClosureSchemaId::new(7))
            .then_some(DirectionalParameterBlendSchema::OpenPbrSurface)
    }
}

/// There is no editable slot for the computed node. Every leaf remains live
/// in the shared instance schema, while the linked body is independent of edits.
#[test]
fn authoring_bound_parameter_blend_requires_policy_and_preserves_live_leaves() {
    let artifact = artifact();
    let mut response = artifact
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(1, 1),
            1,
            &Resolver,
        )
        .unwrap();
    let source = response.optical_response_source.clone().unwrap();
    let block = response.record.optical_parameters.as_mut().unwrap();
    assert_eq!(block.terminals().len(), 2);
    let mut terminal = block.terminals()[0];
    terminal.parameters.specular_roughness = 0.6;
    block.set_terminal(0, terminal).unwrap();
    let schema = prism_render_material::instance::InstanceOverrideSchema::from_surface(
        &response.record,
        &[],
    )
    .unwrap();
    assert!(schema.field("layer:0:specular_roughness").is_some());
    assert!(schema.field("layer:1:specular_roughness").is_some());
    assert!(schema.field("layer:2:specular_roughness").is_none());
    assert_eq!(
        response.optical_response_source.as_deref(),
        Some(source.as_str())
    );
    assert!(artifact
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(1, 1),
            1,
            &|_, _| DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).ok()
        )
        .is_err());
}
