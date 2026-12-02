//! Instance transactions retain live ParameterBlend leaves and weight sources.

use super::*;
use crate::directional_codegen::{blend_openpbr_terminals, DirectionalOpticalTerminal};
use crate::directional_parameters::{
    DirectionalInputValue, DirectionalParameterBlock, DirectionalParameterLayout,
};

/// Editing both a source leaf and its shared weight must update the same
/// immutable program key, preserve the pinned old data, and expose no writable
/// slot for the computed blend result.
#[test]
fn instance_parameter_blend_updates_editable_leaves_without_replacing_the_program() {
    let mut d = descriptor(false);
    let mut b = crate::OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(0.5).unwrap();
    let root = b.parameter_blend(a, z, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    d.graph.optical_graph =
        Some(crate::OpticalGraph::new(program.nodes().to_vec(), program.root()).unwrap());
    d.template.optical_program = d.graph.normalize().unwrap().optical_program;
    let layout = Arc::new(
        DirectionalParameterLayout::compile_with_blend_schemas(
            d.template.optical_program.as_ref().unwrap(),
            &[schema],
        )
        .unwrap(),
    );
    let mut a = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let mut z = a;
    a.parameters.specular_roughness = 0.2;
    z.parameters.specular_roughness = 0.8;
    d.template.optical_parameters =
        Some(DirectionalParameterBlock::new(layout, vec![a, z]).unwrap());
    d.override_schema = InstanceOverrideSchema::from_surface(&d.template, &[]).unwrap();
    assert!(d
        .override_schema
        .field("layer:2:specular_roughness")
        .is_none());
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(d).unwrap())
        .unwrap();
    let batch = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let old = store.commit(batch).unwrap().published[0].clone();
    let batch = store
        .prepare(
            &[request(
                1,
                2,
                vec![
                    scalar("layer:0:specular_roughness", 0.4),
                    scalar(&alloc::format!("optical:{}:value", w.node_id().get()), 0.75),
                ],
            )],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(batch.accepted().len(), 1, "{:?}", batch.rejected());
    let new = store.commit(batch).unwrap().published[0].clone();
    assert_eq!(
        old.definition().program_key(),
        new.definition().program_key()
    );
    assert_ne!(old.content_hash(), new.content_hash());
    let block = new.record().optical_parameters.as_ref().unwrap();
    let DirectionalInputValue::Scalar(weight) = block.inputs()[0] else {
        panic!("weight source")
    };
    assert_eq!(weight, 0.75);
    let mixed =
        blend_openpbr_terminals(block.terminals()[0], block.terminals()[1], weight).unwrap();
    assert!((mixed.parameters.specular_roughness - 0.7).abs() < 1e-6);
    assert_eq!(
        old.record()
            .optical_parameters
            .as_ref()
            .unwrap()
            .terminals()[0]
            .parameters
            .specular_roughness,
        0.2
    );
}
