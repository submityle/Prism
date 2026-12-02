use super::*;
use crate::{
    directional_codegen::DirectionalOpticalTerminal,
    directional_parameters::{DirectionalParameterBlock, DirectionalParameterLayout},
    ClosureSchemaId, OpticalGraph, OpticalNode, OpticalNodeId, OpticalOp,
};

fn layered_descriptor() -> MaterialDefinitionDescriptor {
    let mut d = descriptor(false);
    let root = OpticalNodeId::new(4);
    d.graph.optical_graph = Some(
        OpticalGraph::new(
            vec![OpticalNode::new(
                root,
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 1,
                },
            )],
            root,
        )
        .unwrap(),
    );
    let normalized = d.graph.normalize().unwrap();
    d.template.optical_program = normalized.optical_program;
    let layout = Arc::new(
        DirectionalParameterLayout::compile(d.template.optical_program.as_ref().unwrap()).unwrap(),
    );
    d.template.optical_parameters = Some(
        DirectionalParameterBlock::new(
            layout,
            vec![DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap()],
        )
        .unwrap(),
    );
    d.override_schema = InstanceOverrideSchema::from_surface(&d.template, &[]).unwrap();
    d
}

fn layered_store() -> MaterialInstanceStore {
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(layered_descriptor()).unwrap())
        .unwrap();
    store
}

#[test]
fn layer_texture_overrides_use_one_unambiguous_slot_and_keep_program_identity() {
    let mut d = layered_descriptor();
    d.template.textures = vec![crate::GpuMaterialTexture::non_virtual(11, 1, 3, 2)];
    d.default_textures = vec![texture_ref(1)];
    d.template
        .optical_parameters
        .as_mut()
        .unwrap()
        .set_texture_partition(0, &[1])
        .unwrap();
    d.override_schema =
        InstanceOverrideSchema::from_surface(&d.template, &d.default_textures).unwrap();
    assert!(d.override_schema.field("texture:0").is_none());
    assert!(d.override_schema.field("layer:0:texture:0").is_some());
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    let definition = MaterialDefinition::new(d).unwrap();
    let key = definition.program_key();
    store.publish_definition(definition).unwrap();
    let prepared = store
        .prepare(
            &[request(
                1,
                1,
                vec![InstanceOverride {
                    field: "layer:0:texture:0".into(),
                    value: Some(InstanceOverrideValue::Texture(texture_ref(2))),
                }],
            )],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1, "{:?}", prepared.rejected());
    let result = store.commit(prepared).unwrap();
    let instance = &result.published[0];
    assert_eq!(instance.definition().program_key(), key);
    assert_eq!(instance.record().textures[0].generation, 2);
    assert_eq!(
        instance.record().header(0, 0, 1).texture_count,
        0,
        "layer maps must not enter base fold"
    );
    assert_eq!(
        instance
            .record()
            .optical_parameters
            .as_ref()
            .unwrap()
            .texture_count(),
        1
    );
}

#[test]
fn layer_values_change_content_and_preserve_program_and_layout() {
    let mut store = layered_store();
    let batch = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let before = store.commit(batch).unwrap().published[0].clone();
    let batch = store
        .prepare(
            &[request(
                1,
                2,
                vec![
                    scalar("layer:0:specular_roughness", 0.73),
                    scalar("layer:0:coat_weight", 0.5),
                    InstanceOverride {
                        field: "layer:0:normal".into(),
                        value: Some(InstanceOverrideValue::Vector([0.6, 0.0, 0.8, 0.0])),
                    },
                ],
            )],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(batch.accepted().len(), 1, "{:?}", batch.rejected());
    let after = store.commit(batch).unwrap().published[0].clone();
    assert_eq!(
        before.definition().program_key(),
        after.definition().program_key()
    );
    assert_ne!(before.content_hash(), after.content_hash());
    let data = after.record().optical_parameters.as_ref().unwrap();
    assert_eq!(
        data.layout(),
        before
            .record()
            .optical_parameters
            .as_ref()
            .unwrap()
            .layout()
    );
    assert_eq!(data.terminals()[0].parameters.specular_roughness, 0.73);
    assert_eq!(data.terminals()[0].parameters.coat_weight, 0.5);
    assert_eq!(data.terminals()[0].normal, [0.6, 0.0, 0.8]);
    assert_eq!(
        before
            .record()
            .optical_parameters
            .as_ref()
            .unwrap()
            .terminals()[0]
            .parameters
            .specular_roughness,
        0.3
    );
}

#[test]
fn invalid_layer_frames_are_isolated_and_reset_uses_definition_default() {
    let mut store = layered_store();
    let prepared = store
        .prepare(
            &[request(
                1,
                1,
                vec![scalar("layer:0:specular_roughness", 0.73)],
            )],
            &Resolver::default(),
        )
        .unwrap();
    let old = store.commit(prepared).unwrap().published[0].clone();
    let bad = InstanceOverride {
        field: "layer:0:normal".into(),
        value: Some(InstanceOverrideValue::Vector([0.0; 4])),
    };
    let prepared = store
        .prepare(
            &[request(1, 2, vec![bad]), request(2, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Optical(_)
    ));
    store.commit(prepared).unwrap();
    assert!(Arc::ptr_eq(
        store.snapshot(old.record().handle).unwrap(),
        &old
    ));
    let prepared = store
        .prepare(
            &[request(
                1,
                2,
                vec![InstanceOverride {
                    field: "layer:0:specular_roughness".into(),
                    value: None,
                }],
            )],
            &Resolver::default(),
        )
        .unwrap();
    let reset = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(
        reset
            .record()
            .optical_parameters
            .as_ref()
            .unwrap()
            .terminals()[0]
            .parameters
            .specular_roughness,
        0.3
    );
}
