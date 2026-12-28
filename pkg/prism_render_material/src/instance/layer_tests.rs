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

fn controlled_descriptor() -> MaterialDefinitionDescriptor {
    controlled_descriptor_with_roughness(None)
}

fn rough_controlled_descriptor() -> MaterialDefinitionDescriptor {
    controlled_descriptor_with_roughness(Some(0.3))
}

fn controlled_descriptor_with_roughness(roughness: Option<f32>) -> MaterialDefinitionDescriptor {
    let mut d = layered_descriptor();
    let mut b = crate::OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 2)
        .unwrap();
    let interface = match roughness {
        Some(roughness) => b.rough_interface(1.0, 1.5, roughness).unwrap(),
        None => b.interface(1.0, 1.5).unwrap(),
    };
    let medium = b.medium([0.1; 3], 0.5).unwrap();
    let layer = b.layer(a, z, interface, medium).unwrap();
    let weight = b.scalar(0.25).unwrap();
    let mix = b.mix(layer, z, weight).unwrap();
    let mask = b.coverage_mask(0.8).unwrap();
    let root = b.coverage(mix, mask).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    d.graph.optical_graph =
        Some(OpticalGraph::from_program(&program).unwrap());
    d.template.optical_program = d.graph.normalize().unwrap().optical_program;
    let layout = Arc::new(
        DirectionalParameterLayout::compile(d.template.optical_program.as_ref().unwrap()).unwrap(),
    );
    let terminal = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let terminals = vec![terminal; layout.slots().len()];
    d.template.optical_parameters =
        Some(DirectionalParameterBlock::new(layout, terminals).unwrap());
    d.override_schema = InstanceOverrideSchema::from_surface(&d.template, &[]).unwrap();
    d
}

#[test]
fn optical_source_overrides_publish_together_without_changing_the_program() {
    use crate::directional_parameters::DirectionalInputValue as Input;
    let descriptor = controlled_descriptor();
    let inputs = descriptor
        .template
        .optical_parameters
        .as_ref()
        .unwrap()
        .layout()
        .inputs()
        .to_vec();
    let mut overrides = vec![];
    for slot in &inputs {
        let prefix = alloc::format!("optical:{}:", slot.node.get());
        match slot.default {
            Input::Scalar(_) | Input::Coverage(_) => {
                overrides.push(scalar(&(prefix + "value"), 0.4))
            }
            Input::Interface { .. } => {
                // Individually this eta_a would make the old eta_b ratio
                // overflow. Validate the final pair, independent of field order.
                overrides.push(scalar(&(prefix.clone() + "eta_a"), f32::MIN_POSITIVE));
                overrides.push(scalar(&(prefix + "eta_b"), f32::MIN_POSITIVE));
            }
            Input::Medium { .. } => {
                let field = descriptor
                    .override_schema
                    .field(&(prefix.clone() + "absorption"))
                    .unwrap();
                assert_eq!(field.metadata.unit, InstanceUnit::InverseSceneLength);
                overrides.push(InstanceOverride {
                    field: prefix.clone() + "absorption",
                    value: Some(InstanceOverrideValue::Vector([0.3, 0.4, 0.5, 0.0])),
                });
                overrides.push(scalar(&(prefix + "thickness"), 1.2));
            }
        }
    }
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let initial = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let before = store.commit(initial).unwrap().published[0].clone();
    let batch = store
        .prepare(&[request(1, 2, overrides.clone())], &Resolver::default())
        .unwrap();
    assert!(batch.rejected().is_empty(), "{:?}", batch.rejected());
    let after = store.commit(batch).unwrap().published[0].clone();
    assert_eq!(
        before.definition().program_key(),
        after.definition().program_key()
    );
    assert_ne!(before.content_hash(), after.content_hash());
    let values = after.record().optical_parameters.as_ref().unwrap().inputs();
    assert!(values.contains(&Input::Interface {
        eta_a: f32::MIN_POSITIVE,
        eta_b: f32::MIN_POSITIVE,
        roughness: 0.0,
        normal_variance: 0.0,
    }));
    assert!(values.contains(&Input::Medium {
        absorption: [0.3, 0.4, 0.5],
        thickness: 1.2
    }));
    let resets = overrides
        .into_iter()
        .map(|value| InstanceOverride {
            field: value.field,
            value: None,
        })
        .collect();
    let batch = store
        .prepare(&[request(1, 3, resets)], &Resolver::default())
        .unwrap();
    let reset = store.commit(batch).unwrap().published[0].clone();
    assert_eq!(reset.content_hash(), before.content_hash());
    assert_eq!(
        reset.record().optical_parameters,
        before.record().optical_parameters
    );
}

#[test]
fn invalid_optical_source_pairs_preserve_the_published_instance() {
    use crate::directional_parameters::DirectionalInputValue as Input;
    let descriptor = controlled_descriptor();
    let interface = descriptor
        .template
        .optical_parameters
        .as_ref()
        .unwrap()
        .layout()
        .inputs()
        .iter()
        .find(|slot| matches!(slot.default, Input::Interface { .. }))
        .unwrap()
        .node;
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let batch = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let before = store.commit(batch).unwrap().published[0].clone();
    let batch = store
        .prepare(
            &[
                request(
                    1,
                    2,
                    vec![scalar(
                        &alloc::format!("optical:{}:eta_a", interface.get()),
                        f32::MAX,
                    )],
                ),
                request(2, 1, vec![]),
            ],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(batch.accepted().len(), 1);
    assert_eq!(batch.rejected().len(), 1);
    assert!(matches!(
        batch.rejected()[0].reason,
        InstanceValidationError::Optical(_)
    ));
    store.commit(batch).unwrap();
    assert!(Arc::ptr_eq(
        store.snapshot(before.record().handle).unwrap(),
        &before
    ));
}

#[test]
fn definition_rejects_override_targets_from_another_node_order() {
    let mut descriptor = controlled_descriptor();
    let inputs = descriptor
        .template
        .optical_parameters
        .as_ref()
        .unwrap()
        .layout()
        .inputs();
    let (index, slot) = inputs
        .iter()
        .enumerate()
        .find(|(_, slot)| {
            matches!(
                slot.default,
                crate::directional_parameters::DirectionalInputValue::Scalar(_)
            )
        })
        .unwrap();
    let name = alloc::format!("optical:{}:value", slot.node.get());
    // Preserve the public name, metadata and default but use a stale target.
    descriptor
        .override_schema
        .fields
        .get_mut(&name)
        .unwrap()
        .target =
        crate::instance::schema::OverrideTarget::OpticalInput((index + 1) % inputs.len(), 0);
    assert!(matches!(
        MaterialDefinition::new(descriptor),
        Err(InstanceValidationError::SchemaMismatch)
    ));
}

#[test]
fn authored_bound_defaults_share_definition_program_topology() {
    let a = MaterialDefinition::new(controlled_descriptor()).unwrap();
    let mut descriptor = controlled_descriptor();
    let original = descriptor.template.optical_program.as_ref().unwrap();
    descriptor.graph.optical_graph = Some(
        OpticalGraph::new(
            original
                .nodes()
                .iter()
                .map(|node| {
                    OpticalNode::new(
                        node.id,
                        match node.op {
                            OpticalOp::ScalarConstant { .. } => {
                                OpticalOp::ScalarConstant { value: 0.6 }
                            }
                            OpticalOp::Interface { .. } => OpticalOp::Interface {
                                eta_a: 1.3,
                                eta_b: 1.6,
                            },
                            OpticalOp::SurfaceClosure {
                                schema,
                                content_hash,
                            } => OpticalOp::SurfaceClosure {
                                schema,
                                content_hash: content_hash + 10,
                            },
                            ref op => op.clone(),
                        },
                    )
                })
                .collect(),
            original.root(),
        )
        .unwrap(),
    );
    descriptor.template.optical_program = descriptor.graph.normalize().unwrap().optical_program;
    let old = descriptor.template.optical_parameters.as_ref().unwrap();
    let terminals = old.terminals().to_vec();
    let layout = Arc::new(
        DirectionalParameterLayout::compile(descriptor.template.optical_program.as_ref().unwrap())
            .unwrap(),
    );
    descriptor.template.optical_parameters =
        Some(DirectionalParameterBlock::new(layout, terminals).unwrap());
    descriptor.override_schema =
        InstanceOverrideSchema::from_surface(&descriptor.template, &[]).unwrap();
    let b = MaterialDefinition::new(descriptor).unwrap();
    assert_eq!(a.program_key(), b.program_key());
    assert_ne!(a.template.optical_parameters, b.template.optical_parameters);
    assert_ne!(a.template.optical_program, b.template.optical_program);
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

#[test]
fn rough_capable_interface_publishes_writable_roughness_and_smooth_rejects_it() {
    use crate::directional_parameters::DirectionalInputValue as Input;
    let descriptor = rough_controlled_descriptor();
    let inputs = descriptor
        .template
        .optical_parameters
        .as_ref()
        .unwrap()
        .layout()
        .inputs()
        .to_vec();
    let (index, slot) = inputs
        .iter()
        .enumerate()
        .find(|(_, slot)| matches!(slot.default, Input::Interface { .. }))
        .unwrap();
    assert!(slot.rough_capable);
    assert_eq!(
        slot.default,
        Input::Interface {
            eta_a: 1.0,
            eta_b: 1.5,
            roughness: 0.3,
            normal_variance: 0.0,
        }
    );
    let prefix = alloc::format!("optical:{}:", slot.node.get());
    let field = descriptor
        .override_schema
        .field(&(prefix.clone() + "roughness"))
        .expect("roughness override field");
    assert_eq!(field.target, OverrideTarget::OpticalInput(index, 2));
    assert_eq!(field.metadata.value_type, InstanceValueType::Scalar);
    assert_eq!(field.metadata.unit, InstanceUnit::Unitless);
    assert_eq!(
        field.metadata.range,
        Some(InstanceValueRange {
            min: 0.0,
            max: 1.0
        })
    );
    assert!(field.metadata.dynamic);
    assert!(!field.metadata.affects_permutation);
    assert_eq!(
        field.metadata.invalidation,
        InstanceInvalidation::PARAMETERS
            .union(InstanceInvalidation::SHADING_CACHE)
            .union(InstanceInvalidation::TEMPORAL_HISTORY)
    );
    assert_eq!(field.default, InstanceOverrideValue::Scalar(0.3));

    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let batch = store
        .prepare(
            &[request(1, 1, vec![scalar(&(prefix.clone() + "roughness"), 0.8)])],
            &Resolver::default(),
        )
        .unwrap();
    assert!(batch.rejected().is_empty(), "{:?}", batch.rejected());
    let published = store.commit(batch).unwrap().published[0].clone();
    assert!(published
        .record()
        .optical_parameters
        .as_ref()
        .unwrap()
        .inputs()
        .contains(&Input::Interface {
            eta_a: 1.0,
            eta_b: 1.5,
            roughness: 0.8,
            normal_variance: 0.0,
        }));

    // Out-of-range roughness rejects the whole instance edit atomically.
    let rejected = store
        .prepare(
            &[request(1, 2, vec![scalar(&(prefix.clone() + "roughness"), 1.5)])],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(rejected.accepted().len(), 0);
    assert_eq!(rejected.rejected().len(), 1);

    // A smooth interface does not publish a roughness override at all.
    let smooth = controlled_descriptor();
    let smooth_inputs = smooth
        .template
        .optical_parameters
        .as_ref()
        .unwrap()
        .layout()
        .inputs()
        .to_vec();
    let smooth_interface = smooth_inputs
        .iter()
        .find(|slot| matches!(slot.default, Input::Interface { .. }))
        .unwrap();
    assert!(!smooth_interface.rough_capable);
    let smooth_prefix = alloc::format!("optical:{}:", smooth_interface.node.get());
    assert!(smooth
        .override_schema
        .field(&(smooth_prefix.clone() + "eta_a"))
        .is_some());
    assert!(smooth
        .override_schema
        .field(&(smooth_prefix.clone() + "roughness"))
        .is_none());
    let mut smooth_store = MaterialInstanceStore::new(context()).unwrap();
    smooth_store
        .publish_definition(MaterialDefinition::new(smooth).unwrap())
        .unwrap();
    let rejected = smooth_store
        .prepare(
            &[request(1, 1, vec![scalar(&(smooth_prefix + "roughness"), 0.4)])],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(rejected.accepted().len(), 0);
    assert_eq!(rejected.rejected().len(), 1);

    // A rough-capable interface also accepts lane 0/1 eta edits as before.
    let batch = store
        .prepare(
            &[request(
                1,
                3,
                vec![
                    scalar(&(prefix.clone() + "eta_a"), 1.2),
                    scalar(&(prefix + "eta_b"), 1.8),
                ],
            )],
            &Resolver::default(),
        )
        .unwrap();
    assert!(batch.rejected().is_empty(), "{:?}", batch.rejected());
}
