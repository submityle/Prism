//! Instance optical controls share the existing atomic publication contract.

use super::*;
use crate::{
    directional_codegen::DirectionalOpticalTerminal,
    directional_parameters::{
        DirectionalInputValue as Input, DirectionalParameterBlock, DirectionalParameterLayout,
    },
    OpticalGraph, OpticalGraphBuilder,
};

fn optical_store() -> (MaterialInstanceStore, [u32; 4]) {
    let mut d = descriptor(false);
    let mut b = OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(7), 2)
        .unwrap();
    let interface = b.interface(1.0, 1.5).unwrap();
    let medium = b.medium([0.1, 0.2, 0.3], 0.5).unwrap();
    let layer = b.layer(a, z, interface, medium).unwrap();
    let weight = b.scalar(0.25).unwrap();
    let mixed = b.mix(layer, z, weight).unwrap();
    let mask = b.coverage_mask(0.8).unwrap();
    let root = b.coverage(mixed, mask).unwrap();
    let p = b.finish(root, Default::default()).unwrap();
    d.graph.optical_graph = Some(OpticalGraph::from_program(&p).unwrap());
    d.template.optical_program = d.graph.normalize().unwrap().optical_program;
    let layout = Arc::new(
        DirectionalParameterLayout::compile(d.template.optical_program.as_ref().unwrap()).unwrap(),
    );
    let terminals = layout
        .slots()
        .iter()
        .map(|_| DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap())
        .collect();
    d.template.optical_parameters =
        Some(DirectionalParameterBlock::new(layout, terminals).unwrap());
    d.override_schema = InstanceOverrideSchema::from_surface(&d.template, &[]).unwrap();
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(d).unwrap())
        .unwrap();
    (
        store,
        [
            interface.node_id().get(),
            medium.node_id().get(),
            weight.node_id().get(),
            mask.node_id().get(),
        ],
    )
}

fn field(node: u32, name: &str) -> String {
    alloc::format!("optical:{node}:{name}")
}

/// Coupled physical fields must validate after all writes. Source values change
/// content/history, while the program, resource group and retained frame persist.
#[test]
fn optical_instance_updates_are_atomic_and_preserve_executable_identity() {
    let (mut store, [interface, medium, weight, coverage]) = optical_store();
    let p = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let old = store.commit(p).unwrap().published[0].clone();
    let p = store
        .prepare(
            &[request(
                1,
                2,
                vec![
                    scalar(&field(interface, "eta_a"), 1e30),
                    scalar(&field(interface, "eta_b"), 1e30),
                    scalar(&field(medium, "thickness"), 0.0),
                    InstanceOverride {
                        field: field(medium, "absorption"),
                        value: Some(InstanceOverrideValue::Vector([f32::MAX, 0.2, 0.3, 0.0])),
                    },
                    scalar(&field(weight, "value"), 0.75),
                    scalar(&field(coverage, "value"), 0.4),
                ],
            )],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(p.accepted().len(), 1, "{:?}", p.rejected());
    let new = store.commit(p).unwrap().published[0].clone();
    assert_eq!(
        old.definition().program_key(),
        new.definition().program_key()
    );
    assert_eq!(old.batch_key(), new.batch_key());
    assert_ne!(old.content_hash(), new.content_hash());
    assert!(new
        .invalidation()
        .contains(InstanceInvalidation::TEMPORAL_HISTORY));
    let inputs = new.record().optical_parameters.as_ref().unwrap().inputs();
    assert!(inputs.contains(&Input::Interface {
        eta_a: 1e30,
        eta_b: 1e30,
        roughness: 0.0,
        normal_variance: 0.0,
    }));
    assert!(inputs.contains(&Input::Scalar(0.75)));
    assert!(inputs.contains(&Input::Coverage(0.4)));
    assert!(old
        .record()
        .optical_parameters
        .as_ref()
        .unwrap()
        .inputs()
        .contains(&Input::Scalar(0.25)));
    let definition = new.definition();
    assert_eq!(
        definition
            .override_schema()
            .field(&field(medium, "absorption"))
            .unwrap()
            .metadata
            .unit,
        InstanceUnit::InverseSceneLength
    );
}

/// Invalid physical pairs and padding reject only the offending instance;
/// clearing an override restores the definition default through the same path.
#[test]
fn optical_instance_rejection_retains_old_frame_and_reset_restores_defaults() {
    let (mut store, [interface, medium, weight, _]) = optical_store();
    let p = store
        .prepare(
            &[request(1, 1, vec![scalar(&field(weight, "value"), 0.7)])],
            &Resolver::default(),
        )
        .unwrap();
    let old = store.commit(p).unwrap().published[0].clone();
    for updates in [
        vec![scalar(&field(interface, "eta_b"), 0.0)],
        vec![
            scalar(&field(interface, "eta_a"), f32::MIN_POSITIVE),
            scalar(&field(interface, "eta_b"), f32::MAX),
        ],
        vec![InstanceOverride {
            field: field(medium, "absorption"),
            value: Some(InstanceOverrideValue::Vector([0.2, 0.1, 0.3, 1.0])),
        }],
        vec![scalar(&field(weight, "value"), f32::NAN)],
    ] {
        let p = store
            .prepare(
                &[request(1, 2, updates), request(2, 1, vec![])],
                &Resolver::default(),
            )
            .unwrap();
        assert_eq!(p.rejected().len(), 1);
        assert!(p.rejected()[0].previous.is_some());
        // Inspect preparation without committing the sibling repeatedly.
        assert!(Arc::ptr_eq(
            store.snapshot(old.record().handle).unwrap(),
            &old
        ));
    }
    let p = store
        .prepare(
            &[request(
                1,
                2,
                vec![InstanceOverride {
                    field: field(weight, "value"),
                    value: None,
                }],
            )],
            &Resolver::default(),
        )
        .unwrap();
    let reset = store.commit(p).unwrap().published[0].clone();
    assert!(reset
        .record()
        .optical_parameters
        .as_ref()
        .unwrap()
        .inputs()
        .contains(&Input::Scalar(0.25)));
}
