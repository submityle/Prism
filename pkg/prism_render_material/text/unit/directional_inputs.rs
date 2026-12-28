//! Optical source values are data, with transactional physical admission.

use super::*;
use crate::{
    directional_codegen::compile_bound_directional_response_body, ClosureSchemaId,
    OpticalGraphBuilder,
};

fn fixture(weight: f32, eta: f32, density: f32) -> (OpticalProgram, [OpticalNodeId; 4]) {
    let mut b = OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 2)
        .unwrap();
    let boundary = b.interface(1.0, eta).unwrap();
    let medium = b
        .medium([density, density * 0.5, density * 0.25], 0.5)
        .unwrap();
    let layer = b.layer(a, z, boundary, medium).unwrap();
    let w = b.scalar(weight).unwrap();
    let mixed = b.mix(layer, z, w).unwrap();
    let mask = b.coverage_mask(0.8).unwrap();
    let root = b.coverage(mixed, mask).unwrap();
    (
        b.finish(root, Default::default()).unwrap(),
        [
            boundary.node_id(),
            medium.node_id(),
            w.node_id(),
            mask.node_id(),
        ],
    )
}

fn data(program: &OpticalProgram) -> DirectionalParameterBlock {
    let layout = Arc::new(DirectionalParameterLayout::compile(program).unwrap());
    let terminals = layout
        .slots()
        .iter()
        .map(|_| DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap())
        .collect();
    DirectionalParameterBlock::new(layout, terminals).unwrap()
}

/// All four source types update a stable program, and every lane packs at the
/// declared offset rather than escaping into another terminal or texture span.
#[test]
fn optical_sources_update_without_changing_executable_or_owner_proof() {
    let (program, nodes) = fixture(0.2, 1.2, 0.1);
    let mut data = data(&program);
    let before = data.pack_for_owner(23, 19, 7, 11);
    let source = compile_bound_directional_response_body(&program, data.layout()).unwrap();
    for (node, value) in nodes.into_iter().zip([
        DirectionalInputValue::Interface {
            eta_a: 1.33,
            eta_b: 1.7,
            roughness: 0.0,
            normal_variance: 0.0,
        },
        DirectionalInputValue::Medium {
            absorption: [0.4, 0.2, 0.1],
            thickness: 2.0,
        },
        DirectionalInputValue::Scalar(0.75),
        DirectionalInputValue::Coverage(0.25),
    ]) {
        data.set_input(node, value).unwrap();
    }
    let after = data.pack_for_owner(23, 19, 7, 11);
    assert_eq!(&before[..12], &after[..12]);
    assert_ne!(before, after);
    assert_eq!(
        source,
        compile_bound_directional_response_body(&program, data.layout()).unwrap()
    );
    assert_eq!(after.len(), data.layout().word_count() as usize);
    for (slot, value) in data.layout().inputs().iter().zip(data.inputs()) {
        assert_eq!(
            &after[slot.offset_words as usize..slot.offset_words as usize + 4],
            &value.words()
        );
    }
}

/// Reauthoring defaults keeps the bound source identical. Exact CPU ownership
/// still rejects a layout built for a different authored program.
#[test]
fn authored_optical_defaults_do_not_fragment_bound_shader_programs() {
    let (a, _) = fixture(0.2, 1.2, 0.1);
    let (b, _) = fixture(0.8, 1.6, 0.9);
    let la = DirectionalParameterLayout::compile(&a).unwrap();
    let lb = DirectionalParameterLayout::compile(&b).unwrap();
    assert_ne!(a.hash(), b.hash());
    assert_eq!(la.hash(), lb.hash());
    assert_eq!(
        compile_bound_directional_response_body(&a, &la).unwrap(),
        compile_bound_directional_response_body(&b, &lb).unwrap()
    );
    assert!(compile_bound_directional_response_body(&a, &lb).is_err());
    assert_ne!(data(&a).pack(), data(&b).pack());
}

/// Reject NaN, zero IOR, arithmetic overflow, wrong types, padding aliases and
/// unknown nodes before mutating any published data.
#[test]
fn invalid_optical_source_edits_preserve_previous_data() {
    let (program, [boundary, medium, weight, coverage]) = fixture(0.2, 1.2, 0.1);
    let mut data = data(&program);
    let before = data.clone();
    for (node, bad) in [
        (
            boundary,
            DirectionalInputValue::Interface {
                eta_a: 0.0,
                eta_b: 1.5,
                roughness: 0.0,
                normal_variance: 0.0,
            },
        ),
        (
            boundary,
            DirectionalInputValue::Interface {
                eta_a: f32::MIN_POSITIVE,
                eta_b: f32::MAX,
                roughness: 0.0,
                normal_variance: 0.0,
            },
        ),
        (
            boundary,
            DirectionalInputValue::Interface {
                eta_a: 1.0,
                eta_b: f32::MIN_POSITIVE,
                roughness: 0.0,
                normal_variance: 0.0,
            },
        ),
        (
            medium,
            DirectionalInputValue::Medium {
                absorption: [f32::MAX; 3],
                thickness: 2.0,
            },
        ),
        (
            medium,
            DirectionalInputValue::Medium {
                absorption: [-0.1; 3],
                thickness: 1.0,
            },
        ),
        (weight, DirectionalInputValue::Scalar(f32::NAN)),
        (weight, DirectionalInputValue::Scalar(1.1)),
        (coverage, DirectionalInputValue::Scalar(0.5)),
        (
            OpticalNodeId::new(u32::MAX),
            DirectionalInputValue::Scalar(0.5),
        ),
    ] {
        assert!(data.set_input(node, bad).is_err());
        assert_eq!(data, before);
    }
    for endpoint in [0.0, 1.0] {
        data.set_input(weight, DirectionalInputValue::Scalar(endpoint))
            .unwrap();
        data.set_input(coverage, DirectionalInputValue::Coverage(endpoint))
            .unwrap();
    }
}

/// A late invalid lane cannot leave earlier sources partly updated.
#[test]
fn bulk_source_replacement_is_bounded_and_transactional() {
    let (program, _) = fixture(0.2, 1.2, 0.1);
    let mut data = data(&program);
    let old = data.clone();
    let mut values = data.inputs().to_vec();
    values[0] = DirectionalInputValue::Interface {
        eta_a: 1.1,
        eta_b: 1.7,
        roughness: 0.0,
        normal_variance: 0.0,
    };
    *values.last_mut().unwrap() = DirectionalInputValue::Coverage(f32::NAN);
    assert!(data.set_inputs(&values).is_err());
    assert_eq!(data, old);
    assert!(data.set_inputs(&values[..values.len() - 1]).is_err());
    assert_eq!(data, old);
    *values.last_mut().unwrap() = DirectionalInputValue::Coverage(0.4);
    data.set_inputs(&values).unwrap();
    assert_eq!(data.inputs(), values);
}
