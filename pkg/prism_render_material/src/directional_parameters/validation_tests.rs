use super::*;
use crate::{
    directional_codegen::compile_bound_directional_response_body, ClosureSchemaId,
    GpuSurfaceParameters, OpticalGraph, OpticalGraphBuilder, OpticalNode,
};

fn program() -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 2)
        .unwrap();
    let interface = b.interface(1.0, 1.5).unwrap();
    let medium = b.medium([0.1, 0.2, 0.3], 0.4).unwrap();
    let layer = b.layer(a, z, interface, medium).unwrap();
    let weight = b.scalar(0.25).unwrap();
    let mix = b.mix(layer, z, weight).unwrap();
    let mask = b.coverage_mask(0.75).unwrap();
    let root = b.coverage(mix, mask).unwrap();
    b.finish(root, Default::default()).unwrap()
}

fn block(program: &OpticalProgram) -> DirectionalParameterBlock {
    let layout = Arc::new(DirectionalParameterLayout::compile(program).unwrap());
    let terminal =
        DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.7; 3]).unwrap();
    let terminals = alloc::vec![terminal; layout.slots().len()];
    DirectionalParameterBlock::new(layout, terminals).unwrap()
}

#[test]
fn runtime_inputs_pack_typed_values_and_keep_executable_identity() {
    let program = program();
    let mut data = block(&program);
    let source = compile_bound_directional_response_body(&program, data.layout()).unwrap();
    let previous = data.pack();
    assert_eq!(data.inputs().len(), 4);
    let slots = data.layout().inputs().to_vec();
    for slot in slots {
        let value = match slot.default {
            DirectionalInputValue::Scalar(_) => DirectionalInputValue::Scalar(0.8),
            DirectionalInputValue::Coverage(_) => DirectionalInputValue::Coverage(0.2),
            DirectionalInputValue::Interface { .. } => DirectionalInputValue::Interface {
                eta_a: 1.3,
                eta_b: 1.6,
                roughness: 0.0,
                normal_variance: 0.0,
            },
            DirectionalInputValue::Medium { .. } => DirectionalInputValue::Medium {
                absorption: [0.3, 0.4, 0.5],
                thickness: 1.2,
            },
        };
        data.set_input(slot.node, value).unwrap();
        let words = data.pack();
        let offset = slot.offset_words as usize;
        assert_eq!(&words[offset..offset + 4], &value.words());
    }
    assert_ne!(previous, data.pack());
    assert_eq!(data.pack().len(), data.layout().word_count() as usize);
    assert_eq!(
        source,
        compile_bound_directional_response_body(&program, data.layout()).unwrap()
    );
}

#[test]
fn bound_source_excludes_defaults_and_content_but_preserves_ordered_dependencies() {
    let original = program();
    let changed = OpticalGraph::new(
        original
            .nodes()
            .iter()
            .map(|n| {
                OpticalNode::new(
                    n.id,
                    match n.op {
                        OpticalOp::ScalarConstant { .. } => {
                            OpticalOp::ScalarConstant { value: 0.8 }
                        }
                        OpticalOp::CoverageConstant { .. } => {
                            OpticalOp::CoverageConstant { value: 0.3 }
                        }
                        OpticalOp::Interface { .. } => OpticalOp::Interface {
                            eta_a: 1.1,
                            eta_b: 1.4,
                        },
                        OpticalOp::Medium { .. } => OpticalOp::Medium {
                            absorption: [0.4; 3],
                            thickness: 0.9,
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
    .unwrap()
    .admit(Default::default())
    .unwrap();
    let a = DirectionalParameterLayout::compile(&original).unwrap();
    let b = DirectionalParameterLayout::compile(&changed).unwrap();
    assert_ne!(original.hash(), changed.hash());
    assert_eq!(a.hash(), b.hash());
    assert_eq!(
        compile_bound_directional_response_body(&original, &a).unwrap(),
        compile_bound_directional_response_body(&changed, &b).unwrap()
    );
    assert!(
        !a.matches(&changed),
        "owner admission still requires the authored graph"
    );

    let swapped = OpticalGraph::new(
        original
            .nodes()
            .iter()
            .map(|n| {
                OpticalNode::new(
                    n.id,
                    match n.op {
                        OpticalOp::Layer {
                            top,
                            bottom,
                            interface,
                            medium,
                        } => OpticalOp::Layer {
                            top: bottom,
                            bottom: top,
                            interface,
                            medium,
                        },
                        ref op => op.clone(),
                    },
                )
            })
            .collect(),
        original.root(),
    )
    .unwrap()
    .admit(Default::default())
    .unwrap();
    assert_ne!(
        a.hash(),
        DirectionalParameterLayout::compile(&swapped)
            .unwrap()
            .hash()
    );
}

#[test]
fn invalid_or_mistyped_input_updates_are_atomic() {
    let program = program();
    let mut data = block(&program);
    let before = data.clone();
    let slots = data.layout().inputs().to_vec();
    for slot in slots {
        let bad_values = match slot.default {
            DirectionalInputValue::Scalar(_) => alloc::vec![
                DirectionalInputValue::Scalar(f32::NAN),
                DirectionalInputValue::Scalar(1.1),
                DirectionalInputValue::Coverage(0.2)
            ],
            DirectionalInputValue::Coverage(_) => alloc::vec![
                DirectionalInputValue::Coverage(-0.1),
                DirectionalInputValue::Coverage(f32::INFINITY),
                DirectionalInputValue::Scalar(0.2)
            ],
            DirectionalInputValue::Interface { .. } => alloc::vec![
                DirectionalInputValue::Interface {
                    eta_a: 0.0,
                    eta_b: 1.0,
                    roughness: 0.0,
                    normal_variance: 0.0,
                },
                DirectionalInputValue::Interface {
                    eta_a: f32::MAX,
                    eta_b: f32::MIN_POSITIVE,
                    roughness: 0.0,
                    normal_variance: 0.0,
                },
                DirectionalInputValue::Interface {
                    eta_a: f32::MIN_POSITIVE,
                    eta_b: f32::MAX,
                    roughness: 0.0,
                    normal_variance: 0.0,
                },
                DirectionalInputValue::Interface {
                    eta_a: 1.3,
                    eta_b: 1.6,
                    roughness: f32::NAN,
                    normal_variance: 0.0,
                },
                DirectionalInputValue::Interface {
                    eta_a: 1.3,
                    eta_b: 1.6,
                    roughness: -0.01,
                    normal_variance: 0.0,
                },
                DirectionalInputValue::Interface {
                    eta_a: 1.3,
                    eta_b: 1.6,
                    roughness: 1.01,
                    normal_variance: 0.0,
                },
            ],
            DirectionalInputValue::Medium { .. } => alloc::vec![
                DirectionalInputValue::Medium {
                    absorption: [-0.1, 0.0, 0.0],
                    thickness: 1.0
                },
                DirectionalInputValue::Medium {
                    absorption: [f32::MAX; 3],
                    thickness: f32::MAX
                },
                DirectionalInputValue::Medium {
                    absorption: [0.1; 3],
                    thickness: -1.0
                },
            ],
        };
        for value in bad_values {
            assert!(data.set_input(slot.node, value).is_err());
            assert_eq!(data, before);
        }
    }
    assert!(data
        .set_input(
            OpticalNodeId::new(u32::MAX),
            DirectionalInputValue::Scalar(0.5)
        )
        .is_err());
    assert_eq!(data, before);
}

#[test]
fn renumbered_graphs_require_their_own_owner_layout_without_fragmenting_source() {
    let original = program();
    let layout = DirectionalParameterLayout::compile(&original).unwrap();
    let weight = original
        .nodes()
        .iter()
        .find(|n| matches!(n.op, OpticalOp::ScalarConstant { .. }))
        .unwrap()
        .id;
    for all in [false, true] {
        let id = |node: OpticalNodeId| {
            if all || node == weight {
                OpticalNodeId::new(node.get() + 1000)
            } else {
                node
            }
        };
        let renamed = OpticalGraph::new(
            original
                .nodes()
                .iter()
                .map(|n| {
                    OpticalNode::new(
                        id(n.id),
                        match n.op {
                            OpticalOp::Mix { a, b, weight } => OpticalOp::Mix {
                                a: id(a),
                                b: id(b),
                                weight: id(weight),
                            },
                            OpticalOp::Coverage { surface, mask } => OpticalOp::Coverage {
                                surface: id(surface),
                                mask: id(mask),
                            },
                            OpticalOp::Layer {
                                top,
                                bottom,
                                interface,
                                medium,
                            } => OpticalOp::Layer {
                                top: id(top),
                                bottom: id(bottom),
                                interface: id(interface),
                                medium: id(medium),
                            },
                            ref op => op.clone(),
                        },
                    )
                })
                .collect(),
            id(original.root()),
        )
        .unwrap()
        .admit(Default::default())
        .unwrap();
        assert_eq!(
            original.hash(),
            renamed.hash(),
            "author IDs are not executable identity"
        );
        assert!(!layout.matches(&renamed));
        assert_eq!(
            compile_bound_directional_response_body(&renamed, &layout),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
        let renamed_layout = DirectionalParameterLayout::compile(&renamed).unwrap();
        assert_eq!(layout.hash(), renamed_layout.hash());
        assert_eq!(
            compile_bound_directional_response_body(&original, &layout).unwrap(),
            compile_bound_directional_response_body(&renamed, &renamed_layout).unwrap()
        );
    }
}
