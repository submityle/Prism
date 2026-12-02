use super::*;
use crate::{OpticalGraph, OpticalGraphBuilder, OpticalNode};
use alloc::{vec, vec::Vec};

fn terminal() -> DirectionalOpticalTerminal {
    DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.7; 3]).unwrap()
}

#[path = "../../text/unit/directional_terminal_alpha.rs"]
mod terminal_alpha_tests;

#[test]
fn coverage_entry_type_checks_without_any_lighting_or_brdf_helpers() {
    let program = graph(0);
    let coverage =
        compile_directional_optical_coverage_body(&program, &|_, _| Some(terminal())).unwrap();
    assert_eq!(
        coverage,
        compile_directional_optical_coverage_body(&graph(100), &|_, _| Some(terminal())).unwrap()
    );
    for forbidden in [
        "lighting",
        "prism_layer_prepare",
        "prism_layer_direct",
        "prism_layer_interface_beam",
        "layer_response",
    ] {
        assert!(
            !coverage.contains(forbidden),
            "coverage must not depend on {forbidden}"
        );
    }
    let source = format!("{}\n{}\nfn coverage(surface:RegisteredSurfaceData,custom:RegisteredCustomData)->RegisteredOpticalCoverage {{\n{coverage}\n}}", crate::response_source::RESPONSE_FUNCTION_ABI, crate::OPTICAL_RESPONSE_ABI);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn bound_coverage_uses_the_same_layout_and_rejects_different_authored_owners() {
    let program = graph(0);
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let source = compile_bound_directional_coverage_body(&program, &layout).unwrap();
    assert!(source.contains("prism_layer_block_matches"));
    assert_eq!(source.matches("=prism_layer_sample(").count(), 2);
    for forbidden in [
        "lighting",
        "prism_layer_prepare",
        "prism_layer_direct",
        "prism_layer_interface_beam",
    ] {
        assert!(!source.contains(forbidden));
    }
    assert_eq!(
        compile_bound_directional_coverage_body(&graph(100), &layout),
        Err(OpticalCodegenError::InvalidTerminalPayload)
    );
}

fn graph(id_offset: u32) -> OpticalProgram {
    let id = |i| OpticalNodeId::new(i + id_offset);
    OpticalGraph::new(
        vec![
            OpticalNode::new(
                id(0),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 1,
                },
            ),
            OpticalNode::new(
                id(1),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 2,
                },
            ),
            OpticalNode::new(
                id(2),
                OpticalOp::Interface {
                    eta_a: 1.0,
                    eta_b: 1.5,
                },
            ),
            OpticalNode::new(
                id(3),
                OpticalOp::Medium {
                    absorption: [0.1, 0.2, 0.3],
                    thickness: 1.0e-12,
                },
            ),
            OpticalNode::new(
                id(4),
                OpticalOp::Layer {
                    top: id(0),
                    bottom: id(1),
                    interface: id(2),
                    medium: id(3),
                },
            ),
        ],
        id(4),
    )
    .unwrap()
    .admit(Default::default())
    .unwrap()
}

#[test]
fn canonical_executable_ignores_source_ids_and_preserves_small_coefficients() {
    let resolver = |_, _| Some(terminal());
    let first = compile_directional_optical_response_body(&graph(0), &resolver).unwrap();
    let renamed = compile_directional_optical_response_body(&graph(100), &resolver).unwrap();
    assert_eq!(first, renamed);
    let mut changed = terminal();
    changed.parameters.specular_roughness = 0.37;
    assert_ne!(
        first,
        compile_directional_optical_response_body(&graph(0), &|_, _| Some(changed)).unwrap()
    );
    assert!(
        first.contains("1e-12"),
        "small optical lengths must survive emission"
    );
}

#[test]
fn exact_schema_is_required_even_with_matching_content_hash() {
    let result = compile_directional_optical_response_body(&graph(0), &|schema, hash| {
        (schema == ClosureSchemaId::new(99) && hash == 1).then(terminal)
    });
    assert!(matches!(result, Err(OpticalCodegenError::MissingTerminal {
        schema, content_hash: 1, ..
    }) if schema == ClosureSchemaId::new(7)));
}

#[test]
fn rejects_nonfinite_frames_invalid_transport_and_unbound_lobes() {
    let mut cases = Vec::new();
    let mut t = terminal();
    t.normal = [0.0; 3];
    cases.push(t);
    let mut t = terminal();
    t.tangent = t.normal;
    cases.push(t);
    let mut t = terminal();
    t.normal[0] = f32::NAN;
    cases.push(t);
    let mut t = terminal();
    t.parameters.specular_roughness = f32::INFINITY;
    cases.push(t);
    let mut t = terminal();
    t.beam_transmittance[0] = -0.1;
    cases.push(t);
    let mut t = terminal();
    t.parameters.geometry_opacity = 1.1;
    cases.push(t);
    let mut t = terminal();
    t.parameters.index_of_refraction = 0.0;
    cases.push(t);
    let mut t = terminal();
    t.parameters.measured_weight = 0.5;
    cases.push(t);
    let mut t = terminal();
    t.parameters.glint_weight = 0.5;
    cases.push(t);
    for terminal in cases {
        assert_eq!(
            compile_directional_optical_response_body(&graph(0), &|_, _| Some(terminal)),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
    }
}

#[test]
fn parameter_blend_requires_parameter_domain_evaluator() {
    let mut b = OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 2)
        .unwrap();
    let w = b.scalar(0.5).unwrap();
    let root = b.parameter_blend(a, z, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    assert!(matches!(
        compile_directional_optical_response_body(&program, &|_, _| Some(terminal())),
        Err(OpticalCodegenError::ParameterBlendUnavailable { .. })
    ));
}

#[test]
fn admitted_graph_cannot_bypass_executable_source_budget() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    let w = b.scalar(0.5).unwrap();
    for hash in 2..=28 {
        let a = b.surface_with_content_hash(schema, hash).unwrap();
        root = b.mix(root, a, w).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    assert_eq!(
        compile_directional_optical_response_body(&program, &|_, _| Some(terminal())),
        Err(OpticalCodegenError::SourceTooLarge)
    );
}
