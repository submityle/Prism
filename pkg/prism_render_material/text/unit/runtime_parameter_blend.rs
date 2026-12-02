//! Runtime parameter blending preserves payload semantics and bounded topology.

use super::*;
use crate::{
    directional_parameters::{
        DirectionalInputValue, DirectionalParameterBlock, DirectionalParameterLayout,
    },
    OpticalGraphBuilder,
};

fn graph(value: f32, nested: bool) -> (OpticalProgram, OpticalNodeId) {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(value).unwrap();
    let mixed = b.parameter_blend(a, z, w).unwrap();
    let root = if nested {
        let third = b.surface_with_content_hash(schema, 3).unwrap();
        b.parameter_blend(mixed, third, w).unwrap()
    } else {
        mixed
    };
    (b.finish(root, Default::default()).unwrap(), w.node_id())
}

/// Unknown schema laws are rejected. An explicitly declared dense schema only
/// stores leaves; dependency changes and runtime weights remain source stable.
#[test]
fn runtime_blend_requires_schema_and_never_freezes_a_computed_terminal() {
    let (program, weight) = graph(0.25, false);
    assert!(DirectionalParameterLayout::compile(&program).is_err());
    assert!(DirectionalParameterLayout::compile_with_blend_schemas(
        &program,
        &[ClosureSchemaId::new(8)]
    )
    .is_err());
    let layout = alloc::sync::Arc::new(
        DirectionalParameterLayout::compile_with_blend_schemas(
            &program,
            &[ClosureSchemaId::new(7)],
        )
        .unwrap(),
    );
    assert_eq!(layout.slots().len(), 2);
    let source = compile_bound_directional_response_body(&program, &layout).unwrap();
    assert_eq!(
        source.matches("=prism_layer_prepare(").count(),
        1,
        "parameter-only leaves must not prepare BSDFs"
    );
    assert_eq!(source.matches("=prism_layer_direct(").count(), 1);
    let terminal = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let mut block =
        DirectionalParameterBlock::new(layout.clone(), alloc::vec![terminal; 2]).unwrap();
    let old = block.pack();
    block
        .set_input(weight, DirectionalInputValue::Scalar(0.8))
        .unwrap();
    let mut changed = terminal;
    changed.parameters.emission_luminance = 4.0;
    block.set_terminal(0, changed).unwrap();
    assert_ne!(old, block.pack());
    assert_eq!(
        source,
        compile_bound_directional_response_body(&program, &layout).unwrap()
    );
    let (new_defaults, _) = graph(0.8, false);
    let other = DirectionalParameterLayout::compile_with_blend_schemas(
        &new_defaults,
        &[ClosureSchemaId::new(7)],
    )
    .unwrap();
    assert_eq!(
        source,
        compile_bound_directional_response_body(&new_defaults, &other).unwrap()
    );
}

/// Nested blends remain parameter DAG operations and cannot turn into
/// independently editable, stale preblended payloads or extra lighting arms.
#[test]
fn nested_parameter_blends_only_light_the_final_resolved_payload() {
    let (program, _) = graph(0.25, true);
    let layout = DirectionalParameterLayout::compile_with_blend_schemas(
        &program,
        &[ClosureSchemaId::new(7)],
    )
    .unwrap();
    assert_eq!(layout.slots().len(), 3);
    let source = compile_bound_directional_response_body(&program, &layout).unwrap();
    assert_eq!(source.matches("=prism_layer_prepare(").count(), 1);
    assert_eq!(source.matches("=prism_layer_direct(").count(), 1);
    assert!(source.len() < 64 * 1024);
}

/// Nonlinear derived quantities must be evaluated after interpolation. The
/// product of blended emission color/luminance differs from mixed radiance.
#[test]
fn openpbr_payload_blend_preserves_endpoints_and_nonlinear_source_evaluation() {
    let mut a = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let mut b = a;
    a.parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
    a.parameters.emission_luminance = 1.0;
    a.parameters.specular_roughness = 0.2;
    b.parameters.emission_color = [0.0, 1.0, 0.0, 1.0];
    b.parameters.emission_luminance = 4.0;
    b.parameters.specular_roughness = 0.8;
    b.normal = [0.6, 0.0, 0.8];
    assert_eq!(blend_openpbr_terminals(a, b, 0.0).unwrap(), a);
    assert_eq!(blend_openpbr_terminals(a, b, 1.0).unwrap(), b);
    let result = blend_openpbr_terminals(a, b, 0.5).unwrap();
    assert_eq!(result.parameters.specular_roughness, 0.5);
    assert_eq!(
        result.parameters.emission_color[0] * result.parameters.emission_luminance,
        1.25
    );
    assert_eq!(
        result.parameters.emission_color[1] * result.parameters.emission_luminance,
        1.25
    );
    assert!((result.normal.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(
        result
            .normal
            .iter()
            .zip(result.tangent)
            .map(|(a, b)| a * b)
            .sum::<f32>()
            .abs()
            < 1e-6
    );
    b.parameters.thin_walled = 1.0;
    assert!(blend_openpbr_terminals(a, b, 0.5).is_err());
    assert_eq!(blend_openpbr_terminals(a, b, 1.0).unwrap(), b);
    b.parameters.thin_walled = 0.0;
    b.normal = [0.0, 0.0, -1.0];
    assert!(blend_openpbr_terminals(a, b, 0.5).is_err());
    assert!(blend_openpbr_terminals(a, b, f32::NAN).is_err());
}

/// Unit versus scaled representations of the same two frames must produce
/// the same physical blend; vector length is not another material weight.
#[test]
fn frame_representation_scale_cannot_bias_parameter_blending() {
    let a = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let mut b = a;
    b.normal = [0.6, 0.0, 0.8];
    let baseline = blend_openpbr_terminals(a, b, 0.25).unwrap();
    let mut scaled = a;
    scaled.normal = scaled.normal.map(|v| v * 3.0);
    scaled.tangent = scaled.tangent.map(|v| v * 2.0);
    b.normal = b.normal.map(|v| v * 0.5);
    b.tangent = b.tangent.map(|v| v * 4.0);
    let result = blend_openpbr_terminals(scaled, b, 0.25).unwrap();
    for i in 0..3 {
        assert!((baseline.normal[i] - result.normal[i]).abs() < 1e-6);
        assert!((baseline.tangent[i] - result.tangent[i]).abs() < 1e-6);
    }
}
