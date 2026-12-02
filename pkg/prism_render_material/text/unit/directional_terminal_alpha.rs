//! Static optical terminals validate alpha before deriving geometric coverage.
use super::*;

#[test]
fn terminal_alpha_is_validated_before_multiplication_in_both_compilers() {
    assert_eq!(terminal_geometry_coverage(0.5, 0.25), Ok(0.125));
    for (opacity, alpha) in [
        (0.0, f32::NAN),
        (0.0, f32::INFINITY),
        (0.0, 1.25),
        (0.0, -0.1),
        (-0.1, 0.0),
        (1.25, 0.0),
        (f32::NAN, 0.0),
    ] {
        assert_eq!(
            terminal_geometry_coverage(opacity, alpha),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
        let mut invalid = terminal();
        invalid.parameters.geometry_opacity = opacity;
        invalid.parameters.base_color[3] = alpha;
        assert_eq!(
            compile_directional_optical_response_body(&graph(0), &|_, _| Some(invalid)),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
        assert_eq!(
            compile_directional_optical_coverage_body(&graph(0), &|_, _| Some(invalid)),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
    }
}

#[test]
fn static_response_and_coverage_retain_fractional_terminal_alpha() {
    let mut t = terminal();
    t.parameters.geometry_opacity = 0.5;
    t.parameters.base_color[3] = 0.25;
    let resolver = |_, _| Some(t);
    for body in [
        compile_directional_optical_response_body(&graph(0), &resolver).unwrap(),
        compile_directional_optical_coverage_body(&graph(0), &resolver).unwrap(),
    ] {
        assert_eq!(body.matches("let layer_c0=0.125;").count(), 1);
        assert_eq!(body.matches("let layer_c1=0.125;").count(), 1);
    }
    let program = graph(0);
    let layout = alloc::sync::Arc::new(
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap(),
    );
    let mut block = crate::directional_parameters::DirectionalParameterBlock::new(
        layout,
        vec![t; t_count(&program)],
    )
    .unwrap();
    let before = block.pack();
    let mut bad = t;
    bad.parameters.geometry_opacity = 0.0;
    bad.parameters.base_color[3] = 2.0;
    assert!(block.set_terminal(0, bad).is_err());
    assert_eq!(block.pack(), before);
}

fn t_count(program: &OpticalProgram) -> usize {
    program
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, OpticalOp::SurfaceClosure { .. }))
        .count()
}
