//! Exterior medium: the camera-side IOR and Beer path outside the stack.
//!
//! The exterior is program metadata rather than an `OpticalOp`, so these tests
//! pin both halves of that contract: an undeclared or vacuum exterior is
//! bit-for-bit identical to today's relative evaluation, and a declared one
//! changes exactly the outermost ratio plus one explicit Beer attenuation.

use super::*;
use prism_render_material::ExteriorMedium;

fn exterior_layer(
    absorption: [f32; 3],
    thickness: f32,
    eta_a: f32,
    eta_b: f32,
    roughness: Option<f32>,
    exterior: Option<ExteriorMedium>,
) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    if let Some(exterior) = exterior {
        b.set_exterior_medium(exterior).unwrap();
    }
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = match roughness {
        Some(roughness) => b.rough_interface(eta_a, eta_b, roughness).unwrap(),
        None => b.interface(eta_a, eta_b).unwrap(),
    };
    let medium = b.medium(absorption, thickness).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap()
}

fn exterior_layer_error(
    eta_a: f32,
    eta_b: f32,
    exterior: ExteriorMedium,
) -> Result<CompiledLayeredResponse, LayeredEvaluationError> {
    let mut b = OpticalGraphBuilder::new();
    b.set_exterior_medium(exterior).unwrap();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = b.interface(eta_a, eta_b).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap())
}

fn shading_terminal(base_color: [f32; 3]) -> LayeredTerminal {
    terminal(
        SurfaceSample {
            base_color,
            specular_weight: 0.0,
            ..Default::default()
        },
        [1.0; 3],
    )
}

fn paired() -> Provider {
    provider(clear(), shading_terminal([0.2, 0.5, 0.8]))
}

fn emission(
    program: &CompiledLayeredResponse,
    p: &Provider,
    ctx: &LayeredShadingContext,
) -> [f32; 3] {
    let mut w = program.workspace();
    program.prepare(&mut w, p, ctx).unwrap();
    program
        .emission(&mut w, &LobeSampleBudget::default())
        .unwrap()
        .emission
}

#[test]
fn vacuum_exterior_is_bit_identical_to_an_undeclared_one() {
    let interior = ([0.05f32, 0.1, 0.2], 0.3f32);
    let legacy = exterior_layer(interior.0, interior.1, 1.0, 1.5, None, None);
    let vacuum = exterior_layer(
        interior.0,
        interior.1,
        1.0,
        1.5,
        None,
        Some(ExteriorMedium::VACUUM),
    );
    let p = paired();
    for view in [
        [0.0f32, 0.0, 1.0],
        [0.6, 0.0, 0.8],
        [0.3, 0.4, 0.866_025_4],
    ] {
        for direction in [[0.0f32, 0.0, 1.0], [-0.6, 0.0, 0.8], [0.5, 0.5, 0.707_106_77]] {
            let mut ctx = context();
            ctx.frame.view = view;
            let l = DirectLightSample {
                direction,
                ..light()
            };
            let a = eval(&legacy, &p, &ctx, l);
            let b = eval(&vacuum, &p, &ctx, l);
            assert_eq!(a.direct, b.direct, "view {view:?} light {direction:?}");
            assert_eq!(a.transmission, b.transmission);
            assert_eq!(a.alpha, b.alpha);
            assert_eq!(emission(&legacy, &p, &ctx), emission(&vacuum, &p, &ctx));
        }
    }
}

#[test]
fn exterior_ior_only_replaces_the_outermost_relative_ratio() {
    let exterior = ExteriorMedium::new(1.4, [0.0; 3], 0.0).unwrap();
    let with_exterior = exterior_layer([0.0; 3], 0.0, 1.4, 1.6, None, Some(exterior));
    // The same physical boundary expressed as an explicit relative ratio: a
    // stack that keeps assuming vacuum would instead evaluate eta = 1.6.
    let relative = exterior_layer([0.0; 3], 0.0, 1.0, 1.6 / 1.4, None, None);
    let assumed_vacuum = exterior_layer([0.0; 3], 0.0, 1.0, 1.6, None, None);
    let p = paired();
    let mut ctx = context();
    ctx.frame.view = [0.5, 0.0, 0.866_025_4];
    let l = DirectLightSample {
        direction: [-0.4, 0.0, 0.916_515_1],
        ..light()
    };
    let actual = eval(&with_exterior, &p, &ctx, l);
    near(actual.direct, eval(&relative, &p, &ctx, l).direct);
    let naive = eval(&assumed_vacuum, &p, &ctx, l);
    assert!(
        (actual.direct[0] - naive.direct[0]).abs() > 1.0e-4,
        "the exterior must not be silently equivalent to assuming vacuum"
    );
    assert!(actual.transmission[0] <= 1.0 + 1.0e-6);
}

#[test]
fn exterior_ior_mismatch_is_an_explicit_error() {
    let exterior = ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap();
    match exterior_layer_error(1.0, 1.5, exterior) {
        Err(LayeredEvaluationError::ExteriorMediumMismatch {
            eta_a,
            exterior_ior,
            ..
        }) => {
            assert_eq!(eta_a, 1.0);
            assert_eq!(exterior_ior, 1.33);
        }
        other => panic!("expected an explicit exterior mismatch, got {other:?}"),
    }
    // Within the documented tolerance the ratio is accepted.
    assert!(exterior_layer_error(1.33, 1.5, exterior).is_ok());
    assert!(exterior_layer_error(1.33_001, 1.5, exterior).is_ok());
}

#[test]
fn exterior_absorption_attenuates_every_exiting_channel_by_beer() {
    let absorption = [0.2f32, 0.4, 0.8];
    let thickness = 0.75f32;
    let interior = ([0.05f32, 0.1, 0.2], 0.3f32);
    let legacy = exterior_layer(interior.0, interior.1, 1.0, 1.5, None, None);
    let absorbing = exterior_layer(
        interior.0,
        interior.1,
        1.0,
        1.5,
        None,
        Some(ExteriorMedium::new(1.0, absorption, thickness).unwrap()),
    );
    // A declared-but-thickness-zero absorption is exactly lossless.
    let passive = exterior_layer(
        interior.0,
        interior.1,
        1.0,
        1.5,
        None,
        Some(ExteriorMedium::new(1.0, absorption, 0.0).unwrap()),
    );
    let p = paired();
    let mut ctx = context();
    ctx.frame.view = [0.4, 0.0, 0.916_515_1];
    let l = DirectLightSample {
        direction: [0.0, 0.3, 0.953_939_3],
        ..light()
    };
    let base = eval(&legacy, &p, &ctx, l);
    let clear = eval(&passive, &p, &ctx, l);
    assert_eq!(base.direct, clear.direct);
    assert_eq!(base.transmission, clear.transmission);
    let attenuated = eval(&absorbing, &p, &ctx, l);
    let beam: [f32; 3] = core::array::from_fn(|channel| {
        (-absorption[channel] * thickness).exp()
    });
    near(attenuated.direct, mul(base.direct, beam));
    near(attenuated.transmission, mul(base.transmission, beam));
    near(
        base.direct,
        mul(
            attenuated.direct,
            core::array::from_fn(|c| 1.0 / beam[c]),
        ),
    );
}

#[test]
fn exterior_absorption_is_monotonic_and_bounded() {
    let absorption = [0.5f32, 1.0, 2.0];
    let p = paired();
    let mut ctx = context();
    ctx.frame.view = [0.3, 0.0, 0.953_939_3];
    let l = DirectLightSample {
        direction: [-0.2, 0.0, 0.979_795_9],
        ..light()
    };
    let mut previous = [f32::INFINITY; 3];
    for thickness in [0.0f32, 0.1, 0.5, 1.0, 4.0] {
        let program = exterior_layer(
            [0.02, 0.04, 0.08],
            0.2,
            1.0,
            1.4,
            None,
            Some(ExteriorMedium::new(1.0, absorption, thickness).unwrap()),
        );
        let output = eval(&program, &p, &ctx, l);
        for channel in 0..3 {
            let value = output.direct[channel];
            assert!(value.is_finite() && value >= 0.0, "thickness {thickness}");
            assert!(
                value <= previous[channel] + 1.0e-6,
                "thickness {thickness} channel {channel}: {value} > {}",
                previous[channel]
            );
            assert!(output.transmission[channel] <= 1.0 + 1.0e-6);
            previous[channel] = value;
        }
    }
}

#[test]
fn runtime_interface_override_that_disagrees_with_the_exterior_is_rejected() {
    let exterior = ExteriorMedium::new(1.4, [0.0; 3], 0.0).unwrap();
    let mut b = OpticalGraphBuilder::new();
    b.set_exterior_medium(exterior).unwrap();
    let schema = ClosureSchemaId::new(7);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = b.rough_interface(1.4, 1.6, 0.3).unwrap();
    let interface_id = interface.node_id();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let compiled = CompiledLayeredResponse::compile(program.clone()).unwrap();
    let layout = Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
    let terminal_input = prism_render_material::directional_codegen::DirectionalOpticalTerminal::new(
        Default::default(),
        [0.7; 3],
    )
    .unwrap();
    let mut block = DirectionalParameterBlock::new(layout, vec![terminal_input; 2]).unwrap();
    let p = paired();
    let mut workspace = compiled.workspace();
    block
        .set_input(
            interface_id,
            DirectionalInputValue::Interface {
                eta_a: 1.0,
                eta_b: 1.6,
                roughness: 0.3,
                normal_variance: 0.0,
            },
        )
        .unwrap();
    let error = compiled
        .prepare_with_inputs(&mut workspace, &p, &context(), &block)
        .unwrap_err();
    assert!(matches!(
        error,
        LayeredEvaluationError::ExteriorMediumMismatch { eta_a, exterior_ior, .. }
            if eta_a == 1.0 && exterior_ior == 1.4
    ));
    block
        .set_input(
            interface_id,
            DirectionalInputValue::Interface {
                eta_a: 1.4,
                eta_b: 1.6,
                roughness: 0.3,
                normal_variance: 0.0,
            },
        )
        .unwrap();
    compiled
        .prepare_with_inputs(&mut workspace, &p, &context(), &block)
        .unwrap();
    let l = light();
    let overridden = compiled
        .evaluate_direct(&mut workspace, l, &ShadingQuality::High.budget())
        .unwrap();
    let mut defaults = compiled.workspace();
    compiled.prepare(&mut defaults, &p, &context()).unwrap();
    let default = compiled
        .evaluate_direct(&mut defaults, l, &ShadingQuality::High.budget())
        .unwrap();
    assert_eq!(overridden.direct, default.direct);
}

#[test]
fn rough_exterior_stack_stays_finite_and_physically_bounded() {
    let exterior = ExteriorMedium::new(1.33, [0.1, 0.2, 0.4], 0.5).unwrap();
    let mut b = OpticalGraphBuilder::new();
    b.set_exterior_medium(exterior).unwrap();
    let schema = ClosureSchemaId::new(1);
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let mut stack = bottom;
    // Top-down rows: index 0 is closest to the camera, so it is wrapped last and
    // its `eta_a` is the exterior IOR.
    for (index, (eta_a, eta_b)) in [(1.33f32, 1.5f32), (1.5, 1.2)].into_iter().rev().enumerate() {
        let top = b
            .surface_with_content_hash(schema, 10 + index as u64)
            .unwrap();
        let interface = b.rough_interface(eta_a, eta_b, 0.35).unwrap();
        let medium = b.medium([0.05, 0.02, 0.01], 0.15).unwrap();
        stack = b.layer(top, stack, interface, medium).unwrap();
    }
    let program = CompiledLayeredResponse::compile(b.finish(stack, Default::default()).unwrap())
        .unwrap();
    let top = shading_terminal([0.3, 0.4, 0.5]);
    let bottom_terminal = terminal(
        SurfaceSample {
            base_color: [0.2, 0.5, 0.8],
            specular_weight: 0.0,
            ..Default::default()
        },
        [1.0; 3],
    );
    struct Local(LayeredTerminal, LayeredTerminal);
    impl LayeredSurfaceProvider for Local {
        fn terminal(
            &self,
            _: ClosureSchemaId,
            hash: u64,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            if hash == 2 {
                Some(self.1)
            } else {
                Some(self.0)
            }
        }
        fn parameter_blend(
            &self,
            _: &OpticalProgram,
            _: OpticalNodeId,
            _: Option<&DirectionalParameterBlock>,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            None
        }
    }
    let p = Local(top, bottom_terminal);
    for view in [[0.0f32, 0.0, 1.0], [0.5, 0.0, 0.866], [0.3, 0.4, 0.866]] {
        for direction in [[0.0f32, 0.0, 1.0], [-0.5, 0.0, 0.866], [0.4, 0.4, 0.825]] {
            let mut ctx = context();
            ctx.frame.view = view;
            let mut workspace = program.workspace();
            program.prepare(&mut workspace, &p, &ctx).unwrap();
            let output = program
                .evaluate_direct(
                    &mut workspace,
                    DirectLightSample {
                        direction,
                        ..light()
                    },
                    &ShadingQuality::High.budget(),
                )
                .unwrap();
            for channel in 0..3 {
                assert!(output.direct[channel].is_finite() && output.direct[channel] >= 0.0);
                assert!(
                    output.transmission[channel].is_finite()
                        && output.transmission[channel] >= 0.0
                        && output.transmission[channel] <= 1.0 + 1.0e-5
                );
                assert!(
                    output.direct[channel] <= 16.0,
                    "reflection stays bounded and energy conserving"
                );
            }
            assert!((0.0..=1.0).contains(&output.alpha));
        }
    }
}
