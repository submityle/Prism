use super::*;
use crate::{evaluate_principled_direct_channels, ShadingQuality};
use prism_render_material::OpticalGraphBuilder;

struct Provider {
    terminals: Vec<(u64, LayeredTerminal)>,
}
impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        self.terminals
            .iter()
            .find(|(id, _)| *id == hash)
            .map(|(_, t)| *t)
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn context() -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(0.0001),
    }
}
fn light() -> DirectLightSample {
    DirectLightSample {
        direction: [0.0, 0.0, 1.0],
        illuminance: [1.0; 3],
        visibility: 1.0,
    }
}
fn terminal(surface: SurfaceSample, beam_transmittance: [f32; 3]) -> LayeredTerminal {
    LayeredTerminal {
        surface,
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance,
    }
}
fn clear() -> LayeredTerminal {
    terminal(
        SurfaceSample {
            base_weight: 0.0,
            ..Default::default()
        },
        [1.0; 3],
    )
}
fn layer(absorption: [f32; 3], thickness: f32, ior: f32) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = b.interface(1.0, ior).unwrap();
    let medium = b.medium(absorption, thickness).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap()
}
fn provider(top: LayeredTerminal, bottom: LayeredTerminal) -> Provider {
    Provider {
        terminals: vec![(1, top), (2, bottom)],
    }
}
fn eval(
    program: &CompiledLayeredResponse,
    p: &Provider,
    ctx: &LayeredShadingContext,
    l: DirectLightSample,
) -> ResponseOutput {
    let mut w = program.workspace();
    program.prepare(&mut w, p, ctx).unwrap();
    program
        .evaluate_direct(&mut w, l, &ShadingQuality::High.budget())
        .unwrap()
}
fn near(actual: [f32; 3], expected: [f32; 3]) {
    for c in 0..3 {
        assert!(
            (actual[c] - expected[c]).abs() < 1.0e-5,
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn neutral_top_keeps_the_full_openpbr_bottom_and_its_own_frame() {
    let program = layer([0.0; 3], 0.0, 1.0);
    let mut sample = SurfaceSample::default();
    sample.base_color = [0.4, 0.2, 0.1];
    sample.clearcoat = 0.3;
    sample.sheen = 0.2;
    sample.anisotropy = 0.4;
    sample.subsurface = 0.1;
    let mut bottom = terminal(sample, [0.0; 3]);
    bottom.normal = [0.0, 0.6, 0.8];
    let ctx = context();
    let p = provider(clear(), bottom);
    let actual = eval(&program, &p, &ctx, light());
    let frame = ShadingFrame {
        normal: bottom.normal,
        bitangent: [0.0, 0.8, -0.6],
        ..ctx.frame
    };
    near(
        actual.direct,
        evaluate_principled_direct_channels(sample, frame, light()).direct,
    );
}

#[test]
fn absorption_uses_separate_incident_and_exit_paths() {
    let program = layer([0.1, 0.4, 0.9], 0.7, 1.0);
    let p = provider(clear(), terminal(SurfaceSample::default(), [0.0; 3]));
    let l = DirectLightSample {
        direction: [0.6, 0.0, 0.8],
        ..light()
    };
    let actual = eval(&program, &p, &context(), l);
    let base =
        evaluate_principled_direct_channels(p.terminals[1].1.surface, context().frame, l).direct;
    let expected = core::array::from_fn(|c| {
        base[c] * (-[0.1_f32, 0.4, 0.9][c] * 0.7 * (1.0 + 1.0 / 0.8)).exp()
    });
    near(actual.direct, expected);
}

#[test]
fn roughness_and_normal_change_each_layer_highlight_independently() {
    let program = layer([0.0; 3], 0.0, 1.0);
    let gloss = terminal(
        SurfaceSample {
            metallic: 1.0,
            perceptual_roughness: 0.1,
            ..Default::default()
        },
        [0.0; 3],
    );
    let mut rough = gloss;
    rough.surface.perceptual_roughness = 0.65;
    let black = terminal(
        SurfaceSample {
            base_weight: 0.0,
            ..Default::default()
        },
        [0.0; 3],
    );
    let a = eval(&program, &provider(gloss, black), &context(), light());
    let b = eval(&program, &provider(rough, black), &context(), light());
    assert!(a.direct[0] > b.direct[0] * 10.0);
    let mut tilted = gloss;
    tilted.normal = [0.0, 0.6, 0.8];
    let c = eval(&program, &provider(tilted, black), &context(), light());
    assert!(a.direct[0] > c.direct[0] * 10.0);
}

#[test]
fn emission_exits_once_and_is_not_added_for_each_light() {
    let program = layer([0.5; 3], 2.0, 1.0);
    let bottom = terminal(
        SurfaceSample {
            emissive: [1.0, 2.0, 3.0],
            ..Default::default()
        },
        [0.0; 3],
    );
    let p = provider(clear(), bottom);
    let mut w = program.workspace();
    program.prepare(&mut w, &p, &context()).unwrap();
    let budget = ShadingQuality::High.budget();
    for _ in 0..3 {
        assert_eq!(
            program
                .evaluate_direct(&mut w, light(), &budget)
                .unwrap()
                .emission,
            [0.0; 3]
        );
    }
    near(
        program.emission(&mut w, &budget).unwrap().emission,
        [
            (-1.0_f32).exp(),
            2.0 * (-1.0_f32).exp(),
            3.0 * (-1.0_f32).exp(),
        ],
    );
}

#[test]
fn total_internal_reflection_and_geometry_backfaces_close_the_path() {
    assert_eq!(interface_beam(0.5, 1.0 / 1.5, [0.0; 3], 0.0), [0.0; 3]);
    let program = layer([0.0; 3], 0.0, 1.0);
    let mut bottom = terminal(SurfaceSample::default(), [0.0; 3]);
    bottom.normal = [0.0, 0.8, -0.6];
    let l = DirectLightSample {
        direction: [0.0, 0.0, -1.0],
        ..light()
    };
    assert_eq!(
        eval(&program, &provider(clear(), bottom), &context(), l).direct,
        [0.0; 3]
    );
}

#[test]
fn failed_prepare_invalidates_previous_values_and_workspace_is_program_owned() {
    let program = layer([0.0; 3], 0.0, 1.0);
    let mut w = program.workspace();
    let p = provider(clear(), terminal(SurfaceSample::default(), [0.0; 3]));
    program.prepare(&mut w, &p, &context()).unwrap();
    let mut bad = p;
    bad.terminals[0].1.surface.emissive[1] = f32::NAN;
    assert!(matches!(
        program.prepare(&mut w, &bad, &context()),
        Err(LayeredEvaluationError::InvalidTerminal(_))
    ));
    assert_eq!(
        program
            .emission(&mut w, &ShadingQuality::High.budget())
            .unwrap_err(),
        LayeredEvaluationError::NotPrepared
    );
    let other = layer([0.1; 3], 0.0, 1.0);
    assert_eq!(
        other.prepare(&mut w, &bad, &context()).unwrap_err(),
        LayeredEvaluationError::WorkspaceMismatch
    );
}

#[test]
fn layer_order_is_not_commutative() {
    let program = layer([0.0; 3], 0.0, 1.0);
    let a = terminal(
        SurfaceSample {
            base_color: [0.9, 0.1, 0.1],
            ..Default::default()
        },
        [0.1; 3],
    );
    let b = terminal(
        SurfaceSample {
            base_color: [0.1, 0.1, 0.9],
            ..Default::default()
        },
        [0.4; 3],
    );
    let ab = eval(&program, &provider(a, b), &context(), light());
    let ba = eval(&program, &provider(b, a), &context(), light());
    assert!(ab.direct[0] > ba.direct[0]);
    assert!(ab.direct[2] < ba.direct[2]);
}

#[test]
fn mix_endpoints_and_coverage_remain_separate_from_optical_transport() {
    for weight in [0.0, 1.0] {
        let mut b = OpticalGraphBuilder::new();
        let schema = ClosureSchemaId::new(1);
        let a = b.surface_with_content_hash(schema, 1).unwrap();
        let z = b.surface_with_content_hash(schema, 2).unwrap();
        let w = b.scalar(weight).unwrap();
        let root = b.mix(a, z, w).unwrap();
        let mask = b.coverage_mask(0.3).unwrap();
        let root = b.coverage(root, mask).unwrap();
        let program =
            CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap();
        let a = terminal(
            SurfaceSample {
                base_color: [0.9, 0.1, 0.2],
                ..Default::default()
            },
            [0.0; 3],
        );
        let z = terminal(
            SurfaceSample {
                base_color: [0.2, 0.1, 0.9],
                ..Default::default()
            },
            [0.0; 3],
        );
        let actual = eval(&program, &provider(a, z), &context(), light());
        near(
            actual.direct,
            evaluate_principled_direct_channels(
                if weight == 0.0 { a.surface } else { z.surface },
                context().frame,
                light(),
            )
            .direct,
        );
        assert_eq!(actual.alpha, 0.3);
    }
}

#[test]
fn sample_integration_is_bounded_and_emission_is_light_count_independent() {
    let program = layer([0.0; 3], 0.0, 1.0);
    let bottom = terminal(
        SurfaceSample {
            emissive: [0.3, 0.6, 0.9],
            ..Default::default()
        },
        [0.0; 3],
    );
    let p = provider(clear(), bottom);
    let mut w = program.workspace();
    program.prepare(&mut w, &p, &context()).unwrap();
    let budget = ShadingQuality::High.budget();
    let once = program
        .integrate_direct_samples(&mut w, [light()], 2, &budget)
        .unwrap();
    let twice = program
        .integrate_direct_samples(&mut w, [light(), light()], 2, &budget)
        .unwrap();
    near(twice.direct, mul_scalar(once.direct, 2.0));
    near(twice.emission, once.emission);
    assert_eq!(
        program
            .integrate_direct_samples(&mut w, core::iter::repeat(light()), 2, &budget)
            .unwrap_err(),
        LayeredEvaluationError::SampleBudgetExceeded
    );
}

#[test]
fn cpu_resolve_adapter_preserves_geometry_inputs_and_rejects_unhandled_incident_fields() {
    use crate::{
        CpuResponseContext, CpuResponseEvaluator, DirectionalLight, LightingEnvironment,
        SurfaceReconstructionFlags, SurfaceSampleGeometry,
    };
    use prism_render_material::{MaterialExecutionTables, ProgramId, ShadingPlan};
    struct CheckedProvider(Provider);
    impl LayeredSurfaceProvider for CheckedProvider {
        fn terminal(
            &self,
            s: ClosureSchemaId,
            h: u64,
            c: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            assert_eq!(c.uv, [0.25, 0.75]);
            assert_eq!(c.uv_footprint_area, Some(0.01));
            assert_eq!(c.uv_footprint, None);
            self.0.terminal(s, h, c)
        }
        fn parameter_blend(
            &self,
            _: &OpticalProgram,
            _: OpticalNodeId,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            None
        }
    }
    let program = layer([0.0; 3], 0.0, 1.0);
    let bottom = terminal(SurfaceSample::default(), [0.0; 3]);
    let adapter = AnalyticLayeredCpuResponse::new(
        program,
        CheckedProvider(provider(clear(), bottom)),
        ShadingQuality::High.budget(),
        4,
    );
    let tables = MaterialExecutionTables::builtin();
    let binding = tables.binding_for_plan(&ShadingPlan::default()).unwrap();
    let directional = [DirectionalLight {
        direction: light().direction,
        illuminance: [1.0; 3],
        visibility: 1.0,
    }];
    let geometry = SurfaceSampleGeometry {
        position: [0.0; 3],
        normal: context().geometry_normal,
        tangent: context().frame.tangent,
        bitangent: context().frame.bitangent,
        uv: [0.25, 0.75],
        flags: SurfaceReconstructionFlags::default(),
        uv_footprint: 0.1,
        footprint_valid: 1,
    };
    let ctx = CpuResponseContext {
        program_id: ProgramId(42),
        binding,
        execution_generation: 1,
        surface: &bottom.surface,
        frame: context().frame,
        position: [0.0; 3],
        geometry,
        uv_footprint_area: 0.01,
        lighting: LightingEnvironment {
            directional: &directional,
            ..Default::default()
        },
        screen_space_ao: 1.0,
    };
    near(
        adapter.evaluate(ctx).unwrap().direct,
        evaluate_principled_direct_channels(bottom.surface, context().frame, light()).direct,
    );
    let invalid = CpuResponseContext {
        lighting: LightingEnvironment {
            ambient: [0.1; 3],
            ..ctx.lighting
        },
        ..ctx
    };
    assert_eq!(
        adapter.evaluate(invalid).unwrap_err(),
        crate::CpuResponseError::EvaluationFailed
    );
}
