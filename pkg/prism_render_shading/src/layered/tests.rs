use super::*;
#[path = "../../text/unit/layered_transport.rs"]
mod transport;
use crate::{evaluate_principled_direct_channels, ShadingQuality};
use prism_render_material::{
    directional_codegen::DirectionalOpticalTerminal,
    directional_parameters::DirectionalParameterLayout, OpticalGraph, OpticalGraphBuilder,
};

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
        _: Option<&DirectionalParameterBlock>,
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

#[derive(Clone, Copy)]
struct OpticalInputs {
    weight: f32,
    coverage: f32,
    eta_a: f32,
    eta_b: f32,
    absorption: [f32; 3],
    thickness: f32,
}

impl Default for OpticalInputs {
    fn default() -> Self {
        Self {
            weight: 0.2,
            coverage: 0.8,
            eta_a: 1.0,
            eta_b: 1.2,
            absorption: [0.1, 0.2, 0.3],
            thickness: 0.5,
        }
    }
}

// Every source has two consumers. Source slots are interleaved with surface
// operations so a surface-op index cannot accidentally act as an input index.
fn shared_input_graph(values: OpticalInputs) -> (CompiledLayeredResponse, [OpticalNodeId; 4]) {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let weight = b.scalar(values.weight).unwrap();
    let mixed = b.mix(a, z, weight).unwrap();
    let mask = b.coverage_mask(values.coverage).unwrap();
    let covered_a = b.coverage(a, mask).unwrap();
    let covered_mix = b.coverage(mixed, mask).unwrap();
    let interface = b.interface(values.eta_a, values.eta_b).unwrap();
    let medium = b.medium(values.absorption, values.thickness).unwrap();
    let first = b.layer(covered_a, covered_mix, interface, medium).unwrap();
    let second = b.layer(covered_a, first, interface, medium).unwrap();
    let root = b.mix(first, second, weight).unwrap();
    (
        CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap(),
        [
            weight.node_id(),
            mask.node_id(),
            interface.node_id(),
            medium.node_id(),
        ],
    )
}

fn input_block(program: &CompiledLayeredResponse) -> DirectionalParameterBlock {
    let layout = Arc::new(DirectionalParameterLayout::compile(program.program()).unwrap());
    // Optical input preparation uses the provider, independently of these
    // unsampled terminal payloads in the material parameter block.
    let terminals = layout
        .slots()
        .iter()
        .map(|_| DirectionalOpticalTerminal::new(Default::default(), [1.0; 3]).unwrap())
        .collect();
    DirectionalParameterBlock::new(layout, terminals).unwrap()
}

fn set_inputs(
    block: &mut DirectionalParameterBlock,
    nodes: [OpticalNodeId; 4],
    values: OpticalInputs,
) {
    for (node, value) in nodes.into_iter().zip([
        DirectionalInputValue::Scalar(values.weight),
        DirectionalInputValue::Coverage(values.coverage),
        DirectionalInputValue::Interface {
            eta_a: values.eta_a,
            eta_b: values.eta_b,
        },
        DirectionalInputValue::Medium {
            absorption: values.absorption,
            thickness: values.thickness,
        },
    ]) {
        block.set_input(node, value).unwrap();
    }
}

fn optical_provider() -> Provider {
    let mut top = terminal(
        SurfaceSample {
            base_color: [0.7, 0.2, 0.1],
            perceptual_roughness: 0.3,
            transmission: 0.4,
            thin_walled: 1.0,
            geometry_opacity: 0.7,
            emissive: [0.03, 0.01, 0.02],
            ..Default::default()
        },
        [0.9, 0.8, 0.7],
    );
    top.normal = [0.0, 0.6, 0.8];
    provider(
        top,
        terminal(
            SurfaceSample {
                base_color: [0.1, 0.3, 0.8],
                perceptual_roughness: 0.6,
                transmission: 0.6,
                thin_walled: 1.0,
                geometry_opacity: 0.9,
                emissive: [0.2, 0.4, 0.1],
                ..Default::default()
            },
            [0.4, 0.5, 0.6],
        ),
    )
}

fn near_response(actual: &ResponseOutput, expected: &ResponseOutput) {
    near(actual.direct, expected.direct);
    near(actual.transmission, expected.transmission);
    near(actual.emission, expected.emission);
    assert!((actual.alpha - expected.alpha).abs() < 1.0e-6);
}

#[test]
fn runtime_optical_inputs_match_independently_recompiled_graphs() {
    let defaults = OpticalInputs::default();
    let (program, nodes) = shared_input_graph(defaults);
    let mut block = input_block(&program);
    let p = optical_provider();
    let mut workspace = program.workspace();
    let budget = ShadingQuality::High.budget();
    let samples = [
        light(),
        DirectLightSample {
            direction: [0.6, 0.0, 0.8],
            ..light()
        },
        DirectLightSample {
            direction: [0.0, 0.8, 0.6],
            ..light()
        },
        DirectLightSample {
            direction: [0.0, 0.0, -1.0],
            ..light()
        },
    ];
    for values in [
        defaults,
        OpticalInputs {
            weight: 0.0,
            ..defaults
        },
        OpticalInputs {
            weight: 1.0,
            ..defaults
        },
        OpticalInputs {
            coverage: 0.0,
            ..defaults
        },
        OpticalInputs {
            coverage: 1.0,
            ..defaults
        },
        OpticalInputs {
            eta_a: 1.33,
            eta_b: 1.7,
            ..defaults
        },
        // The oblique views/lights also exercise runtime total internal reflection.
        OpticalInputs {
            eta_a: 1.7,
            eta_b: 1.0,
            ..defaults
        },
        OpticalInputs {
            absorption: [0.4, 0.1, 0.7],
            ..defaults
        },
        OpticalInputs {
            thickness: 0.0,
            ..defaults
        },
        OpticalInputs {
            thickness: 1.8,
            ..defaults
        },
        OpticalInputs {
            weight: 0.73,
            coverage: 0.25,
            eta_a: 1.33,
            eta_b: 1.6,
            absorption: [0.5, 0.2, 0.8],
            thickness: 1.3,
        },
    ] {
        set_inputs(&mut block, nodes, values);
        // Rebuild the authored graph from values, without reading the block or
        // patching the runtime workspace, to form the static CPU oracle.
        let (oracle, _) = shared_input_graph(values);
        let mut reference = oracle.workspace();
        for view in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]] {
            let mut ctx = context();
            ctx.frame.view = view;
            program
                .prepare_with_inputs(&mut workspace, &p, &ctx, &block)
                .unwrap();
            oracle.prepare(&mut reference, &p, &ctx).unwrap();
            for sample in samples {
                near_response(
                    &program
                        .evaluate_direct(&mut workspace, sample, &budget)
                        .unwrap(),
                    &oracle
                        .evaluate_direct(&mut reference, sample, &budget)
                        .unwrap(),
                );
            }
            near_response(
                &program.emission(&mut workspace, &budget).unwrap(),
                &oracle.emission(&mut reference, &budget).unwrap(),
            );
            near_response(
                &program
                    .integrate_direct_samples(&mut workspace, samples, samples.len(), &budget)
                    .unwrap(),
                &oracle
                    .integrate_direct_samples(&mut reference, samples, samples.len(), &budget)
                    .unwrap(),
            );
        }
    }
}

#[test]
fn shared_runtime_coverage_changes_alpha_without_changing_transport() {
    let defaults = OpticalInputs::default();
    let (program, nodes) = shared_input_graph(defaults);
    let mut block = input_block(&program);
    let mut w = program.workspace();
    let p = optical_provider();
    let budget = ShadingQuality::High.budget();
    let mut baseline: Option<ResponseOutput> = None;
    for coverage in [1.0, 0.25, 0.0] {
        block
            .set_input(nodes[1], DirectionalInputValue::Coverage(coverage))
            .unwrap();
        program
            .prepare_with_inputs(&mut w, &p, &context(), &block)
            .unwrap();
        let actual = program
            .integrate_direct_samples(&mut w, [light()], 1, &budget)
            .unwrap();
        let a = p.terminals[0].1.surface.geometry_opacity;
        let z = p.terminals[1].1.surface.geometry_opacity;
        let mixed = a * (1.0 - defaults.weight) + z * defaults.weight;
        let first = a * coverage * mixed * coverage;
        let expected = first * (1.0 - defaults.weight) + a * coverage * first * defaults.weight;
        assert!((actual.alpha - expected).abs() < 1.0e-6);
        if let Some(base) = &baseline {
            near(actual.direct, base.direct);
            near(actual.transmission, base.transmission);
            near(actual.emission, base.emission);
        } else {
            assert!(actual.direct.iter().any(|v| *v > 0.0));
            assert!(actual.transmission.iter().any(|v| *v > 0.0));
            assert!(actual.emission.iter().any(|v| *v > 0.0));
            baseline = Some(actual);
        }
    }
}

#[test]
fn runtime_prepare_snapshots_each_workspace_and_static_prepare_restores_defaults() {
    let defaults = OpticalInputs::default();
    let changed = OpticalInputs {
        weight: 0.75,
        coverage: 0.2,
        eta_a: 1.33,
        eta_b: 1.6,
        absorption: [0.5, 0.2, 0.8],
        thickness: 2.0,
    };
    let (program, nodes) = shared_input_graph(defaults);
    let (oracle, _) = shared_input_graph(changed);
    let mut block = input_block(&program);
    let p = optical_provider();
    let budget = ShadingQuality::High.budget();
    let mut a = program.workspace();
    let mut b = program.workspace();
    let storage = (a.ops.as_ptr(), a.terminals.as_ptr(), a.values.as_ptr());
    program
        .prepare_with_inputs(&mut a, &p, &context(), &block)
        .unwrap();
    let baseline = program
        .integrate_direct_samples(&mut a, [light()], 1, &budget)
        .unwrap();
    set_inputs(&mut block, nodes, changed);
    program
        .prepare_with_inputs(&mut b, &p, &context(), &block)
        .unwrap();
    let updated = program
        .integrate_direct_samples(&mut b, [light()], 1, &budget)
        .unwrap();
    near_response(&updated, &{
        let mut w = oracle.workspace();
        oracle.prepare(&mut w, &p, &context()).unwrap();
        oracle
            .integrate_direct_samples(&mut w, [light()], 1, &budget)
            .unwrap()
    });
    assert_ne!(baseline, updated);
    // Mutating the material and preparing another worker cannot change a point
    // already prepared by this worker.
    near_response(
        &program
            .integrate_direct_samples(&mut a, [light()], 1, &budget)
            .unwrap(),
        &baseline,
    );
    for _ in 0..4 {
        program
            .prepare_with_inputs(&mut a, &p, &context(), &block)
            .unwrap();
        near_response(
            &program
                .integrate_direct_samples(&mut a, [light()], 1, &budget)
                .unwrap(),
            &updated,
        );
        program.prepare(&mut a, &p, &context()).unwrap();
        near_response(
            &program
                .integrate_direct_samples(&mut a, [light()], 1, &budget)
                .unwrap(),
            &baseline,
        );
        assert_eq!(
            storage,
            (a.ops.as_ptr(), a.terminals.as_ptr(), a.values.as_ptr())
        );
    }
}

fn assert_not_prepared(program: &CompiledLayeredResponse, w: &mut LayeredWorkspace) {
    let budget = ShadingQuality::High.budget();
    assert_eq!(
        program.evaluate_direct(w, light(), &budget).unwrap_err(),
        LayeredEvaluationError::NotPrepared
    );
    assert_eq!(
        program.emission(w, &budget).unwrap_err(),
        LayeredEvaluationError::NotPrepared
    );
    assert_eq!(
        program
            .integrate_direct_samples(w, [], 0, &budget)
            .unwrap_err(),
        LayeredEvaluationError::NotPrepared
    );
}

#[test]
fn foreign_optical_layouts_invalidate_preparation_and_allow_recovery() {
    let defaults = OpticalInputs::default();
    let (program, sources) = shared_input_graph(defaults);
    let (foreign, _) = shared_input_graph(OpticalInputs {
        weight: 0.6,
        ..defaults
    });
    let valid = input_block(&program);
    let same_topology = input_block(&foreign);
    assert_eq!(valid.layout().hash(), same_topology.layout().hash());
    assert!(!same_topology.layout().matches(program.program()));
    // Canonical hashes omit node ids. The layout's matches() contract must
    // still reject different source identities before binding dense slots.
    let mut nodes = program.program().nodes().to_vec();
    let shifted = OpticalNodeId::new(1_000);
    for node in &mut nodes {
        if node.id == sources[0] {
            node.id = shifted;
        }
        if let OpticalOp::Mix { weight, .. } = &mut node.op {
            if *weight == sources[0] {
                *weight = shifted;
            }
        }
    }
    let renumbered = CompiledLayeredResponse::compile(
        OpticalGraph::new(nodes, program.program().root())
            .unwrap()
            .admit(Default::default())
            .unwrap(),
    )
    .unwrap();
    let wrong_sources = input_block(&renumbered);
    assert_eq!(renumbered.program().hash(), program.program().hash());
    assert_eq!(wrong_sources.layout().hash(), valid.layout().hash());
    assert!(!wrong_sources.layout().matches(program.program()));
    let incompatible = input_block(&layer([0.1; 3], 0.2, 1.3));
    let p = optical_provider();
    let mut w = program.workspace();
    let budget = ShadingQuality::High.budget();
    for bad in [&same_topology, &wrong_sources, &incompatible] {
        program
            .prepare_with_inputs(&mut w, &p, &context(), &valid)
            .unwrap();
        assert_eq!(
            program
                .prepare_with_inputs(&mut w, &p, &context(), bad)
                .unwrap_err(),
            LayeredEvaluationError::InputLayoutMismatch,
        );
        assert_not_prepared(&program, &mut w);
        // A separately constructed layout for the exact authored program is valid.
        let equivalent = input_block(&program);
        program
            .prepare_with_inputs(&mut w, &p, &context(), &equivalent)
            .unwrap();
        near_response(
            &program.evaluate_direct(&mut w, light(), &budget).unwrap(),
            &eval(&program, &p, &context(), light()),
        );
    }
    assert_eq!(
        foreign
            .prepare_with_inputs(&mut w, &p, &context(), &same_topology)
            .unwrap_err(),
        LayeredEvaluationError::WorkspaceMismatch,
    );
    assert_not_prepared(&program, &mut w);
    program
        .prepare_with_inputs(&mut w, &p, &context(), &valid)
        .unwrap();
    assert!(program.evaluate_direct(&mut w, light(), &budget).is_ok());
}

#[test]
fn runtime_prepare_context_and_sampling_failures_invalidate_and_recover() {
    let (program, nodes) = shared_input_graph(OpticalInputs::default());
    let mut block = input_block(&program);
    set_inputs(
        &mut block,
        nodes,
        OpticalInputs {
            weight: 0.65,
            ..Default::default()
        },
    );
    let p = optical_provider();
    let mut w = program.workspace();
    let budget = ShadingQuality::High.budget();
    program
        .prepare_with_inputs(&mut w, &p, &context(), &block)
        .unwrap();
    let expected = program
        .integrate_direct_samples(&mut w, [light()], 1, &budget)
        .unwrap();
    let mut invalid_context = context();
    invalid_context.frame.view[0] = f32::NAN;
    assert_eq!(
        program
            .prepare_with_inputs(&mut w, &p, &invalid_context, &block)
            .unwrap_err(),
        LayeredEvaluationError::InvalidContext,
    );
    assert_not_prepared(&program, &mut w);
    let missing = Provider { terminals: vec![] };
    let mut invalid = optical_provider();
    invalid.terminals[1].1.surface.emissive[0] = f32::NAN;
    for bad in [&missing, &invalid] {
        program
            .prepare_with_inputs(&mut w, &p, &context(), &block)
            .unwrap();
        assert!(matches!(
            program.prepare_with_inputs(&mut w, bad, &context(), &block),
            Err(LayeredEvaluationError::MissingTerminal(_)
                | LayeredEvaluationError::InvalidTerminal(_))
        ));
        assert_not_prepared(&program, &mut w);
        program
            .prepare_with_inputs(&mut w, &p, &context(), &block)
            .unwrap();
        near_response(
            &program
                .integrate_direct_samples(&mut w, [light()], 1, &budget)
                .unwrap(),
            &expected,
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
fn exiting_interface_keeps_exact_dielectric_fresnel_below_unit_ior_ratio() {
    // At normal incidence the independent two-index expression is closed form.
    // A material helper clamping eta above one would incorrectly return 1 here.
    for eta in [1.0_f32 / 1.5, 1.1 / 1.4, 1.0, 1.5] {
        let reflection = ((1.0 - eta) / (1.0 + eta)).powi(2);
        near(
            interface_beam(1.0, eta, [0.0; 3], 0.0),
            [1.0 - reflection; 3],
        );
    }
    // Reciprocity: the same lossless interface has equal power reflectance
    // from the two matched Snell directions, including an exiting ray.
    let eta = 1.0_f32 / 1.5;
    let cos_i = 0.9_f32;
    let cos_t = (1.0 - (1.0 - cos_i * cos_i) / (eta * eta)).sqrt();
    near(
        interface_beam(cos_i, eta, [0.0; 3], 0.0),
        interface_beam(cos_t, 1.0 / eta, [0.0; 3], 0.0),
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
    struct CheckedProvider {
        inner: Provider,
        expected: core::cell::Cell<Option<[[f32; 2]; 2]>>,
        calls: core::cell::Cell<usize>,
    }
    impl LayeredSurfaceProvider for CheckedProvider {
        fn terminal(
            &self,
            s: ClosureSchemaId,
            h: u64,
            c: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            assert_eq!(c.uv, [0.25, 0.75]);
            assert_eq!(c.uv_footprint_area, Some(0.01));
            assert_eq!(c.uv_footprint, self.expected.get());
            self.calls.set(self.calls.get() + 1);
            self.inner.terminal(s, h, c)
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
    let program = layer([0.0; 3], 0.0, 1.0);
    let bottom = terminal(SurfaceSample::default(), [0.0; 3]);
    let adapter = AnalyticLayeredCpuResponse::new(
        program,
        CheckedProvider {
            inner: provider(clear(), bottom),
            expected: core::cell::Cell::new(None),
            calls: core::cell::Cell::new(0),
        },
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
        uv_gradients: [0.0; 4],
        gradients_valid: 0,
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
    assert_eq!(adapter.provider.calls.get(), 2);
    // Preserve signed, skewed derivatives and their ordering independently of
    // scalar footprint validity. Known zero is also distinct from unknown.
    for gradients in [[0.03, -0.02, 0.004, 0.01], [0.0; 4]] {
        adapter.provider.expected.set(Some([
            [gradients[0], gradients[1]],
            [gradients[2], gradients[3]],
        ]));
        let directional = CpuResponseContext {
            geometry: SurfaceSampleGeometry {
                uv_gradients: gradients,
                gradients_valid: 1,
                footprint_valid: 0,
                ..geometry
            },
            ..ctx
        };
        near(
            adapter.evaluate(directional).unwrap().direct,
            evaluate_principled_direct_channels(bottom.surface, context().frame, light()).direct,
        );
    }
    assert_eq!(adapter.provider.calls.get(), 6);
    // Invalid flags or any non-finite component fail before providers can
    // sample a terminal, even when the derivative-valid flag is unknown.
    for invalid_flag in [2, u32::MAX] {
        let invalid_geometry = SurfaceSampleGeometry {
            gradients_valid: invalid_flag,
            ..geometry
        };
        assert_eq!(
            geometry_uv_footprint(&invalid_geometry),
            Err(LayeredEvaluationError::InvalidContext)
        );
        assert_eq!(
            adapter.evaluate(CpuResponseContext {
                geometry: invalid_geometry,
                ..ctx
            }),
            Err(crate::CpuResponseError::EvaluationFailed)
        );
    }
    for gradients_valid in [0, 1] {
        for lane in 0..4 {
            for invalid_value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut invalid_geometry = SurfaceSampleGeometry {
                    gradients_valid,
                    ..geometry
                };
                invalid_geometry.uv_gradients[lane] = invalid_value;
                assert_eq!(
                    geometry_uv_footprint(&invalid_geometry),
                    Err(LayeredEvaluationError::InvalidContext)
                );
                assert_eq!(
                    adapter.evaluate(CpuResponseContext {
                        geometry: invalid_geometry,
                        ..ctx
                    }),
                    Err(crate::CpuResponseError::EvaluationFailed)
                );
            }
        }
    }
    assert_eq!(adapter.provider.calls.get(), 6);
    // A failed evaluation cannot poison a later valid unknown context.
    adapter.provider.expected.set(None);
    assert!(adapter
        .evaluate(CpuResponseContext {
            geometry: SurfaceSampleGeometry {
                uv_gradients: [0.03, -0.02, 0.004, 0.01],
                gradients_valid: 0,
                ..geometry
            },
            ..ctx
        })
        .is_ok());
    assert_eq!(adapter.provider.calls.get(), 8);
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
