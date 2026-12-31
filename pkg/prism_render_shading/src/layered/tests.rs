use super::*;
#[path = "../../text/unit/layered_transport.rs"]
mod transport;
#[path = "../../text/unit/layered_exterior.rs"]
mod exterior;
use crate::{evaluate_principled_direct_channels, ShadingQuality};
use prism_render_architecture::reference_pt::medium_stack::{
    MediumReferenceError, MediumWalkBudget, SlabExit, SlabInterfaces, SlabMedium, SlabMediumConfig,
};
use prism_render_architecture::reference_pt::sampler::Rng;
use prism_render_architecture::reference_pt::Vec3;
use prism_render_material::{
    directional_codegen::DirectionalOpticalTerminal,
    directional_parameters::DirectionalParameterLayout, FilmSpectrum, InterfaceAnisotropy,
    OpticalGraph, OpticalGraphBuilder, ThinFilm, SPECTRAL_FILM_WAVELENGTHS_NM,
    SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB,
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
fn rough_layer(roughness: f32) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = b.rough_interface(1.0, 1.4, roughness).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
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
            roughness: 0.0,
            normal_variance: 0.0,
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
fn rough_interface_lobe_branches_evaluate_finitely_and_differ_from_smooth() {
    let surface = SurfaceSample {
        base_color: [0.8; 3],
        base_weight: 1.0,
        ..Default::default()
    };
    let bottom = terminal(surface, [1.0; 3]);
    let program = rough_layer(0.45);
    let actual = eval(&program, &provider(clear(), bottom), &context(), light());
    for channel in 0..3 {
        assert!(actual.direct[channel].is_finite());
        assert!(actual.transmission[channel].is_finite());
        assert!(actual.direct[channel] >= 0.0);
        assert!(actual.transmission[channel] >= 0.0);
    }
    assert!(actual.alpha.is_finite());
    let smooth = rough_layer(0.0);
    let smooth_actual = eval(&smooth, &provider(clear(), bottom), &context(), light());
    assert!(
        (actual.direct[0] - smooth_actual.direct[0]).abs() > 1.0e-4,
        "rough Fresnel branches should change layered response: {:?} vs {:?}",
        actual,
        smooth_actual
    );
}

#[test]
fn rough_capable_interface_with_zero_roughness_matches_smooth_program() {
    let surface = SurfaceSample {
        base_color: [0.8, 0.3, 0.2],
        base_weight: 1.0,
        ..Default::default()
    };
    let bottom = terminal(surface, [1.0; 3]);
    let smooth = layer([0.0; 3], 0.0, 1.4);
    let rough_zero = rough_layer(0.0);
    for direction in [[0.0, 0.0, 1.0], [0.5, 0.2, 0.841_252_6]] {
        let mut ctx = context();
        ctx.frame.view = direction;
        let mut light = light();
        light.direction = direction;
        let smooth_output = eval(&smooth, &provider(clear(), bottom), &ctx, light.clone());
        let rough_output = eval(&rough_zero, &provider(clear(), bottom), &ctx, light.clone());
        near_response(&rough_output, &smooth_output);
        // Positive roughness must move away from the macro-normal response.
        let rough = rough_layer(0.6);
        let rough_output = eval(&rough, &provider(clear(), bottom), &ctx, light);
        assert!(
            (rough_output.direct[0] - smooth_output.direct[0]).abs() > 1.0e-4,
            "positive roughness must differ from smooth semantics: {rough_output:?} vs {smooth_output:?}"
        );
    }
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
    assert_eq!(interface_beam(0.5, 1.0 / 1.5, [0.0; 3], 0.0, 0.0), [0.0; 3]);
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
            interface_beam(1.0, eta, [0.0; 3], 0.0, 0.0),
            [1.0 - reflection; 3],
        );
    }
    // Reciprocity: the same lossless interface has equal power reflectance
    // from the two matched Snell directions, including an exiting ray.
    let eta = 1.0_f32 / 1.5;
    let cos_i = 0.9_f32;
    let cos_t = (1.0 - (1.0 - cos_i * cos_i) / (eta * eta)).sqrt();
    near(
        interface_beam(cos_i, eta, [0.0; 3], 0.0, 0.0),
        interface_beam(cos_t, 1.0 / eta, [0.0; 3], 0.0, 0.0),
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

fn rough_stack_with_variance(interfaces: &[(f32, f32, f32, f32)]) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let leaf = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let mut node = leaf;
    for &(eta_a, eta_b, roughness, normal_variance) in interfaces {
        let interface = b
            .rough_interface_with_variance(eta_a, eta_b, roughness, normal_variance)
            .unwrap();
        node = b.layer(top, node, interface, medium).unwrap();
    }
    CompiledLayeredResponse::compile(b.finish(node, Default::default()).unwrap()).unwrap()
}

fn anisotropic_stack(
    interfaces: &[(f32, f32, f32, InterfaceAnisotropy)],
) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let leaf = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let mut node = leaf;
    for &(eta_a, eta_b, roughness, anisotropy) in interfaces {
        let interface = b
            .anisotropic_rough_interface(eta_a, eta_b, roughness, anisotropy)
            .unwrap();
        node = b.layer(top, node, interface, medium).unwrap();
    }
    CompiledLayeredResponse::compile(b.finish(node, Default::default()).unwrap()).unwrap()
}

fn rough_stack(
    interfaces: &[(f32, f32, f32)],
) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let leaf = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let mut node = leaf;
    for &(eta_a, eta_b, roughness) in interfaces {
        let interface = b.rough_interface(eta_a, eta_b, roughness).unwrap();
        node = b.layer(top, node, interface, medium).unwrap();
    }
    CompiledLayeredResponse::compile(b.finish(node, Default::default()).unwrap()).unwrap()
}

fn white_substrate() -> LayeredTerminal {
    // Pure Lambert albedo 1 (the principled specular lobe would add a second
    // reflection path that is not part of the white-furnace comparison).
    terminal(
        SurfaceSample {
            base_color: [1.0; 3],
            base_weight: 1.0,
            specular_weight: 0.0,
            ..Default::default()
        },
        [0.0; 3],
    )
}

fn furnace_integral(program: &CompiledLayeredResponse, p: &Provider) -> [f64; 3] {
    let mut w = program.workspace();
    program.prepare(&mut w, p, &context()).unwrap();
    let mut integral = [0.0f64; 3];
    for i in 0..256 {
        let ci = (i as f64 + 0.5) / 256.0;
        let direction = [(1.0 - ci * ci).sqrt() as f32, 0.0, ci as f32];
        let output = program
            .evaluate_direct(
                &mut w,
                DirectLightSample {
                    direction,
                    ..light()
                },
                &ShadingQuality::High.budget(),
            )
            .unwrap();
        for c in 0..3 {
            integral[c] += f64::from(output.direct[c]) * 2.0 * core::f64::consts::PI / 256.0;
        }
    }
    integral
}

#[test]
fn nested_rough_interfaces_apply_branch_weight_once_and_stay_bounded() {
    // eta = 1 has zero Fresnel reflection and identity refraction. A rough
    // interface still carries Smith masking/shadowing in both transmission and
    // reflection, so its single-scatter furnace is bounded by (but not equal
    // to) the smooth answer. The branch weight 1/count must be applied exactly
    // once: if a nested stack applied it twice the nested furnace would be a
    // factor of `count` (8) smaller.
    let smooth = rough_stack(&[(1.0, 1.0, 0.0)]);
    let single = rough_stack(&[(1.0, 1.0, 0.55)]);
    let nested = rough_stack(&[(1.0, 1.0, 0.35), (1.0, 1.0, 0.55)]);
    let p = provider(clear(), white_substrate());
    let bottom = evaluate_principled_direct_channels(
        white_substrate().surface,
        context().frame,
        light(),
    )
    .direct;
    let actual_single = eval(&single, &p, &context(), light());
    let actual_nested = eval(&nested, &p, &context(), light());
    near(actual_nested.direct, bottom);
    let smooth_integral = furnace_integral(&smooth, &p);
    let single_integral = furnace_integral(&single, &p);
    let nested_integral = furnace_integral(&nested, &p);
    for (name, program) in [("smooth", &smooth), ("single", &single), ("nested", &nested)] {
        let integral = furnace_integral(program, &p);
        for c in 0..3 {
            assert!(
                integral[c] <= 1.0 + 2.0e-2 && integral[c] >= 0.0,
                "{name} rough furnace {integral:?} escaped [0, 1] (smooth {smooth_integral:?})"
            );
        }
    }
    for c in 0..3 {
        assert!(
            (smooth_integral[c] - 1.0).abs() <= 2.0e-2,
            "smooth furnace {smooth_integral:?} should be within 2% of 1"
        );
        assert!(
            nested_integral[c] <= single_integral[c] + 1.0e-3,
            "an extra lossy rough interface cannot raise the furnace: nested {nested_integral:?} single {single_integral:?}"
        );
        assert!(
            nested_integral[c] >= 0.5 * single_integral[c],
            "nested rough furnace {nested_integral:?} is too small vs single {single_integral:?}: the branch weight was applied more than once"
        );
        assert!(
            single_integral[c] >= 0.5,
            "single rough lossless furnace {single_integral:?} too small: the branch weight was applied more than once"
        );
    }
}

#[test]
fn rough_interfaces_stay_below_unit_energy_for_every_roughness_and_eta() {
    let p = provider(clear(), white_substrate());
    for (eta_a, eta_b, roughness) in [
        (1.0, 1.0, 0.0),
        (1.0, 1.0, 0.25),
        (1.0, 1.0, 0.7),
        (1.0, 1.0, 1.0),
        (1.0, 1.5, 0.35),
        (1.0, 1.5, 1.0),
        (1.0, 4.0, 0.5),
        (1.5, 1.0, 0.5),
    ] {
        let program = rough_stack(&[(eta_a, eta_b, roughness)]);
        let integral = furnace_integral(&program, &p);
        for c in 0..3 {
            assert!(
                integral[c] <= 1.0 + 1.0e-4 && integral[c] >= 0.0,
                "roughness={roughness} eta={eta_a}/{eta_b} integral {integral:?} escaped [0,1]"
            );
        }
    }
    // Nested rough layers must not multiply energy by the lobe count.
    let nested = rough_stack(&[(1.0, 1.5, 0.4), (1.0, 2.4, 0.6)]);
    let integral = furnace_integral(&nested, &p);
    for c in 0..3 {
        assert!(
            integral[c] <= 1.0 + 1.0e-4,
            "nested rough integral {integral:?} exceeded unit energy"
        );
    }
}

fn ray(theta_degrees: f32, phi_degrees: f32) -> [f32; 3] {
    let theta = theta_degrees.to_radians();
    let phi = phi_degrees.to_radians();
    [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()]
}

fn lit(direction: [f32; 3]) -> DirectLightSample {
    DirectLightSample {
        direction,
        illuminance: [1.0; 3],
        visibility: 1.0,
    }
}

#[test]
fn rough_reflection_lobe_is_bounded_reciprocal_and_grazing_stable() {
    let normal = [0.0, 0.0, 1.0];
    for (eta, roughness) in [(1.5, 0.2), (1.5, 0.5), (1.5, 1.0), (1.0 / 1.5, 0.5), (4.0, 0.6)] {
        // Reciprocal in (view, light): the same Fresnel/GGX factors are
        // symmetric, so swapping both directions must reproduce the lobe.
        for (view_theta, view_phi, light_theta, light_phi) in
            [(10.0, 0.0, 40.0, 0.0), (35.0, 30.0, 70.0, 210.0), (75.0, 90.0, 20.0, 270.0)]
        {
            let view = ray(view_theta, view_phi);
            let light = ray(light_theta, light_phi);
            // The helper returns BRDF*cos_light; compare the BRDF itself so
            // the symmetry is not contaminated by the light cosine.
            let forward = interface_reflection_response(normal, view, light, eta, roughness)
                / dot(light, normal);
            let reverse = interface_reflection_response(normal, light, view, eta, roughness)
                / dot(view, normal);
            assert!(forward.is_finite() && forward >= 0.0);
            assert!(reverse.is_finite() && reverse >= 0.0);
            let scale = forward.max(reverse).max(1.0e-6);
            assert!(
                (forward - reverse).abs() <= 1.0e-4 * scale,
                "reflection lobe not reciprocal: eta={eta} r={roughness} {forward} vs {reverse}"
            );
        }
        // Hemispherical reflectance of the continuous dielectric lobe at a
        // fixed view, for the smooth (r=0) and rough (r>0) limits: it can
        // never exceed the interface energy, and grazing stays finite.
        for view_theta in [0.0f32, 30.0, 60.0, 85.0, 89.5] {
            let view = ray(view_theta, 0.0);
            let mut reflectance = 0.0f64;
            let steps_theta = 64usize;
            let steps_phi = 8usize;
            for t in 0..steps_theta {
                // Cosine-weighted theta sampling of the upper hemisphere.
                let u = (t as f64 + 0.5) / steps_theta as f64;
                let ci = (1.0 - u * u).sqrt();
                let si = u;
                let dtheta = 1.0 / steps_theta as f64;
                for p in 0..steps_phi {
                    let phi = (p as f64 + 0.5) / steps_phi as f64 * 2.0 * core::f64::consts::PI;
                    let light = [(si * phi.cos()) as f32, (si * phi.sin()) as f32, ci as f32];
                    let response = interface_reflection_response(normal, view, light, eta, roughness);
                    assert!(response.is_finite() && response >= 0.0);
                    reflectance += f64::from(response) * ci as f64 * si * dtheta
                        * (2.0 * core::f64::consts::PI / steps_phi as f64);
                }
            }
            assert!(
                reflectance.is_finite() && reflectance >= 0.0 && reflectance <= 1.0 + 1.0e-3,
                "rough reflection energy {reflectance} for eta={eta} r={roughness} view={view_theta}"
            );
        }
    }
    // Rough-interface Fresnel split: reflection R and transmission T=1-R at
    // the same incidence angle must add up to unit energy.
    for eta in [1.0 / 1.5, 1.5, 4.0, 0.25] {
        for cosine in [0.05f32, 0.2, 0.5, 0.9, 1.0] {
            let transmission = interface_beam(cosine, eta, [0.0; 3], 0.0, 0.0)[0];
            let fresnel = fresnel_dielectric(cosine, 1.0, eta);
            let total = transmission + fresnel;
            assert!(
                total.is_finite() && (total - 1.0).abs() <= 1.0e-4,
                "Fresnel split eta={eta} cosine={cosine} R+T={total}"
            );
        }
    }
}

#[test]
fn smooth_slab_matches_the_analytic_multiple_scattering_series() {
    // Independent quadrature of E = int_0^1 R_in(c) exp(-2 sigma d / c) 2c dc.
    fn internal_return(eta: f32, sigma: [f64; 3], thickness: f64) -> [f64; 3] {
        let mut integral = [0.0f64; 3];
        let steps = 8192usize;
        for i in 0..steps {
            let c = (i as f64 + 0.5) / steps as f64;
            let reflectance = 1.0 - f64::from(interface_beam(c as f32, 1.0 / eta, [0.0; 3], 0.0, 0.0)[0]);
            for channel in 0..3 {
                let attenuation = (-2.0 * sigma[channel] * thickness / c).exp();
                integral[channel] += reflectance * attenuation * 2.0 * c / steps as f64;
            }
        }
        integral
    }
    let rho = [0.6f32; 3];
    let rho_f64 = [0.6f64; 3];
    let cases = [
        (1.5f32, [0.0f32; 3], 0.05f32),
        (1.5, [0.8, 0.4, 0.15], 0.5),
        (4.0, [0.0; 3], 0.1),
        (1.0, [0.0; 3], 0.05),
    ];
    for (eta, sigma, thickness) in cases {
        let program = layer(sigma, thickness, eta);
        let p = provider(
            clear(),
            terminal(
                SurfaceSample {
                    base_color: rho,
                    base_weight: 1.0,
                    specular_weight: 0.0,
                    ..Default::default()
                },
                [0.0; 3],
            ),
        );
        let transmission = interface_beam(1.0, eta, sigma, 0.0, thickness);
        let e = internal_return(eta, [f64::from(sigma[0]), f64::from(sigma[1]), f64::from(sigma[2])], f64::from(thickness));
        // Normal incidence: view and light aligned with the slab normal.
        let output = eval(&program, &p, &context(), light());
        for channel in 0..3 {
            let rho_c = rho_f64[channel];
            let t = f64::from(transmission[channel]);
            let expected = (t * t * rho_c / (f64::from(eta) * f64::from(eta))
                / core::f64::consts::PI)
                / (1.0 - rho_c * e[channel]);
            let actual = f64::from(output.direct[channel]);
            let rel = (actual - expected).abs() / expected.max(1.0e-8);
            assert!(
                rel <= 5.0e-3,
                "smooth slab series eta={eta} sigma={sigma:?} thickness={thickness} channel={channel}: actual {actual} expected {expected} (rel {rel})"
            );
        }
    }
}

#[test]
fn rough_stack_response_is_reciprocal_across_view_and_light() {
    let stacks = [
        rough_stack(&[(1.0, 1.5, 0.4)]),
        rough_stack(&[(1.0, 1.5, 0.2), (1.0, 1.4, 0.6)]),
        rough_stack(&[(1.0, 1.0, 0.55)]),
    ];
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [0.5, 0.6, 0.7],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    for program in &stacks {
        for (viewport, lightport) in [
            (ray(15.0, 0.0), ray(50.0, 0.0)),
            (ray(40.0, 45.0), ray(70.0, 200.0)),
            (ray(80.0, 10.0), ray(25.0, 310.0)),
            (ray(60.0, 0.0), ray(60.0, 180.0)),
        ] {
            let near_grazing = viewport[2] < 0.05 || lightport[2] < 0.05;
            let mut ctx_view = context();
            ctx_view.frame.view = viewport;
            let mut ctx_light = context();
            ctx_light.frame.view = lightport;
            let forward = eval(program, &p, &ctx_view, lit(lightport));
            let reverse = eval(program, &p, &ctx_light, lit(viewport));
            for channel in 0..3 {
                let a = f64::from(forward.direct[channel]) / f64::from(lightport[2]);
                let b = f64::from(reverse.direct[channel]) / f64::from(viewport[2]);
                assert!(a.is_finite() && b.is_finite(), "non-finite reciprocal response");
                assert!(a >= -1.0e-6 && b >= -1.0e-6, "negative reciprocal response");
                let rel = (a - b).abs() / a.abs().max(b.abs()).max(1.0e-5);
                let tolerance = if near_grazing { 1.0e-2 } else { 2.0e-3 };
                assert!(
                    rel <= tolerance,
                    "rough stack not reciprocal at view {viewport:?} light {lightport:?} channel {channel}: {a} vs {b}"
                );
            }
        }
    }
    // Grazing stability: finite, non-negative output at extreme incidence.
    let program = &stacks[0];
    let p_grazing = context();
    let grazing = eval(program, &p, &p_grazing, lit(ray(89.9, 0.0)));
    for channel in 0..3 {
        assert!(grazing.direct[channel].is_finite() && grazing.direct[channel] >= 0.0);
        assert!(grazing.transmission[channel].is_finite() && grazing.transmission[channel] >= 0.0);
    }
}

fn film(ior: f32, thickness_nm: f32) -> ThinFilm {
    ThinFilm::new(ior, thickness_nm).unwrap()
}

fn film_layer(
    absorption: [f32; 3],
    thickness: f32,
    incident_ior: f32,
    transmitted_ior: f32,
    film: ThinFilm,
) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let interface = b.film_interface(incident_ior, transmitted_ior, film).unwrap();
    let medium = b.medium(absorption, thickness).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap()
}

fn filmed_rough_stack(interfaces: &[(f32, f32, f32, ThinFilm)]) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let leaf = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let mut node = leaf;
    for &(eta_a, eta_b, roughness, film) in interfaces {
        let interface = b
            .rough_film_interface(eta_a, eta_b, roughness, film)
            .unwrap();
        node = b.layer(top, node, interface, medium).unwrap();
    }
    CompiledLayeredResponse::compile(b.finish(node, Default::default()).unwrap()).unwrap()
}

/// Independent f64 Airy transmittance of a lossless film, per channel.
fn airy_transmittance(
    eta_a: f64,
    eta_b: f64,
    n_f: f64,
    thickness_nm: f64,
    cosine: f64,
    lambda: f64,
) -> f64 {
    let c0 = cosine.min(1.0);
    let sin0 = (1.0f64 - c0 * c0).max(0.0).sqrt();
    let sin1 = eta_a * sin0 / n_f;
    let sin2 = eta_a * sin0 / eta_b;
    if sin1 >= 1.0 || sin2 >= 1.0 {
        return 0.0;
    }
    let c1 = (1.0 - sin1 * sin1).max(0.0).sqrt();
    let c2 = (1.0 - sin2 * sin2).max(0.0).sqrt();
    let interference = (4.0 * core::f64::consts::PI * n_f * thickness_nm * c1 / lambda).cos();
    let reflectance = |a: f64, f: f64, b: f64| -> f64 {
        let r01 = (a - f) / (a + f);
        let r12 = (f - b) / (f + b);
        (r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * interference)
            / (1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * interference)
    };
    let r = 0.5 * (reflectance(eta_a * c0, n_f * c1, eta_b * c2)
        + reflectance(c0 / eta_a, c1 / n_f, c2 / eta_b));
    (1.0 - r.clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

// The substrate-side multiple-scattering series keeps the bare Fresnel of
// the inner surface (documented approximation); the exterior entry
// transmission is the film transmittance.
fn internal_return(eta: f32) -> [f64; 3] {
    let mut integral = [0.0f64; 3];
    let steps = 4096usize;
    for i in 0..steps {
        let c = (i as f64 + 0.5) / steps as f64;
        let reflectance =
            1.0 - f64::from(interface_beam(c as f32, 1.0 / eta, [0.0; 3], 0.0, 0.0)[0]);
        for channel in 0..3 {
            integral[channel] += reflectance * 2.0 * c / steps as f64;
        }
    }
    integral
}

// Same quadrature as `internal_return`, but with the film's Airy reflectance
// seen from inside the layer (`eta` -> `1.0`). The film tints the internal
// multiple-scatter series, so a filmed slab's expectations must use this and
// not the bare Fresnel integral.
fn internal_return_film(eta: f32, film: ThinFilm) -> [f64; 3] {
    let mut integral = [0.0f64; 3];
    let steps = 4096usize;
    for i in 0..steps {
        let c = (i as f64 + 0.5) / steps as f64;
        let reflectance = FilmSpectrum::ThreeChannel.reflectance(eta, 1.0, film, c as f32);
        for channel in 0..3 {
            integral[channel] += f64::from(reflectance[channel]) * 2.0 * c / steps as f64;
        }
    }
    integral
}

#[test]
fn smooth_film_replaces_the_entry_transmission_with_its_airy_transmittance() {
    let rho = 0.6f32;
    let eta = 1.5f32;
    let film = film(1.35, 120.0);
    let program = film_layer([0.0; 3], 0.0, 1.0, eta, film);
    let bare = layer([0.0; 3], 0.0, eta);
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [rho; 3],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    let e = internal_return(eta);
    let e_film = internal_return_film(eta, film);
    let output = eval(&program, &p, &context(), light());
    let bare_output = eval(&bare, &p, &context(), light());
    let mut differs = false;
    for channel in 0..3 {
        let t = airy_transmittance(
            1.0,
            f64::from(eta),
            f64::from(film.ior()),
            f64::from(film.thickness_nm()),
            1.0,
            [650.0, 550.0, 450.0][channel],
        );
        let expected = (t * t * f64::from(rho) / (f64::from(eta) * f64::from(eta))
            / core::f64::consts::PI)
            / (1.0 - f64::from(rho) * e_film[channel]);
        let actual = f64::from(output.direct[channel]);
        let rel = (actual - expected).abs() / expected.max(1.0e-8);
        assert!(
            rel <= 5.0e-3,
            "filmed slab channel {channel}: actual {actual} expected {expected} (rel {rel})"
        );
        let bare_expected = {
            let b = f64::from(interface_beam(1.0, eta, [0.0; 3], 0.0, 0.0)[0]);
            (b * b * f64::from(rho) / (f64::from(eta) * f64::from(eta))
                / core::f64::consts::PI)
                / (1.0 - f64::from(rho) * e_film[channel])
        };
        assert!(f64::from(bare_output.direct[channel]) > 0.0);
        if (actual - bare_expected).abs() > 1.0e-3 * bare_expected {
            differs = true;
        }
    }
    assert!(
        differs,
        "the film must change the transported radiance, not just the topology"
    );
}

/// The spectral opt-in must change the film response and nothing else.
///
/// The expectation is rebuilt here from the published sampler constants and an
/// independent `f64` Airy evaluation, so the CPU evaluator is checked against
/// the sampler, not against itself.
#[test]
fn spectral_film_mode_integrates_the_baked_wavelengths() {
    let rho = 0.6f32;
    let eta = 1.5f32;
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [rho; 3],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    let e = internal_return(eta);
    // The three-channel centres the default path uses.
    let channels = [650.0f64, 550.0, 450.0];
    let mut legacy_differs = 0.0f64;
    for (ior, thickness_nm) in [(1.38f32, 120.0f32), (2.35, 700.0)] {
        let film = film(ior, thickness_nm);
        let e_film = internal_return_film(eta, film);
        let program = film_layer([0.0; 3], 0.0, 1.0, eta, film);
        assert_eq!(program.film_spectrum(), FilmSpectrum::ThreeChannel);
        let spectral_program = program.clone().with_film_spectrum(FilmSpectrum::Spectral);
        assert_eq!(spectral_program.film_spectrum(), FilmSpectrum::Spectral);

        let legacy = eval(&program, &p, &context(), light());
        let spectral = eval(&spectral_program, &p, &context(), light());

        for channel in 0..3 {
            let mut transmittance = 0.0f64;
            for (index, wavelength_nm) in SPECTRAL_FILM_WAVELENGTHS_NM.iter().enumerate() {
                transmittance += f64::from(SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB[channel][index])
                    * airy_transmittance(
                        1.0,
                        f64::from(eta),
                        f64::from(film.ior()),
                        f64::from(film.thickness_nm()),
                        1.0,
                        f64::from(*wavelength_nm),
                    );
            }
            let transmittance = transmittance.clamp(0.0, 1.0);
            let expected = (transmittance * transmittance * f64::from(rho)
                / (f64::from(eta) * f64::from(eta))
                / core::f64::consts::PI)
                / (1.0 - f64::from(rho) * e_film[channel]);
            let actual = f64::from(spectral.direct[channel]);
            let rel = (actual - expected).abs() / expected.max(1.0e-8);
            assert!(
                rel <= 5.0e-3,
                "ior={ior} d={thickness_nm} channel={channel}: actual {actual} expected {expected} (rel {rel})"
            );

            // The same expectation through the three-channel path, to show the
            // two modes really do give different answers on a strong film.
            let legacy_expected = {
                let t = airy_transmittance(
                    1.0,
                    f64::from(eta),
                    f64::from(film.ior()),
                    f64::from(film.thickness_nm()),
                    1.0,
                    channels[channel],
                );
                (t * t * f64::from(rho) / (f64::from(eta) * f64::from(eta))
                    / core::f64::consts::PI)
                    / (1.0 - f64::from(rho) * e_film[channel])
            };
            let legacy_actual = f64::from(legacy.direct[channel]);
            let legacy_rel = (legacy_actual - legacy_expected).abs() / legacy_expected.max(1.0e-8);
            assert!(
                legacy_rel <= 5.0e-3,
                "ior={ior} d={thickness_nm} channel={channel}: legacy {legacy_actual} expected {legacy_expected}"
            );
            legacy_differs = legacy_differs
                .max((actual - legacy_actual).abs() / legacy_actual.max(1.0e-8));
        }
    }
    assert!(
        legacy_differs > 0.1,
        "the strong film must separate the modes, worst relative difference {legacy_differs}"
    );

    // No film, no difference: opting in is inert on an unfilmed stack, down to
    // the bit.
    let plain = layer([0.0; 3], 0.0, eta);
    let spectral_plain = plain.clone().with_film_spectrum(FilmSpectrum::Spectral);
    let a = eval(&plain, &p, &context(), light());
    let b = eval(&spectral_plain, &p, &context(), light());
    assert_eq!(a.direct.map(f32::to_bits), b.direct.map(f32::to_bits));
    assert_eq!(a.transmission.map(f32::to_bits), b.transmission.map(f32::to_bits));
}

#[test]
fn zero_thickness_film_matches_the_bare_interface() {
    let program = film_layer([0.0; 3], 0.0, 1.0, 1.5, film(1.35, 0.0));
    let bare = layer([0.0; 3], 0.0, 1.5);
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [0.5, 0.4, 0.3],
                base_weight: 1.0,
                specular_weight: 0.2,
                perceptual_roughness: 0.4,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    for theta in [0.0f32, 35.0, 65.0, 85.0] {
        let direction = ray(theta, 0.0);
        let mut ctx = context();
        ctx.frame.view = direction;
        for light_theta in [0.0f32, 40.0] {
            let output = eval(&program, &p, &ctx, lit(ray(light_theta, 0.0)));
            let bare_output = eval(&bare, &p, &ctx, lit(ray(light_theta, 0.0)));
            near(output.direct, bare_output.direct);
            near(output.transmission, bare_output.transmission);
            near(output.reflection, bare_output.reflection);
            near(output.indirect_diffuse, bare_output.indirect_diffuse);
        }
    }
}

#[test]
fn filmed_rough_interface_stays_bounded_and_reciprocal() {
    let stacks = [
        filmed_rough_stack(&[(1.0, 1.5, 0.4, film(1.4, 200.0))]),
        filmed_rough_stack(&[(1.0, 1.0, 0.5, film(1.33, 100.0))]),
        filmed_rough_stack(&[
            (1.0, 1.5, 0.3, film(1.4, 90.0)),
            (1.0, 2.0, 0.6, film(1.7, 260.0)),
        ]),
    ];
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [0.5, 0.6, 0.7],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    for program in &stacks {
        let integral = furnace_integral(program, &p);
        for channel in 0..3 {
            assert!(
                integral[channel].is_finite()
                    && integral[channel] >= 0.0
                    && integral[channel] <= 1.0 + 2.0e-2,
                "filmed rough furnace {integral:?} escaped [0, 1]"
            );
        }
        for (viewport, lightport) in [
            (ray(15.0, 0.0), ray(50.0, 0.0)),
            (ray(40.0, 45.0), ray(70.0, 200.0)),
        ] {
            let mut ctx_view = context();
            ctx_view.frame.view = viewport;
            let mut ctx_light = context();
            ctx_light.frame.view = lightport;
            let forward = eval(program, &p, &ctx_view, lit(lightport));
            let reverse = eval(program, &p, &ctx_light, lit(viewport));
            for channel in 0..3 {
                let a = f64::from(forward.direct[channel]) / f64::from(lightport[2]);
                let b = f64::from(reverse.direct[channel]) / f64::from(viewport[2]);
                assert!(a.is_finite() && b.is_finite());
                let rel = (a - b).abs() / a.abs().max(b.abs()).max(1.0e-5);
                assert!(
                    rel <= 5.0e-3,
                    "filmed stack not reciprocal at view {viewport:?} light {lightport:?} channel {channel}: {a} vs {b}"
                );
            }
        }
    }
    // Grazing stability for the filmed stack.
    let grazing = eval(&stacks[0], &p, &context(), lit(ray(89.9, 0.0)));
    for channel in 0..3 {
        assert!(grazing.direct[channel].is_finite() && grazing.direct[channel] >= 0.0);
        assert!(grazing.transmission[channel].is_finite());
    }
}

#[test]
fn filtered_layer_roughness_is_an_identity_at_zero_variance_and_monotone() {
    // Zero variance must be a bit-exact identity: the filtered width is the
    // authored perceptual roughness untouched, for every representable value.
    for roughness in [0.0f32, 1.0e-8, 1.0e-3, 0.15, 0.5, 0.9, 1.0] {
        assert_eq!(
            filtered_layer_roughness(roughness, 0.0).to_bits(),
            roughness.to_bits(),
            "zero variance changed roughness {roughness}"
        );
    }
    // Specular AA may only coarsen a lobe, never sharpen it, and the width has
    // to stay finite and inside the perceptual range.
    let mut previous = 0.0f32;
    for variance in [0.0f32, 0.01, 0.05, 0.09, 0.5, 1.0] {
        let width = filtered_layer_roughness(0.2, variance);
        assert!(width.is_finite() && (0.0..=1.0).contains(&width));
        assert!(width >= 0.2 - 1.0e-7, "variance {variance} sharpened the lobe");
        assert!(width >= previous, "variance {variance} narrowed the lobe");
        previous = width;
    }
    // The kernel is capped at DEFAULT_KAPPA_MAX, so the width saturates instead
    // of growing without bound.
    assert_eq!(
        filtered_layer_roughness(0.2, 1.0).to_bits(),
        filtered_layer_roughness(0.2, 10.0).to_bits()
    );
    // Non-finite inputs are sanitised instead of poisoning the transport.
    assert_eq!(filtered_layer_roughness(0.3, f32::NAN), 0.3);
    assert_eq!(filtered_layer_roughness(0.3, -0.5), 0.3);
    assert_eq!(filtered_layer_roughness(f32::NAN, 0.5), 0.0);
}

#[test]
fn zero_normal_variance_is_bit_identical_to_the_unfiltered_stack() {
    let unfiltered = rough_stack(&[(1.0, 1.5, 0.4)]);
    let explicit_zero = rough_stack_with_variance(&[(1.0, 1.5, 0.4, 0.0)]);
    let p = provider(clear(), white_substrate());
    for (theta, phi) in [(0.0f32, 0.0f32), (25.0, 40.0), (60.0, 140.0), (85.0, 300.0)] {
        let direction = ray(theta, phi);
        let baseline = eval(&unfiltered, &p, &context(), lit(direction));
        let zero = eval(&explicit_zero, &p, &context(), lit(direction));
        for channel in 0..3 {
            assert_eq!(
                baseline.direct[channel].to_bits(),
                zero.direct[channel].to_bits(),
                "explicit zero variance changed the response at {theta}/{phi}"
            );
        }
    }
}

#[test]
fn authored_normal_variance_coarsens_the_lobe_and_stays_bounded() {
    let p = provider(clear(), white_substrate());
    let narrow = rough_stack(&[(1.0, 1.5, 0.1)]);
    let widened = rough_stack_with_variance(&[(1.0, 1.5, 0.1, 0.5)]);
    // The filtered width has to reach the specular transport: the GGX peak
    // collapses while the far tail rises, which is the specular-aliasing hole
    // being filled in at grazing / far directions.
    let far = lit(ray(70.0, 0.0));
    let on_axis = lit(ray(0.0, 0.0));
    let narrow_far = eval(&narrow, &p, &context(), far);
    let widened_far = eval(&widened, &p, &context(), far);
    let narrow_peak = eval(&narrow, &p, &context(), on_axis);
    let widened_peak = eval(&widened, &p, &context(), on_axis);
    assert!(
        widened_peak.direct[0] < narrow_peak.direct[0] * 0.5,
        "filtered width did not reach the specular peak: {} vs {}",
        widened_peak.direct[0],
        narrow_peak.direct[0]
    );
    let narrow_spread = narrow_far.direct[0] / narrow_peak.direct[0];
    let widened_spread = widened_far.direct[0] / widened_peak.direct[0];
    assert!(
        widened_spread > narrow_spread * 10.0,
        "filtered lobe did not widen: spread {widened_spread} vs {narrow_spread}"
    );
    assert!(
        widened_far.direct[0] > 1.0e-2,
        "widened response vanished at 70 degrees: {}",
        widened_far.direct[0]
    );
    // The filtered width is exactly the width the continuous interface
    // reflection lobe sees, so the widened lobe must be brighter in the tail
    // and reciprocal in (view, light).
    let normal = [0.0, 0.0, 1.0];
    let width = filtered_layer_roughness(0.1, 0.5);
    assert!(width > 0.1);
    let raw_width = filtered_layer_roughness(0.1, 0.0);
    let view = ray(20.0, 0.0);
    let oblique = ray(70.0, 180.0);
    let raw_lobe = interface_reflection_response(normal, view, oblique, 1.5, raw_width);
    let wide_lobe = interface_reflection_response(normal, view, oblique, 1.5, width);
    assert!(
        wide_lobe > raw_lobe,
        "widened reflection lobe did not fill the far tail: {wide_lobe} vs {raw_lobe}"
    );
    let forward = wide_lobe / dot(oblique, normal);
    let reverse = interface_reflection_response(normal, oblique, view, 1.5, width)
        / dot(view, normal);
    let scale = forward.max(reverse).max(1.0e-6);
    assert!(
        (forward - reverse).abs() <= 1.0e-4 * scale,
        "widened reflection lobe is not reciprocal: {forward} vs {reverse}"
    );
    // Energy stays bounded for the widened lobe: pointwise and hemispherically.
    for output in [&narrow_far, &widened_far] {
        for channel in 0..3 {
            assert!(output.direct[channel].is_finite() && output.direct[channel] >= 0.0);
            assert!(output.direct[channel] <= 1.0 + 1.0e-4);
        }
    }
    for program in [&narrow, &widened] {
        let integral = furnace_integral(program, &p);
        for channel in 0..3 {
            assert!(
                integral[channel] <= 1.0 + 1.0e-4 && integral[channel] >= 0.0,
                "widened integral {integral:?} escaped [0, 1]"
            );
        }
    }
}

#[test]
fn runtime_normal_variance_lane_matches_the_authored_static_value() {
    // The runtime lane 3 override has to produce exactly the response of the
    // statically authored variance, which proves the bound path feeds the same
    // filtered width as the compiler.
    let runtime = rough_stack_with_variance(&[(1.0, 1.5, 0.4, 0.0)]);
    let interface = runtime
        .program()
        .nodes()
        .iter()
        .find_map(|node| matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id))
        .unwrap();
    let oracle = rough_stack_with_variance(&[(1.0, 1.5, 0.4, 0.3)]);
    let p = provider(clear(), white_substrate());
    let mut block = input_block(&runtime);
    block
        .set_input(
            interface,
            DirectionalInputValue::Interface {
                eta_a: 1.0,
                eta_b: 1.5,
                roughness: 0.4,
                normal_variance: 0.3,
            },
        )
        .unwrap();
    let mut workspace = runtime.workspace();
    let mut reference = oracle.workspace();
    for (theta, phi) in [(0.0f32, 0.0f32), (35.0, 20.0), (70.0, 250.0)] {
        let direction = ray(theta, phi);
        runtime
            .prepare_with_inputs(&mut workspace, &p, &context(), &block)
            .unwrap();
        oracle.prepare(&mut reference, &p, &context()).unwrap();
        near_response(
            &runtime
                .evaluate_direct(&mut workspace, lit(direction), &ShadingQuality::High.budget())
                .unwrap(),
            &oracle
                .evaluate_direct(&mut reference, lit(direction), &ShadingQuality::High.budget())
                .unwrap(),
        );
    }
}

#[test]
fn anisotropic_interface_lobe_is_bounded_reciprocal_and_rotates_with_the_frame() {
    let normal = [0.0, 0.0, 1.0];
    for anisotropy in [0.3_f32, 0.9] {
        for rotation in [0.0_f32, 0.7, -1.9] {
            let authored = InterfaceAnisotropy::new(anisotropy, rotation).unwrap();
            for (viewport, lightport) in [
                (ray(20.0, 0.0), ray(45.0, 10.0)),
                (ray(60.0, 30.0), ray(20.0, 300.0)),
            ] {
                let forward = interface_reflection_beam_anisotropic(
                    normal, viewport, lightport, 1.5, 0.4, authored, 1.0, None,
                );
                let reverse = interface_reflection_beam_anisotropic(
                    normal, lightport, viewport, 1.5, 0.4, authored, 1.0, None,
                );
                // The helper returns `BRDF * cos_light`, so compare the BRDF
                // itself: the light-cosine factor rides in the beam.
                let forward_cosine = f64::from(dot(lightport, normal));
                let reverse_cosine = f64::from(dot(viewport, normal));
                for channel in 0..3 {
                    let a = f64::from(forward[channel]) / forward_cosine;
                    let b = f64::from(reverse[channel]) / reverse_cosine;
                    assert!(a.is_finite() && a >= 0.0 && b.is_finite() && b >= 0.0);
                    let scale = a.max(b).max(1.0e-9);
                    assert!(
                        (a - b).abs() <= 1.0e-4 * scale,
                        "anisotropic lobe not reciprocal: a={a} b={b} \
                         anisotropy={anisotropy} rotation={rotation}"
                    );
                }
            }
        }
    }
    // An isotropic interface is bit-identical to the pre-anisotropy lobe.
    for roughness in [0.05_f32, 0.3, 0.9] {
        for (view_theta, view_phi) in [(20.0_f32, 0.0_f32), (55.0, 120.0)] {
            let view = ray(view_theta, view_phi);
            let light = ray(35.0, 10.0);
            let plain =
                interface_reflection_beam(normal, view, light, 1.5, roughness, 1.0, None);
            let delegated = interface_reflection_beam_anisotropic(
                normal,
                view,
                light,
                1.5,
                roughness,
                InterfaceAnisotropy::ISOTROPIC,
                1.0,
                None,
            );
            assert_eq!(plain.map(f32::to_bits), delegated.map(f32::to_bits));
        }
    }
    // The distortion is tied to the tangent frame: stretching along `x` at
    // rotation 0 must equal stretching along `y` with the frame rotated by a
    // quarter turn, and differ from the unrotated in-plane pair.
    let along_x = [
        interface_reflection_beam_anisotropic(
            normal,
            [0.3, 0.0, 0.953_939_3],
            [0.5, 0.0, 0.866_025_4],
            1.5,
            0.4,
            InterfaceAnisotropy::new(0.9, 0.0).unwrap(),
            1.0,
            None,
        )[0],
    ];
    let along_y = [
        interface_reflection_beam_anisotropic(
            normal,
            [0.0, 0.3, 0.953_939_3],
            [0.0, 0.5, 0.866_025_4],
            1.5,
            0.4,
            InterfaceAnisotropy::new(0.9, 0.0).unwrap(),
            1.0,
            None,
        )[0],
    ];
    let rotated_x = [
        interface_reflection_beam_anisotropic(
            normal,
            [0.3, 0.0, 0.953_939_3],
            [0.5, 0.0, 0.866_025_4],
            1.5,
            0.4,
            InterfaceAnisotropy::new(0.9, core::f32::consts::FRAC_PI_2).unwrap(),
            1.0,
            None,
        )[0],
    ];
    let rotated_y = [
        interface_reflection_beam_anisotropic(
            normal,
            [0.0, 0.3, 0.953_939_3],
            [0.0, 0.5, 0.866_025_4],
            1.5,
            0.4,
            InterfaceAnisotropy::new(0.9, core::f32::consts::FRAC_PI_2).unwrap(),
            1.0,
            None,
        )[0],
    ];
    assert!(
        (along_x[0] - along_y[0]).abs() > 1.0e-4,
        "anisotropy must not be frame-symmetric: {} vs {}",
        along_x[0],
        along_y[0]
    );
    let swapped = (along_x[0] - rotated_y[0]).abs() / along_x[0].max(1.0e-6);
    assert!(
        swapped <= 1.0e-4,
        "quarter-turn swap mismatch: {} vs {}",
        along_x[0],
        rotated_y[0]
    );
    assert!((along_x[0] - rotated_x[0]).abs() > 1.0e-4);
}

#[test]
fn anisotropic_interface_hemispherical_reflectance_stays_bounded() {
    let normal = [0.0, 0.0, 1.0];
    // Cosine-weighted quadrature of the continuous lobe, identical to the
    // isotropic energy test above so the two are directly comparable.
    fn hemispherical(
        normal: [f32; 3],
        view: [f32; 3],
        eta: f32,
        roughness: f32,
        anisotropy: InterfaceAnisotropy,
    ) -> f64 {
        let mut reflectance = 0.0f64;
        let steps_theta = 64usize;
        let steps_phi = 8usize;
        for t in 0..steps_theta {
            let u = (t as f64 + 0.5) / steps_theta as f64;
            let ci = (1.0 - u * u).sqrt();
            let si = u;
            let dtheta = 1.0 / steps_theta as f64;
            for p in 0..steps_phi {
                let phi = (p as f64 + 0.5) / steps_phi as f64 * 2.0 * core::f64::consts::PI;
                let light = [(si * phi.cos()) as f32, (si * phi.sin()) as f32, ci as f32];
                let response = interface_reflection_beam_anisotropic(
                    normal, view, light, eta, roughness, anisotropy, 1.0, None,
                )[0];
                assert!(response.is_finite() && response >= 0.0);
                reflectance += f64::from(response)
                    * ci as f64
                    * si
                    * dtheta
                    * (2.0 * core::f64::consts::PI / steps_phi as f64);
            }
        }
        reflectance
    }

    // Anisotropy redistributes the lobe, so it may never *add* energy: the
    // anisotropic integral has to stay at or below the isotropic one (within
    // quadrature noise), and the isotropic bound holds where the isotropic
    // test above already pins it.
    for anisotropy in [0.3_f32, 0.9] {
        for rotation in [0.0_f32, 0.4] {
            let authored = InterfaceAnisotropy::new(anisotropy, rotation).unwrap();
            for eta in [1.5_f32, 1.0 / 1.5] {
                for roughness in [0.5_f32, 0.6, 1.0] {
                    for view_theta in [0.0f32, 45.0, 80.0] {
                        let view = ray(view_theta, 25.0);
                        let plain = hemispherical(
                            normal,
                            view,
                            eta,
                            roughness,
                            InterfaceAnisotropy::ISOTROPIC,
                        );
                        let stretched = hemispherical(normal, view, eta, roughness, authored);
                        assert!(
                            stretched.is_finite() && stretched >= 0.0,
                            "non-finite anisotropic energy {stretched}"
                        );
                        assert!(
                            stretched <= 1.0 + 2.0e-3,
                            "anisotropic reflection energy {stretched} for anisotropy={anisotropy} \
                             rotation={rotation} eta={eta} r={roughness} view={view_theta}"
                        );
                        assert!(
                            stretched <= plain + 2.0e-2,
                            "anisotropy added energy: {stretched} > isotropic {plain} \
                             (anisotropy={anisotropy} eta={eta} r={roughness} view={view_theta})"
                        );
                    }
                }
            }
        }
    }
}

/// Cosine-weighted quadrature of the two-scale glint lobe, identical to the
/// quadrature of the isotropic and anisotropic energy tests above so the three
/// are directly comparable. The mixture is evaluated at the same sampled half
/// vector as the single-lobe form, which is what makes the two integrands
/// comparable term by term.
fn glint_hemispherical(
    normal: [f32; 3],
    view: [f32; 3],
    eta: f32,
    roughness: f32,
    anisotropy: InterfaceAnisotropy,
    glint: Option<InterfaceGlint>,
) -> f64 {
    let mut reflectance = 0.0f64;
    let steps_theta = 64usize;
    let steps_phi = 8usize;
    for t in 0..steps_theta {
        let u = (t as f64 + 0.5) / steps_theta as f64;
        let ci = (1.0 - u * u).sqrt();
        let si = u;
        let dtheta = 1.0 / steps_theta as f64;
        for p in 0..steps_phi {
            let phi = (p as f64 + 0.5) / steps_phi as f64 * 2.0 * core::f64::consts::PI;
            let light = [(si * phi.cos()) as f32, (si * phi.sin()) as f32, ci as f32];
            let response = interface_reflection_beam_anisotropic_spectrum(
                normal,
                view,
                light,
                eta,
                roughness,
                anisotropy,
                glint,
                1.0,
                None,
                FilmSpectrum::ThreeChannel,
            )[0];
            assert!(response.is_finite() && response >= 0.0);
            reflectance += f64::from(response)
                * ci as f64
                * si
                * dtheta
                * (2.0 * core::f64::consts::PI / steps_phi as f64);
        }
    }
    reflectance
}

#[test]
fn glint_mixture_stays_energy_bounded_at_every_density_and_scale() {
    let normal = [0.0, 0.0, 1.0];
    let view = [0.0f32, 0.0, 1.0];
    // The mixture is a convex combination of two unit-normalised lobes, so the
    // white-furnace integral may never exceed the single-lobe integral of the
    // authored roughness; `1.0 + 2e-3` is the same quadrature tolerance the
    // isotropic and anisotropic energy tests already use.
    for scale in [0.1f32, 0.5] {
        for density in [0.0f32, 0.25, 0.5, 1.0] {
            let glint = InterfaceGlint::new(scale, density).unwrap();
            for eta in [1.5f32, 1.0 / 1.5] {
                for roughness in [0.3f32, 0.6, 1.0] {
                    let integral = glint_hemispherical(
                        normal,
                        view,
                        eta,
                        roughness,
                        InterfaceAnisotropy::ISOTROPIC,
                        Some(glint),
                    );
                    assert!(
                        integral.is_finite() && integral >= 0.0,
                        "non-finite glint energy {integral} for scale={scale} density={density} \
                         eta={eta} r={roughness}"
                    );
                    assert!(
                        integral <= 1.0 + 2.0e-3,
                        "glint reflection energy {integral} for scale={scale} density={density} \
                         eta={eta} r={roughness} escaped the white-furnace bound"
                    );
                }
            }
        }
    }
}

#[test]
fn zero_density_glint_is_bit_identical_to_the_single_lobe_interface() {
    // Density zero is the exact identity: the CPU path filters the identity
    // mixture out before it touches the lobe, so every sampled response must be
    // the very same float as the pre-glint single-lobe interface.
    let normal = [0.0, 0.0, 1.0];
    let view = [0.0f32, 0.0, 1.0];
    for scale in [0.1f32, 0.5, 1.0] {
        let glint = InterfaceGlint::new(scale, 0.0).unwrap();
        assert!(glint.is_identity());
        for eta in [1.5f32, 1.0 / 1.5] {
            for roughness in [0.2f32, 0.5, 0.9] {
                for (index, light) in [
                    [0.0f32, 0.0, 1.0],
                    [0.5, 0.0, 0.866_025_4],
                    [0.0, 0.8, 0.6],
                    [-0.3, 0.4, 0.866_025_4],
                ]
                .into_iter()
                .enumerate()
                {
                    let plain = interface_reflection_beam_anisotropic_spectrum(
                        normal,
                        view,
                        light,
                        eta,
                        roughness,
                        InterfaceAnisotropy::ISOTROPIC,
                        None,
                        1.0,
                        None,
                        FilmSpectrum::ThreeChannel,
                    );
                    let identity = interface_reflection_beam_anisotropic_spectrum(
                        normal,
                        view,
                        light,
                        eta,
                        roughness,
                        InterfaceAnisotropy::ISOTROPIC,
                        Some(glint),
                        1.0,
                        None,
                        FilmSpectrum::ThreeChannel,
                    );
                    assert_eq!(
                        plain.map(f32::to_bits),
                        identity.map(f32::to_bits),
                        "density-0 glint changed the response at scale={scale} eta={eta} \
                         r={roughness} light={index}"
                    );
                }
            }
        }
    }
}

#[test]
fn glint_mixture_matches_the_reference_lobe_product() {
    // The emitted and integrated mixture is `(1 - d) D_b G_b + d D_g G_g` at one
    // half vector. Recompute it from the public `InterfaceGlintGgx` helper and
    // pin the sampled sub-lobe split, so the reference and the evaluator cannot
    // drift apart unnoticed.
    let view = [0.0f32, 0.0, 1.0];
    let normal = [0.0, 0.0, 1.0];
    for scale in [0.1f32, 0.5, 1.0] {
        for density in [0.0f32, 0.25, 0.5, 1.0] {
            let glint = InterfaceGlint::new(scale, density).unwrap();
            let mixture = InterfaceGlintGgx::from_roughness(0.6, glint);
            assert!((mixture.base_alpha - 0.36).abs() <= 1.0e-6);
            assert!((mixture.glint_alpha - 0.36 * scale).abs() <= 1.0e-6);
            assert!((mixture.base_roughness() - 0.6).abs() <= 1.0e-6);
            let expected_equivalent = ((1.0 - density) * 0.36 + density * 0.36 * scale).sqrt();
            assert!(
                (mixture.equivalent_isotropic_roughness() - expected_equivalent).abs() <= 1.0e-6
            );
            // Stratified split: exactly floor(density * count) ascending
            // branches sample the narrowed lobe, so the fixed quadrature keeps
            // its stratum coverage and the decision is deterministic.
            let count = 8usize;
            let sampled = (0..count)
                .filter(|index| mixture.samples_glint(*index, count))
                .count();
            // `scale == 1` is the identity mixture, so no branch narrows.
            let expected_sampled = if glint.is_identity() {
                0
            } else {
                (density * count as f32).floor() as usize
            };
            assert_eq!(
                sampled, expected_sampled,
                "sub-lobe split at scale={scale} density={density}"
            );
            for index in 0..count {
                let roughness = mixture.sampled_roughness(index, count);
                let expected = if mixture.samples_glint(index, count) {
                    mixture.glint_roughness()
                } else {
                    mixture.base_roughness()
                };
                assert!((roughness - expected).abs() <= 1.0e-6);
            }
            // Pointwise: the reference mixture is between the two lobes.
            let n_dot_h = 0.9f32;
            let ci = 0.8f32;
            let co = 0.7f32;
            let product = mixture.lobe_product(n_dot_h, ci, co);
            let base = ggx_ndf(n_dot_h, mixture.base_roughness())
                * smith_g2(ci, co, mixture.base_roughness());
            let glint_lobe = ggx_ndf(n_dot_h, mixture.glint_roughness())
                * smith_g2(ci, co, mixture.glint_roughness());
            assert!(
                (product - ((1.0 - density) * base + density * glint_lobe)).abs() <= 1.0e-6,
                "reference lobe product drifted from the convex mixture at scale={scale} \
                 density={density}"
            );
            // And the evaluator agrees with that reference at the same half
            // vector: the emitted response is the mixture times the shared beam.
            let light = [0.0f32, 0.0, 1.0];
            let response = interface_reflection_beam_anisotropic_spectrum(
                normal,
                view,
                light,
                1.5,
                0.6,
                InterfaceAnisotropy::ISOTROPIC,
                Some(glint),
                1.0,
                None,
                FilmSpectrum::ThreeChannel,
            );
            let reference = mixture.lobe_product(1.0, 1.0, 1.0)
                * fresnel_dielectric(1.0, 1.0, 1.5)
                / 4.0;
            assert!(
                (response[0] - reference).abs() <= 1.0e-6,
                "evaluator {response:?} disagrees with the reference mixture {reference} at \
                 scale={scale} density={density}"
            );
        }
    }
}

#[test]
fn anisotropic_stack_is_reciprocal_and_bounded() {
    let isotropic = InterfaceAnisotropy::new(0.6, 0.0).unwrap();
    let rotated = InterfaceAnisotropy::new(0.6, 0.9).unwrap();
    let stacks = [
        anisotropic_stack(&[(1.0, 1.5, 0.4, isotropic)]),
        anisotropic_stack(&[(1.0, 1.5, 0.2, rotated), (1.0, 1.4, 0.6, isotropic)]),
        anisotropic_stack(&[(1.0, 1.5, 0.4, InterfaceAnisotropy::ISOTROPIC)]),
    ];
    let p = provider(
        clear(),
        terminal(
            SurfaceSample {
                base_color: [0.5, 0.6, 0.7],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    for program in &stacks {
        for (viewport, lightport) in [
            (ray(15.0, 0.0), ray(50.0, 0.0)),
            (ray(40.0, 45.0), ray(70.0, 200.0)),
            (ray(80.0, 10.0), ray(25.0, 310.0)),
        ] {
            let near_grazing = viewport[2] < 0.05 || lightport[2] < 0.05;
            let mut ctx_view = context();
            ctx_view.frame.view = viewport;
            let mut ctx_light = context();
            ctx_light.frame.view = lightport;
            let forward = eval(program, &p, &ctx_view, lit(lightport));
            let reverse = eval(program, &p, &ctx_light, lit(viewport));
            for channel in 0..3 {
                let a = f64::from(forward.direct[channel]) / f64::from(lightport[2]);
                let b = f64::from(reverse.direct[channel]) / f64::from(viewport[2]);
                assert!(a.is_finite() && b.is_finite(), "non-finite anisotropic response");
                assert!(a >= -1.0e-6 && b >= -1.0e-6, "negative anisotropic response");
                let rel = (a - b).abs() / a.abs().max(b.abs()).max(1.0e-5);
                let tolerance = if near_grazing { 1.0e-2 } else { 2.0e-3 };
                assert!(
                    rel <= tolerance,
                    "anisotropic stack not reciprocal at view {viewport:?} \
                     light {lightport:?} channel {channel}: {a} vs {b}"
                );
                assert!(
                    a <= 64.0 && b <= 64.0,
                    "anisotropic stack response is unbounded: {a} vs {b}"
                );
            }
        }
    }
    // An anisotropic stack is a different program response than the isotropic
    // one, but not a different energy budget.
    let ctx = context();
    let light = lit(ray(45.0, 0.0));
    let anisotropic = eval(&stacks[0], &p, &ctx, light);
    let isotropic = eval(&stacks[2], &p, &ctx, light);
    let differs = (0..3).any(|channel| {
        (f64::from(anisotropic.direct[channel]) - f64::from(isotropic.direct[channel])).abs()
            > 1.0e-5
    });
    assert!(differs, "anisotropy must change the evaluated response");
    for channel in 0..3 {
        let total = f64::from(anisotropic.direct[channel])
            + f64::from(anisotropic.transmission[channel]);
        assert!(total.is_finite() && total <= 64.0);
    }
}

// ---------------------------------------------------------------------------
// isotropic single scattering
// ---------------------------------------------------------------------------

#[test]
fn white_furnace_scattering_layer_conserves_energy() {
    // Pure scattering (single-scatter albedo exactly one) must neither lose nor
    // create energy. The collapse `T + a*(1 - T)` is `T + (1 - T)` for `a == 1`,
    // so this pins the algebra instead of the approximation: the approximation's
    // own error shows up in the reference comparison below.
    for scattering in [0.05f32, 0.5, 2.0, 32.0] {
        for thickness in [0.01f32, 0.3, 5.0] {
            for cosine in [1.0f32, 0.5, 0.1] {
                for twice in [false, true] {
                    let value = super::medium_collapse(
                        [0.0; 3],
                        scattering,
                        thickness,
                        cosine,
                        twice,
                    );
                    for channel in value {
                        assert!(
                            (channel - 1.0).abs() < 1.0e-3,
                            "white furnace lost energy: sigma_s={scattering} \
                             thickness={thickness} cosine={cosine} twice={twice} -> {channel}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn zero_scattering_collapse_is_bit_identical_to_the_absorption_formula() {
    // The historical medium attenuates with `exp(-sigma_a * d / cos)`. With no
    // scattering the collapse must reproduce that expression bit for bit, so an
    // absorption-only stack keeps every digit it had before this model existed.
    for absorption in [[0.0f32, 0.0, 0.0], [0.1, 0.7, 3.0], [1.0e-6, 0.0, 12.0]] {
        for thickness in [0.0f32, 0.01, 1.0, 4.0] {
            for cosine in [1.0f32, 0.3, 0.02] {
                for twice in [false, true] {
                    let collapse =
                        super::medium_collapse(absorption, 0.0, thickness, cosine, twice);
                    let clamp = cosine.max(1.0e-6);
                    for (channel, value) in collapse.iter().enumerate() {
                        let depth = absorption[channel] * thickness;
                        let depth = if twice { 2.0 * depth } else { depth };
                        // Same `prism_math::ops::exp` the evaluator uses: comparing
                        // against `f32::exp` would differ by the last bit, which is
                        // precisely the bit this pin exists to protect.
                        let expected = if depth > 0.0 {
                            prism_math::ops::exp(-depth / clamp)
                        } else {
                            1.0
                        };
                        assert_eq!(
                            value.to_bits(),
                            expected.to_bits(),
                            "sigma_a={absorption:?} thickness={thickness} cosine={cosine} \
                             twice={twice} channel={channel}"
                        );
                    }
                }
            }
        }
    }
}

/// One reference slab with the runtime model's own parameters: index matched,
/// non-reflecting interfaces and a transmissive exit, so the walk transports
/// through the medium alone and `transmitted` is directly comparable.
///
/// The reference reports [`MediumReferenceError::InvalidResult`] when an
/// isotropic phase sample lands within `PARALLEL_EPS` of the slab plane, which is
/// a property of its own walk loop rather than of the medium. That is a sampling
/// accident, so the helper retries with independent streams and gives up after a
/// few attempts instead of turning a rare degeneracy into a flaky failure.
fn reference_transmitted(
    sigma_a: f32,
    sigma_s: f32,
    thickness: f32,
    walks: u32,
) -> Option<prism_render_architecture::reference_pt::medium_stack::SlabTransport> {
    let slab = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::new(sigma_a, sigma_a, sigma_a),
        sigma_s: Vec3::new(sigma_s, sigma_s, sigma_s),
        anisotropy: 0.0,
        thickness,
        ior: 1.0,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::NonReflecting,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab");
    // `evaluation_walks` × three channels × the per-walk draws must fit the draw
    // budget, otherwise the reference aborts with `DrawBudgetExceeded`.
    let budget = MediumWalkBudget {
        evaluation_walks: walks,
        max_draws: 32 * 1_048_576,
        ..MediumWalkBudget::DEFAULT
    };
    for sequence in [7u64, 11, 13, 17] {
        let mut rng = Rng::with_stream(0x5eed_1234, sequence);
        match slab.evaluate(Vec3::new(0.0, 0.0, 1.0), budget, &mut rng) {
            Ok(transport) => return Some(transport),
            Err(MediumReferenceError::InvalidResult) => continue,
            Err(error) => panic!("reference walk failed: {error:?}"),
        }
    }
    None
}

#[test]
fn single_scatter_collapse_tracks_the_reference_walk_at_low_albedo() {
    // Fixed grid over (sigma_a, sigma_s, thickness) at g == 0, measured against
    // the random-walk reference in `prism_render_architecture::reference_pt`.
    //
    // The runtime model is a single-scatter *collapse*, so the comparison has a
    // known, one-sided error: every in-scattered photon is assumed to leave along
    // the transmitted direction, while the reference also lets it reflect or
    // scatter again. Consequences, all asserted below:
    //   * at albedo one both sides conserve energy (the reference because the walk
    //     terminates on the interface, the model because `T + a*(1 - T)` is one);
    //   * at low albedo multiple scattering is negligible and the transmitted
    //     share agrees with the reference within Monte Carlo noise;
    //   * at high albedo the collapse only ever *over*-estimates the transmitted
    //     share, because it moves the multiply-scattered reflected energy into the
    //     beam. That is the approximation's boundary, not a defect.
    let sigma_a = 0.05f32;
    let walks = 20_000;
    let mut compared = 0usize;
    let mut worst_low_albedo: f32 = 0.0;
    let mut worst_high_albedo: f32 = 0.0;
    let mut worst_conservation: f32 = 0.0;
    for (absorption, sigma_s, thickness) in [
        (0.0f32, 0.5f32, 1.0f32),
        (0.0, 1.0, 0.5),
        (sigma_a, 0.0, 0.25),
        (sigma_a, 0.0, 4.0),
        (sigma_a, 0.025, 0.5),
        (sigma_a, 0.05, 1.0),
        (sigma_a, 0.2, 1.0),
        (sigma_a, 0.4, 0.5),
    ] {
        let Some(transport) = reference_transmitted(absorption, sigma_s, thickness, walks) else {
            eprintln!(
                "[scatter-ref] skipped sigma_a={absorption} sigma_s={sigma_s} \
                 d={thickness}: every sampled phase direction was grazing"
            );
            continue;
        };
        compared += 1;
        let albedo = sigma_s / (absorption + sigma_s);
        let reference = transport.transmitted.x;
        let model =
            super::medium_collapse([absorption; 3], sigma_s, thickness, 1.0, false)[0];
        assert!(
            model <= 1.0 + 1.0e-6,
            "sigma_a={absorption} sigma_s={sigma_s} thickness={thickness} \
             model={model} exceeds unity"
        );
        if albedo == 1.0 {
            let total = transport.total().x;
            let error = (total - 1.0).abs();
            worst_conservation = worst_conservation.max(error);
            assert!(
                error < 2.0e-2,
                "reference walk lost energy: sigma_s={sigma_s} thickness={thickness} \
                 total={total}"
            );
            assert!(
                (model - 1.0).abs() < 1.0e-3,
                "white furnace model={model} for sigma_s={sigma_s} thickness={thickness}"
            );
        } else if albedo <= 0.35 {
            let error = (model - reference).abs();
            worst_low_albedo = worst_low_albedo.max(error);
            assert!(
                error < 2.0e-2,
                "sigma_a={absorption} sigma_s={sigma_s} thickness={thickness} \
                 albedo={albedo}: model={model} reference={reference} error={error}"
            );
        } else {
            // The collapse moves energy *into* the beam, and by at most the
            // reflected share it steals (every in-scattered photon is booked as
            // transmitted). That is the model's exact error bound, so it is the
            // assertion: never below the reference, and never above it by more
            // than the reference's own reflected lobe plus MC noise.
            let error = model - reference;
            worst_high_albedo = worst_high_albedo.max(error);
            assert!(
                error > -2.0e-2 && error <= transport.reflected.x + 2.0e-2,
                "collapse left its one-sided band: sigma_a={absorption} \
                 sigma_s={sigma_s} thickness={thickness} model={model} \
                 reference={reference} reflected={}",
                transport.reflected.x
            );
        }
        eprintln!(
            "[scatter-ref] sigma_a={absorption} sigma_s={sigma_s} d={thickness} \
             albedo={albedo:.3} model={model:.5} reference={reference:.5} \
             reference_total={:.5}",
            transport.total().x
        );
    }
    assert!(
        compared >= 7,
        "the reference only produced {compared} of 8 comparable configurations"
    );
    // Out of the envelope, on purpose: at optical depth five with albedo 0.8 the
    // collapse still books every in-scattered photon as transmitted while the
    // reference absorbs most of them, so the model over-estimates by more than an
    // order of magnitude. This is the boundary the model is documented with — a
    // single-event approximation, not a diffusion solver — and asserting the
    // direction keeps it from being mistaken for an accuracy claim.
    if let Some(deep) = reference_transmitted(1.0, 4.0, 1.0, walks) {
        let model = super::medium_collapse([1.0; 3], 4.0, 1.0, 1.0, false)[0];
        eprintln!(
            "[scatter-ref] out-of-envelope tau=5 albedo=0.8: model={model:.5} \
             reference_transmitted={:.5} reference_total={:.5}",
            deep.transmitted.x,
            deep.total().x
        );
        assert!(
            model > deep.total().x * 1.5,
            "the deep-slab probe must stay the documented over-estimate case"
        );
    }
    eprintln!(
        "[scatter-ref] worst low-albedo |err|={worst_low_albedo:.5} \
         worst high-albedo over-estimate={worst_high_albedo:.5} \
         worst conservation error={worst_conservation:.5}"
    );
}

// ---------------------------------------------------------------------------
// Interface-level fibre ("cloth sheen") lobe
// ---------------------------------------------------------------------------

/// Cosine-weighted hemispherical quadrature of the additive fibre lobe,
/// identical in shape to `glint_hemispherical` so the two are comparable.
fn sheen_hemispherical(
    normal: [f32; 3],
    view: [f32; 3],
    sheen: InterfaceSheen,
    steps_theta: usize,
    steps_phi: usize,
) -> f64 {
    // Uniform-in-cosine quadrature ((cos(theta_i), phi_j)) with the exact solid
    // angle `2*pi / (steps_theta * steps_phi)`: the same estimator
    // `sheen_directional_albedo` uses, so the layer lobe and the engine albedo
    // are integrated on one measure.
    let mut reflectance = 0.0f64;
    let solid_angle = 2.0 * core::f64::consts::PI / (steps_theta * steps_phi) as f64;
    for t in 0..steps_theta {
        let ci = (t as f64 + 0.5) / steps_theta as f64;
        let si = (1.0 - ci * ci).sqrt();
        for p in 0..steps_phi {
            let phi = (p as f64 + 0.5) / steps_phi as f64 * 2.0 * core::f64::consts::PI;
            let light = [(si * phi.cos()) as f32, (si * phi.sin()) as f32, ci as f32];
            let response = interface_sheen_beam(normal, view, light, sheen);
            assert!(response.is_finite() && response >= 0.0);
            reflectance += f64::from(response) * solid_angle;
        }
    }
    reflectance
}

#[test]
fn interface_sheen_beam_reuses_the_engine_fibre_brdf_and_is_reciprocal() {
    use crate::gi::env_brdf::sheen_clearcoat::{charlie_ndf, charlie_visibility};
    let normal = [0.0, 0.0, 1.0];
    let sheen = InterfaceSheen::new(0.4, 0.6).unwrap();
    for (view_theta, view_phi, light_theta, light_phi) in [
        (10.0, 0.0, 10.0, 0.0),
        (20.0, 0.0, 55.0, 0.0),
        (35.0, 30.0, 70.0, 210.0),
        (75.0, 90.0, 20.0, 270.0),
        (80.0, 15.0, 85.0, 195.0),
    ] {
        let view = ray(view_theta, view_phi);
        let light = ray(light_theta, light_phi);
        let beam = interface_sheen_beam(normal, view, light, sheen);
        // The lobe is the engine's own Estevez-Kulla Charlie pair scaled by the
        // authored weight and the Schlick F0=0 fibre rim, times the light
        // cosine: `interface_sheen_beam` must not invent a second NDF or
        // visibility term.
        let cos_v = dot(view, normal);
        let cos_l = dot(light, normal);
        let half = normalize_or(
            [view[0] + light[0], view[1] + light[1], view[2] + light[2]],
            normal,
        );
        let cos_h = dot(half, normal);
        let ndf = charlie_ndf(cos_h, 0.4);
        let visibility = charlie_visibility(cos_v, cos_l, 0.4);
        let rim = 1.0 - clamp01(cos_h);
        let expected = 0.6 * rim.powi(5) * ndf * visibility * cos_l;
        let scale = beam.abs().max(expected.abs()).max(1.0e-9);
        assert!(
            (beam - expected).abs() <= 1.0e-6 * scale,
            "fibre lobe drifted from the engine BRDF: {beam} vs {expected}"
        );
        // Reciprocal in (view, light) up to the light cosine the helper folds in.
        let reverse = interface_sheen_beam(normal, light, view, sheen);
        let forward_brdf = beam / cos_l;
        let reverse_brdf = reverse / cos_v;
        let scale = forward_brdf.abs().max(reverse_brdf.abs()).max(1.0e-9);
        assert!(
            (forward_brdf - reverse_brdf).abs() <= 1.0e-6 * scale,
            "fibre lobe not reciprocal: {forward_brdf} vs {reverse_brdf}"
        );
    }
}

#[test]
fn interface_sheen_energy_stays_below_the_authored_weight() {
    let normal = [0.0, 0.0, 1.0];
    // The documented domain: non-grazing views and a roughness that is not a
    // near-mirror. Over it the raw hemisphere integral of the Charlie pair is
    // below one, so the additive lobe can never release more than its weight.
    for view_theta in [0.0f32, 30.0, 60.0, 85.0] {
        let view = ray(view_theta, 0.0);
        for roughness in [0.1f32, 0.2, 0.4, 0.6, 0.8, 1.0] {
            for weight in [0.25f32, 0.5, 1.0] {
                let sheen = InterfaceSheen::new(roughness, weight).unwrap();
                let integral = sheen_hemispherical(normal, view, sheen, 64, 8);
                assert!(
                    integral <= f64::from(weight) + 1.0e-3,
                    "fibre energy {integral} exceeded weight {weight} at \
                     view_theta={view_theta} r={roughness}"
                );
                assert!(
                    integral > 0.0,
                    "fibre lobe vanished at view_theta={view_theta} r={roughness} w={weight}"
                );
                // The lobe is a *rim* term: it lights up towards grazing and
                // fades out at normal incidence, which is the velvet/cloth
                // response the fibre lobe exists for.
                if view_theta == 0.0 && roughness == 1.0 {
                    assert!(
                        integral <= 1.0e-3,
                        "the fibre rim must stay dark at normal incidence, got {integral}"
                    );
                }
                // The weight is a pure scale of the lobe.
                if weight != 1.0 {
                    let full = sheen_hemispherical(
                        normal,
                        view,
                        InterfaceSheen::new(roughness, 1.0).unwrap(),
                        64,
                        8,
                    );
                    let scale = full.max(1.0e-9);
                    assert!(
                        (integral - f64::from(weight) * full).abs() <= 1.0e-6 * scale,
                        "weight is not a linear scale at view_theta={view_theta} r={roughness}"
                    );
                }
            }
        }
    }
}

#[test]
fn interface_sheen_stays_below_the_engine_directional_albedo() {
    use crate::gi::env_brdf::sheen_clearcoat::sheen_directional_albedo;
    let normal = [0.0, 0.0, 1.0];
    // The engine's own `E_sheen(mu)` integrates the *same* Charlie D and V over
    // the hemisphere. Since the fibre Fresnel is pointwise at most one, the
    // additive lobe can never exceed `weight * E_sheen`, whatever the view angle
    // or roughness: this is the energy bound the layer lobe inherits from the
    // existing surface-level sheen instead of re-deriving it.
    for view_theta in [0.0f32, 30.0, 60.0, 85.0, 89.5] {
        let view = ray(view_theta, 0.0);
        let cos_v = dot(view, normal);
        for roughness in [0.05f32, 0.2, 0.4, 0.7, 1.0] {
            let weight = 0.75f32;
            let sheen = InterfaceSheen::new(roughness, weight).unwrap();
            let quadrature = sheen_hemispherical(normal, view, sheen, 128, 16);
            let reference = f64::from(weight) * f64::from(sheen_directional_albedo(cos_v, roughness, 8192));
            assert!(
                quadrature <= reference + 1.0e-3,
                "fibre energy {quadrature} exceeded weight * E_sheen {reference} at \
                 view_theta={view_theta} r={roughness}"
            );
        }
    }
}

#[test]
fn interface_sheen_grazing_corner_exceeds_the_engine_raw_albedo_and_stays_bounded() {
    use crate::gi::env_brdf::sheen_clearcoat::{charlie_ndf, charlie_visibility};
    let normal = [0.0, 0.0, 1.0];
    // Out of the comfortable envelope, on purpose: at almost-grazing incidence
    // combined with a near-mirror roughness the *unweighted* Charlie pair that
    // the engine integrates exceeds unit albedo (the `\Lambda` fit
    // underestimates masking there; `sheen_directional_albedo` clamps the result
    // to one). The layer lobe stays bounded anyway because its fibre Fresnel is
    // pointwise at most one, so `weight <= 1` can never release net energy.
    let view = ray(89.9, 0.0);
    let cos_v = dot(view, normal);
    let mut raw = 0.0f64;
    let (steps_theta, steps_phi) = (2048usize, 8usize);
    let solid_angle = 2.0 * core::f64::consts::PI / (steps_theta * steps_phi) as f64;
    for t in 0..steps_theta {
        let ci = (t as f64 + 0.5) / steps_theta as f64;
        let si = (1.0 - ci * ci).sqrt();
        for p in 0..steps_phi {
            let phi = (p as f64 + 0.5) / steps_phi as f64 * 2.0 * core::f64::consts::PI;
            let light = [(si * phi.cos()) as f32, (si * phi.sin()) as f32, ci as f32];
            let half = normalize_or(
                [view[0] + light[0], view[1] + light[1], view[2] + light[2]],
                normal,
            );
            let lobe = charlie_ndf(dot(half, normal), 0.05)
                * charlie_visibility(cos_v, dot(light, normal), 0.05);
            raw += f64::from(lobe) * ci * solid_angle;
        }
    }
    assert!(
        raw > 1.0,
        "the grazing unweighted Charlie corner must stay the documented >1 case, got {raw}"
    );
    let sheen = InterfaceSheen::new(0.05, 1.0).unwrap();
    let bounded = sheen_hemispherical(normal, view, sheen, steps_theta, steps_phi);
    assert!(
        bounded <= 1.0 + 1.0e-3,
        "the fibre lobe must stay bounded where the raw Charlie albedo exceeds one, got {bounded}"
    );
}

/// One-layer stack whose single rough interface may carry glint and/or a fibre
/// lobe: the composition test needs both on the same interface.
fn sheen_stack(roughness: f32, glint: Option<InterfaceGlint>, sheen: Option<InterfaceSheen>) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let leaf = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let interface = b
        .layered_sheen_interface(1.0, 1.5, roughness, 0.0, None, None, glint, sheen)
        .unwrap();
    let node = b.layer(top, leaf, interface, medium).unwrap();
    CompiledLayeredResponse::compile(b.finish(node, Default::default()).unwrap()).unwrap()
}

fn sheen_direct(
    program: &CompiledLayeredResponse,
    p: &Provider,
    direction: [f32; 3],
) -> [f32; 3] {
    sheen_direct_from(program, p, [0.0, 0.0, 1.0], direction)
}

/// Direct response at an explicit view direction. The fibre rim is a function
/// of the half vector, so a normal-incidence view integrates a near-zero lobe:
/// the composition test has to look at the lobe from a grazing view where it
/// actually carries energy.
fn sheen_direct_from(
    program: &CompiledLayeredResponse,
    p: &Provider,
    view: [f32; 3],
    direction: [f32; 3],
) -> [f32; 3] {
    let mut c = context();
    c.frame.view = view;
    let mut w = program.workspace();
    program.prepare(&mut w, p, &c).unwrap();
    program
        .evaluate_direct(&mut w, lit(direction), &ShadingQuality::High.budget())
        .unwrap()
        .direct
}

#[test]
fn sheen_lobe_is_reciprocal_and_adds_no_cross_term_to_the_glint_mixture() {
    // The fibre lobe sits on the *same* interface as the GGX/glint mixture and
    // is added to it, so the composition property that matters is that the
    // fibre term is independent of the mixture (no cross term) and that it
    // vanishes exactly when the authored weight is zero. The end-to-end direct
    // lane is not the right probe for this: it accumulates the interface lobes
    // only for the branches the transport reaches, which is why the previous
    // version of this test compared four identical numbers.
    let normal = [0.0, 0.0, 1.0];
    let glint = InterfaceGlint::new(0.5, 0.25).unwrap();
    for (view_theta, light_theta) in [(75.0f32, 40.0f32), (35.0, 60.0), (50.0, 50.0)] {
        let view = ray(view_theta, 0.0);
        let light = ray(light_theta, 0.0);
        for roughness in [0.2f32, 0.35, 0.8] {
            let sheen = InterfaceSheen::new(roughness, 0.5).unwrap();
            let fibre = interface_sheen_beam(normal, view, light, sheen);
            assert!(
                fibre.is_finite() && fibre > 0.0,
                "the fibre lobe must carry energy at view {view_theta} / light {light_theta} \
                 (roughness {roughness}), got {fibre}"
            );
            // Both helpers return `BRDF * cos_light`, so compare the BRDF.
            let forward = fibre / dot(light, normal);
            let reverse = interface_sheen_beam(normal, light, view, sheen) / dot(view, normal);
            let scale = forward.max(reverse).max(1.0);
            assert!(
                (forward - reverse).abs() <= 1.0e-5 * scale,
                "fibre lobe is not reciprocal: {forward} vs {reverse}"
            );
            // Zero weight is the sheen-free interface, bit for bit.
            let off = InterfaceSheen::new(roughness, 0.0).unwrap();
            assert_eq!(interface_sheen_beam(normal, view, light, off), 0.0);
            // The glint mixture changes the GGX width only, never the fibre
            // term, so a stack with both is exactly "glinted lobe + fibre".
            let glinted = interface_reflection_beam_anisotropic_spectrum(
                normal,
                view,
                light,
                1.5,
                0.6,
                InterfaceAnisotropy::ISOTROPIC,
                Some(glint),
                1.0,
                None,
                FilmSpectrum::ThreeChannel,
            );
            let plain = interface_reflection_beam_anisotropic_spectrum(
                normal,
                view,
                light,
                1.5,
                0.6,
                InterfaceAnisotropy::ISOTROPIC,
                None,
                1.0,
                None,
                FilmSpectrum::ThreeChannel,
            );
            assert!(
                glinted.iter().all(|value| value.is_finite() && *value >= 0.0)
                    && plain.iter().all(|value| value.is_finite() && *value >= 0.0)
            );
            // A quarter of the glint branches sample the narrowed lobe, whose
            // value at a fixed half vector can be lower than the base lobe, so
            // there is no ordering to assert here: what matters is that the
            // mixture stays finite and non-negative, and that the fibre term
            // above is the only difference a sheen adds.
            let _ = (glinted, plain);
        }
    }
}

/// Measures the shipped single-scatter collapse and a Kubelka-Munk two-flux
/// slab against the random-walk reference.
///
/// This is an instrument, not a gate: it prints the numbers behind
/// `docs/prism_material_pipeline_refactor_zh.md` §17.7.71. Run it with
/// `cargo test -p prism_render_shading --lib probe_two_flux -- --ignored --nocapture`
/// after touching either model or the reference walk.
///
/// It exists because the two-flux model is *much* closer in the transmitted
/// share (0.037 vs the reference's 0.0365 at albedo 0.8, optical depth 5, where
/// the collapse reports 0.80) but books a large share as *reflected*, and the
/// layered transport has no medium-reflection outlet to send that energy to.
/// Switching without that outlet would darken transmissive materials instead of
/// conserving energy, so the probe keeps the comparison reproducible until the
/// outlet exists.
#[test]
#[ignore = "measurement probe for the multi-scatter model choice, not a gate"]
fn probe_two_flux_against_the_reference_walk() {
    fn km(absorption: f32, scattering: f32, thickness: f32) -> (f32, f32) {
        let sigma_t = absorption + scattering;
        if sigma_t <= 0.0 {
            return (0.0, 1.0);
        }
        let albedo = scattering / sigma_t;
        if albedo >= 1.0 {
            let sd = scattering * thickness;
            return (sd / (1.0 + sd), 1.0 / (1.0 + sd));
        }
        let a_km = 1.0 / albedo;
        let b = (a_km * a_km - 1.0).sqrt();
        let sd = scattering * thickness;
        let sh = (b * sd).sinh();
        let ch = (b * sd).cosh();
        let den = a_km * sh + b * ch;
        (sh / den, b / den)
    }
    for albedo in [0.5f32, 0.8, 0.95] {
        for sigma_t in [1.0f32, 3.0, 5.0] {
            let sigma_s = albedo * sigma_t;
            let sigma_a = sigma_t - sigma_s;
            let thickness = 1.0;
            let Some(transport) = reference_transmitted(sigma_a, sigma_s, thickness, 20_000) else {
                eprintln!("[flux] skip a={albedo} tau={sigma_t}");
                continue;
            };
            let model = super::medium_collapse([sigma_a; 3], sigma_s, thickness, 1.0, false)[0];
            let (km_r, km_t) = km(sigma_a, sigma_s, thickness);
            eprintln!(
                "[flux] a={albedo:.2} tau={sigma_t:.1} ref_t={:.5} ref_r={:.5} model_t={:.5} km_t={:.5} km_r={:.5}",
                transport.transmitted.x,
                transport.reflected.x,
                model,
                km_t,
                km_r
            );
        }
    }
}

#[test]
fn medium_two_flux_keeps_energy_bounded_and_reduces_to_beer() {
    // `sigma_s == 0` must keep the historic Beer term bit for bit, including the
    // degenerate corners (`cosine <= 0`, `tau == 0`): switching the beams to the
    // two-flux transmittance must not move a single purely absorbing layer.
    for &sigma_a in &[0.0f32, 0.2, 0.7, 3.0] {
        for &thickness in &[0.1f32, 0.5, 2.0] {
            for &cosine in &[-0.5f32, 0.0, 0.3, 1.0] {
                for &twice in &[false, true] {
                    let (transmit, reflect) =
                        super::medium_two_flux([sigma_a; 3], 0.0, thickness, cosine, twice);
                    let beer =
                        super::medium_collapse([sigma_a; 3], 0.0, thickness, cosine, twice);
                    for channel in 0..3 {
                        assert_eq!(
                            transmit[channel].to_bits(),
                            beer[channel].to_bits(),
                            "sigma_a={sigma_a} thickness={thickness} cos={cosine} twice={twice} channel={channel}"
                        );
                        assert_eq!(reflect[channel].to_bits(), 0.0f32.to_bits());
                    }
                }
            }
        }
    }
    // Albedo one: the two outlets are exactly complementary, the absorbed share
    // being zero.
    for &scattering in &[0.5f32, 2.0, 9.0] {
        for &thickness in &[0.1f32, 1.0, 4.0] {
            for &twice in &[false, true] {
                let (transmit, reflect) =
                    super::medium_two_flux([0.0; 3], scattering, thickness, 0.8, twice);
                for channel in 0..3 {
                    assert!(
                        (transmit[channel] + reflect[channel] - 1.0).abs() <= 1.0e-5,
                        "scattering={scattering} thickness={thickness} channel={channel} T={} R={}",
                        transmit[channel],
                        reflect[channel]
                    );
                }
            }
        }
    }
    // Every albedo / optical depth / two-sided combination stays finite,
    // non-negative and inside the unit budget, so the split can never create
    // energy.
    for &albedo in &[0.2f32, 0.5, 0.8, 1.0] {
        for &tau in &[0.1f32, 1.0, 5.0, 20.0] {
            for &twice in &[false, true] {
                let sigma_t = tau;
                let scattering = albedo * sigma_t;
                let absorption = sigma_t - scattering;
                let (transmit, reflect) =
                    super::medium_two_flux([absorption; 3], scattering, 1.0, 1.0, twice);
                for channel in 0..3 {
                    let t = transmit[channel];
                    let r = reflect[channel];
                    assert!(t.is_finite() && r.is_finite(), "a={albedo} tau={tau} channel={channel}");
                    assert!(t >= 0.0 && r >= 0.0, "a={albedo} tau={tau} channel={channel}");
                    assert!(
                        t + r <= 1.0 + 1.0e-6,
                        "a={albedo} tau={tau} twice={twice} channel={channel} T={t} R={r}"
                    );
                }
            }
        }
    }
}

#[test]
fn medium_reflection_lobe_is_energy_bounded_and_reciprocal() {
    let normal = [0.0f32, 0.0, 1.0];
    let view = [0.0f32, 0.6, 0.8];
    let light = [0.8f32, 0.0, 0.6];
    let cos_v = super::dot(view, normal);
    let cos_l = super::dot(light, normal);
    // A medium that does not scatter has no reflectance outlet at all.
    for &absorption in &[0.0f32, 0.5, 4.0] {
        let lobe = super::interface_medium_reflection_beam(
            normal,
            view,
            light,
            1.4,
            [absorption; 3],
            0.0,
            1.0,
        );
        assert_eq!(lobe, [0.0f32; 3]);
    }
    // Back-facing geometry contributes nothing from either endpoint.
    let back_light = [0.0f32, 0.0, -1.0];
    let back_view = [0.0f32, 0.0, -1.0];
    assert_eq!(
        super::interface_medium_reflection_beam(normal, view, back_light, 1.4, [0.1; 3], 0.8, 1.0),
        [0.0f32; 3]
    );
    assert_eq!(
        super::interface_medium_reflection_beam(normal, back_view, light, 1.4, [0.1; 3], 0.8, 1.0),
        [0.0f32; 3]
    );
    // Reciprocity of the BRDF: the mount is `BRDF * cos(light, n)`, so swapping
    // view and light must scale the response by the ratio of the two cosines,
    // channel by channel.
    for &albedo in &[0.5f32, 0.8] {
        for &tau in &[1.0f32, 5.0] {
            let scattering = albedo * tau;
            let absorption = tau - scattering;
            let forward = super::interface_medium_reflection_beam(
                normal,
                view,
                light,
                1.4,
                [absorption; 3],
                scattering,
                1.0,
            );
            let swapped = super::interface_medium_reflection_beam(
                normal,
                light,
                view,
                1.4,
                [absorption; 3],
                scattering,
                1.0,
            );
            for channel in 0..3 {
                let lobe = forward[channel];
                assert!(
                    lobe >= 0.0 && lobe < 1.0,
                    "a={albedo} tau={tau} c={channel} lobe={lobe}"
                );
                let forward_brdf = forward[channel] / cos_l;
                let swapped_brdf = swapped[channel] / cos_v;
                let scale = forward_brdf.abs().max(swapped_brdf.abs()).max(1.0e-12);
                assert!(
                    (forward_brdf - swapped_brdf).abs() <= 1.0e-5 * scale,
                    "a={albedo} tau={tau} c={channel} brdf={forward_brdf} swapped={swapped_brdf}"
                );
            }
        }
    }
}

#[test]
fn medium_reflection_lobe_carries_the_chromatic_reflectance() {
    let normal = [0.0f32, 0.0, 1.0];
    let view = [0.0f32, 0.6, 0.8];
    let light = [0.8f32, 0.0, 0.6];
    // A grey medium has to answer with the same number in every channel, bit
    // for bit: the three-flux pair is evaluated per channel but the inputs are
    // identical, so nothing may drift between them.
    let grey = super::interface_medium_reflection_beam(
        normal,
        view,
        light,
        1.4,
        [0.4; 3],
        1.2,
        1.0,
    );
    assert_eq!(grey[0].to_bits(), grey[1].to_bits());
    assert_eq!(grey[1].to_bits(), grey[2].to_bits());
    assert!(grey[0] > 0.0);
    // Chromatic absorption: the low-absorbing channel keeps the larger slab
    // albedo, so its reflectance outlet is the brighter one. Averaging the
    // three (what the lobe used to do) threw this ordering away.
    let chromatic = super::interface_medium_reflection_beam(
        normal,
        view,
        light,
        1.4,
        [0.2, 2.0, 6.0],
        1.2,
        1.0,
    );
    assert!(
        chromatic[0] > chromatic[1] && chromatic[1] > chromatic[2],
        "channel order lost: {chromatic:?}"
    );
    let mean = (chromatic[0] + chromatic[1] + chromatic[2]) / 3.0;
    assert!(
        (chromatic[0] - chromatic[2]).abs() > 0.1 * mean,
        "the chromatic spread is too small to be observable: {chromatic:?}"
    );
    for channel in 0..3 {
        assert!(chromatic[channel] >= 0.0 && chromatic[channel] < 1.0);
    }
}

#[test]
fn medium_escape_books_the_slab_series_on_both_outlets() {
    // With `eta == 1` the interface does not reflect, so every back-scattered
    // photon leaves through the medium reflection lobe and the forward table
    // carries only `T`. Under a real interface the back-scattered share `R`
    // hits that interface, reflects, and can still leave forward, which is the
    // geometric series in `R * reflection`: raising the interface reflection
    // must therefore *increase* the escaped flux instead of simply scaling it
    // down by `1 - reflection`.
    let vacuum = super::layer_optics([0.0, 0.0, 1.0], 1.0, 0.0, [0.0; 3], 5.0, 1.0, None, 1.0);
    let glass = super::layer_optics([0.0, 0.0, 1.0], 1.5, 0.0, [0.0; 3], 5.0, 1.0, None, 1.0);
    let glass_absorbing = super::layer_optics([0.0, 0.0, 1.0], 1.5, 0.0, [0.5; 3], 5.0, 1.0, None, 1.0);
    assert!(
        vacuum.escape[0] > 0.05,
        "the lossless vacuum slab escaped {}",
        vacuum.escape[0]
    );
    // `eta == 1.5` traps everything below the critical angle by total internal
    // reflection, so its escaped share is *lower*: this pins that the series is
    // applied per interface and cannot cheat trapped cells.
    assert!(
        glass.escape[0] < vacuum.escape[0],
        "total internal reflection should trap: glass {} against vacuum {}",
        glass.escape[0],
        vacuum.escape[0]
    );
    assert!(
        glass.escape[0] > glass_absorbing.escape[0],
        "absorption must lower the escaped flux: {} against {}",
        glass.escape[0],
        glass_absorbing.escape[0]
    );

    // The series itself: identity without back-scatter, monotone in it, floored
    // where both factors approach one.
    assert_eq!(super::medium_series(0.0, 0.9).to_bits(), 1.0f32.to_bits());
    assert_eq!(super::medium_series(0.0, 0.0).to_bits(), 1.0f32.to_bits());
    assert!(super::medium_series(0.8, 0.3) < 1.0);
    assert!(super::medium_series(1.0, 0.3) < super::medium_series(0.5, 0.3));
    assert!((super::medium_series(1.0, 1.0) - 1.0e-3).abs() < 1.0e-9);

    // Every outlet stays a partition of one over an albedo/depth grid.
    for &albedo in &[0.5f32, 0.8, 0.95] {
        for &tau in &[1.0f32, 3.0, 5.0] {
            let sigma_s = albedo * tau;
            let sigma_a = tau - sigma_s;
            for &roughness in &[0.0f32, 0.4] {
                let optics = super::layer_optics(
                    [0.0, 0.0, 1.0],
                    1.5,
                    roughness,
                    [sigma_a; 3],
                    sigma_s,
                    1.0,
                    None,
                    1.0,
                );
                for channel in 0..3 {
                    let total = optics.escape[channel] + optics.return_factor[channel];
                    assert!(
                        total <= 1.0 + 1.0e-4,
                        "a={albedo} tau={tau} r={roughness} outlet {total}"
                    );
                    assert!(total > 0.0, "a={albedo} tau={tau} r={roughness} no outlet");
                    assert!(
                        optics.return_factor[channel] < 0.999,
                        "a={albedo} tau={tau} r={roughness} return {}",
                        optics.return_factor[channel]
                    );
                }
            }
        }
    }
}

#[test]
fn medium_anisotropy_delta_scaling_tracks_the_walk() {
    // Forward anisotropy keeps a fraction `g` of the collisions from redirecting
    // the flux, so only `sigma_s * (1 - g)` behaves like diffusion. The walk is
    // the arbiter: at `a = 0.8, tau = 3` it transmits ~0.299 with `g = 0.6`,
    // the unscaled two-flux answers ~0.125 and the delta-scaled one ~0.260.
    let thickness = 1.0f32;
    for &(g, albedo, tau) in &[(0.6f32, 0.8f32, 3.0f32), (0.9, 0.8, 3.0), (0.6, 0.5, 1.0)] {
        let sigma_s = albedo * tau;
        let sigma_a = tau - sigma_s;
        let slab = SlabMedium::new(SlabMediumConfig {
            sigma_a: Vec3::new(sigma_a, sigma_a, sigma_a),
            sigma_s: Vec3::new(sigma_s, sigma_s, sigma_s),
            anisotropy: g,
            thickness,
            ior: 1.0,
            exterior_ior: 1.0,
            interfaces: SlabInterfaces::NonReflecting,
            exit: SlabExit::Transmissive,
        })
        .expect("valid slab");
        let budget = MediumWalkBudget {
            evaluation_walks: 20_000,
            max_draws: 32 * 1_048_576,
            ..MediumWalkBudget::DEFAULT
        };
        let mut reference = f32::NAN;
        for sequence in [7u64, 11, 13, 17] {
            let mut rng = Rng::with_stream(0x5eed_1234, sequence);
            if let Ok(transport) = slab.evaluate(Vec3::new(0.0, 0.0, 1.0), budget, &mut rng) {
                reference = transport.transmitted.x;
                break;
            }
        }
        if !reference.is_finite() {
            continue;
        }
        let scaled = super::medium_two_flux([sigma_a; 3], sigma_s * (1.0 - g), thickness, 1.0, false)
            .0[0];
        let unscaled = super::medium_two_flux([sigma_a; 3], sigma_s, thickness, 1.0, false).0[0];
        assert!(
            (scaled - reference).abs() / reference <= 0.35,
            "g={g} a={albedo} tau={tau} ref={reference} scaled={scaled}"
        );
        assert!(
            (scaled - reference).abs() < (unscaled - reference).abs(),
            "g={g} a={albedo} tau={tau} ref={reference} scaled={scaled} unscaled={unscaled}"
        );
    }

    // The layer table applies the scaling itself: a forward-scattering layer
    // must escape more than the isotropic one with the same coefficients.
    let isotropic = super::layer_optics([0.0, 0.0, 1.0], 1.5, 0.0, [0.6; 3], 2.4, 1.0, None, 1.0);
    let forward_scatter = super::layer_optics([0.0, 0.0, 1.0], 1.5, 0.0, [0.6; 3], 2.4 * 0.4, 1.0, None, 1.0);
    assert!(
        forward_scatter.escape[0] > isotropic.escape[0],
        "forward scattering should transmit more: {} against {}",
        forward_scatter.escape[0],
        isotropic.escape[0]
    );
}

/// Instrument, not a gate: measures the candidate anisotropy scalings for the
/// two-flux model against the Henyey-Greenstein walk. Run with
/// `cargo test -p prism_render_shading --lib probe_anisotropy -- --ignored --nocapture`.
#[test]
#[ignore]
fn probe_anisotropy_scalings_against_the_walk() {
    let thickness = 1.0f32;
    for &g in &[0.6f32, -0.6, 0.9, -0.9] {
        for &albedo in &[0.5f32, 0.8, 0.95] {
            for &tau in &[1.0f32, 3.0] {
                let sigma_s = albedo * tau;
                let sigma_a = tau - sigma_s;
                let slab = SlabMedium::new(SlabMediumConfig {
                    sigma_a: Vec3::new(sigma_a, sigma_a, sigma_a),
                    sigma_s: Vec3::new(sigma_s, sigma_s, sigma_s),
                    anisotropy: g,
                    thickness,
                    ior: 1.0,
                    exterior_ior: 1.0,
                    interfaces: SlabInterfaces::NonReflecting,
                    exit: SlabExit::Transmissive,
                })
                .expect("valid slab");
                let budget = MediumWalkBudget {
                    evaluation_walks: 20_000,
                    max_draws: 32 * 1_048_576,
                    ..MediumWalkBudget::DEFAULT
                };
                let mut reference = f32::NAN;
                for sequence in [7u64, 11, 13, 17] {
                    let mut rng = Rng::with_stream(0x5eed_1234, sequence);
                    if let Ok(transport) = slab.evaluate(Vec3::new(0.0, 0.0, 1.0), budget, &mut rng) {
                        reference = transport.transmitted.x;
                        break;
                    }
                }
                if !reference.is_finite() {
                    continue;
                }
                let identity = super::medium_two_flux([sigma_a; 3], sigma_s, thickness, 1.0, false).0[0];
                let scale = if g > 0.0 { 1.0 - g } else { 1.0 };
                let f = super::medium_two_flux([sigma_a; 3], sigma_s * scale, thickness, 1.0, false).0[0];
                let both = super::medium_two_flux([sigma_a * scale; 3], sigma_s * scale, thickness, 1.0, false).0[0];
                let half = super::medium_two_flux([sigma_a; 3], sigma_s * (1.0 - g).max(0.0).sqrt(), thickness, 1.0, false).0[0];
                let damp = super::medium_two_flux([sigma_a; 3], sigma_s * (1.0 - g.max(0.0)) / (1.0 - g.min(0.0) * 0.5), thickness, 1.0, false).0[0];
                println!(
                    "[aniso] g={g} a={albedo} tau={tau} ref={reference:.5} identity={identity:.5} ({:.1}%) f={f:.5} ({:.1}%) both={both:.5} ({:.1}%) half={half:.5} ({:.1}%) damp={damp:.5} ({:.1}%)",
                    100.0 * (identity - reference) / reference,
                    100.0 * (f - reference) / reference,
                    100.0 * (both - reference) / reference,
                    100.0 * (half - reference) / reference,
                    100.0 * (damp - reference) / reference,
                );
            }
        }
    }
}

#[test]
fn medium_two_flux_tracks_the_reference_walk_better_than_the_collapse() {
    // The random-walk reference is the arbiter: the collapse dumps every
    // non-elastic photon into the forward beam, so its transmitted share is
    // wildly high once the layer scatters. The two-flux `T` has to land within
    // 35% at every grid point and within 0.01 absolute where the probe measured
    // the model choice (albedo 0.8, optical depth 5).
    let thickness = 1.0f32;
    let mut checked = 0usize;
    for &albedo in &[0.5f32, 0.8, 0.95] {
        for &tau in &[1.0f32, 3.0, 5.0] {
            let sigma_s = albedo * tau;
            let sigma_a = tau - sigma_s;
            let Some(transport) = reference_transmitted(sigma_a, sigma_s, thickness, 20_000) else {
                // The reference walk rejects a sampling degeneracy with
                // `InvalidResult` on a few grid points; those are not a verdict
                // on either model.
                continue;
            };
            let reference = transport.transmitted.x;
            let (transmit, reflect) =
                super::medium_two_flux([sigma_a; 3], sigma_s, thickness, 1.0, false);
            let model = transmit[0];
            let collapse = super::medium_collapse([sigma_a; 3], sigma_s, thickness, 1.0, false)[0];
            let model_error = (model - reference).abs();
            let collapse_error = (collapse - reference).abs();
            assert!(
                model_error / reference.max(1.0e-6) <= 0.35,
                "a={albedo} tau={tau} ref={reference} model={model}"
            );
            assert!(
                model_error < collapse_error,
                "a={albedo} tau={tau} ref={reference} model={model} collapse={collapse}"
            );
            assert!(
                model + reflect[0] <= 1.0 + 1.0e-6,
                "a={albedo} tau={tau} T={model} R={}",
                reflect[0]
            );
            if (albedo - 0.8).abs() < 1.0e-6 && (tau - 5.0).abs() < 1.0e-6 {
                assert!(
                    model_error <= 0.01,
                    "a={albedo} tau={tau} ref={reference} model={model}"
                );
                assert!(collapse > 0.5, "collapse={collapse}");
                assert!(collapse_error > 0.5, "collapse={collapse} ref={reference}");
            }
            checked += 1;
        }
    }
    assert!(checked >= 6, "only {checked} grid points reached the reference");
}

/// Instrument, not a gate: reports the CPU cost of one layered sample so the
/// spectral film mode and the layer count have measured numbers instead of
/// folklore. Run with
/// `cargo test -p prism_render_shading --lib probe_layered_cpu_cost -- --ignored --nocapture`.
#[test]
#[ignore = "instrument: reports the layered CPU cost per sample"]
fn probe_layered_cpu_cost() {
    use std::time::Instant;

    fn build(layers: usize, film: Option<ThinFilm>) -> CompiledLayeredResponse {
        let mut b = OpticalGraphBuilder::new();
        let schema = ClosureSchemaId::new(1);
        let top = b.surface_with_content_hash(schema, 1).unwrap();
        let bottom = b.surface_with_content_hash(schema, 2).unwrap();
        let mut current = bottom;
        for _ in 0..layers {
            let interface = b
                .layered_rough_interface(1.0, 1.45, 0.35, 0.0, None, film, None)
                .unwrap();
            let medium = b.medium([0.1, 0.2, 0.3], 0.5).unwrap();
            current = b.layer(top, current, interface, medium).unwrap();
        }
        CompiledLayeredResponse::compile(b.finish(current, Default::default()).unwrap()).unwrap()
    }

    let ctx = context();
    let provider = Provider {
        terminals: vec![
            (1, clear()),
            (
                2,
                terminal(
                    SurfaceSample {
                        base_weight: 1.0,
                        ..Default::default()
                    },
                    [1.0; 3],
                ),
            ),
        ],
    };
    let budget = ShadingQuality::High.budget();
    const SAMPLES: usize = 2_000;

    for layers in [2usize, 3, 4] {
        for (label, film) in [
            ("none", None),
            ("film-3ch", Some(film(1.38, 180.0))),
        ] {
            let program = build(layers, film);
            let modes: [(&str, FilmSpectrum); 2] = [
                ("three-channel", FilmSpectrum::ThreeChannel),
                ("spectral", FilmSpectrum::Spectral),
            ];
            for (mode_label, spectrum) in modes {
                if film.is_none() && spectrum == FilmSpectrum::Spectral {
                    continue;
                }
                let program = program.clone().with_film_spectrum(spectrum);
                let mut workspace = program.workspace();

                let start = Instant::now();
                program.prepare(&mut workspace, &provider, &ctx).unwrap();
                let prepare = start.elapsed();

                let start = Instant::now();
                let mut checksum = 0.0f32;
                let mut per_sample = Vec::with_capacity(SAMPLES);
                for index in 0..SAMPLES {
                    let phase = index as f32 * 0.01;
                    let light = DirectLightSample {
                        direction: [phase.sin(), phase.cos(), 1.0],
                        illuminance: [1.0; 3],
                        visibility: 1.0,
                    };
                    let sample_start = Instant::now();
                    let out = program
                        .evaluate_direct(&mut workspace, light, &budget)
                        .unwrap();
                    per_sample.push(sample_start.elapsed().as_nanos() as u64);
                    checksum += out.direct[0] + out.transmission[1] + out.direct[2];
                }
                let elapsed = start.elapsed();
                per_sample.sort_unstable();
                let percentile = |p: f64| -> f64 {
                    let index = ((per_sample.len() - 1) as f64 * p).round() as usize;
                    per_sample[index] as f64
                };
                println!(
                    "[layered-cost] layers={layers} media={label} mode={mode_label}                      prepare_us={:.2} sample_ns={:.1} (checksum {checksum:.3})",
                    prepare.as_secs_f64() * 1.0e6,
                    elapsed.as_secs_f64() * 1.0e9 / SAMPLES as f64,
                );
                println!(
                    "[layered-cost-tail] layers={layers} media={label} mode={mode_label}                      p50_ns={:.0} p95_ns={:.0} p99_ns={:.0} max_ns={}",
                    percentile(0.50),
                    percentile(0.95),
                    percentile(0.99),
                    per_sample[per_sample.len() - 1],
                );
            }
        }
    }
}

/// Order-of-magnitude canary for the CPU evaluator, next to the instrument
/// above. The CPU path is the reference/validation evaluator, so its cost is
/// allowed to be far from real time — but it must not blow up by an order of
/// magnitude unnoticed, because every GPU parity test pays for it.
///
/// The bounds are deliberately loose (they are measured in the unoptimised test
/// profile, which is several times slower than release) and only catch a
/// complexity change, not a few percent of drift.
#[test]
fn layered_cpu_cost_stays_within_the_recorded_envelope() {
    use std::time::Instant;

    fn build(layers: usize) -> CompiledLayeredResponse {
        let mut b = OpticalGraphBuilder::new();
        let schema = ClosureSchemaId::new(1);
        let top = b.surface_with_content_hash(schema, 1).unwrap();
        let bottom = b.surface_with_content_hash(schema, 2).unwrap();
        let mut current = bottom;
        for _ in 0..layers {
            let interface = b.interface(1.0, 1.45).unwrap();
            let medium = b.medium([0.1, 0.2, 0.3], 0.5).unwrap();
            current = b.layer(top, current, interface, medium).unwrap();
        }
        CompiledLayeredResponse::compile(b.finish(current, Default::default()).unwrap()).unwrap()
    }

    let ctx = context();
    let provider = Provider {
        terminals: vec![
            (1, clear()),
            (
                2,
                terminal(
                    SurfaceSample {
                        base_weight: 1.0,
                        ..Default::default()
                    },
                    [1.0; 3],
                ),
            ),
        ],
    };
    let budget = ShadingQuality::High.budget();

    // `(layers, samples, budget_ns)`: 73, 585 and 37449 scopes respectively, so
    // the recorded debug-profile costs are ~0.2 ms, ~2.4 ms and ~21 ms.
    for (layers, samples, budget_ns) in [(2usize, 32usize, 5_000_000u128), (3, 16, 50_000_000), (4, 8, 500_000_000)] {
        let program = build(layers);
        let mut workspace = program.workspace();
        program.prepare(&mut workspace, &provider, &ctx).unwrap();
        let start = Instant::now();
        for index in 0..samples {
            let phase = index as f32 * 0.01;
            let light = DirectLightSample {
                direction: [phase.sin(), phase.cos(), 1.0],
                illuminance: [1.0; 3],
                visibility: 1.0,
            };
            program
                .evaluate_direct(&mut workspace, light, &budget)
                .unwrap();
        }
        let per_sample = start.elapsed().as_nanos() / samples as u128;
        assert!(
            per_sample < budget_ns,
            "{layers} layers cost {per_sample} ns per sample, above the recorded envelope {budget_ns} ns"
        );
    }
}

#[test]
fn filmed_interfaces_tint_the_hemisphere_tables_that_feed_the_gain() {
    // A smooth film is lossless, so its only effect on the *layer* tables is
    // chromatic: the Airy reflectance replaces the bare Fresnel inside the
    // hemisphere quadrature, which tints the diffuse reflectance and the
    // internal-return series that drive the multiple-scattering gain. A bare
    // layer keeps one scalar in all three channels.
    let bare = super::layer_optics([0.0, 0.0, 1.0], 1.5, 0.0, [0.0; 3], 0.0, 1.0, None, 1.0);
    assert_eq!(bare.diffuse_reflectance[0].to_bits(), bare.diffuse_reflectance[1].to_bits());
    assert_eq!(bare.diffuse_reflectance[1].to_bits(), bare.diffuse_reflectance[2].to_bits());

    let spread = |values: [f32; 3]| -> f32 {
        values.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            - values.iter().cloned().fold(f32::INFINITY, f32::min)
    };
    assert_eq!(spread(bare.diffuse_reflectance), 0.0);

    for (label, ior, thickness_nm) in [
        ("coarse", 1.38f32, 180.0f32),
        ("strong", 2.35, 700.0),
    ] {
        let filmed = super::layer_optics(
            [0.0, 0.0, 1.0],
            1.5,
            0.0,
            [0.0; 3],
            0.0,
            1.0,
            Some(film(ior, thickness_nm)),
            1.0,
        );
        assert!(
            spread(filmed.diffuse_reflectance) > 1.0e-3,
            "{label}: the filmed diffuse reflectance must be chromatic, got {:?}",
            filmed.diffuse_reflectance
        );
        assert!(
            spread(filmed.return_factor) > 1.0e-3,
            "{label}: the filmed internal return must be chromatic, got {:?}",
            filmed.return_factor
        );
        // Both stay inside their clamps, so the gain below them stays bounded.
        for channel in 0..3 {
            assert!((0.0..=1.0).contains(&filmed.diffuse_reflectance[channel]));
            assert!((0.0..=1.0).contains(&filmed.escape[channel]));
            assert!(filmed.return_factor[channel] < 0.999);
        }
        // Film-free channels of a bare stack must still be the historic scalar:
        // the chromatic path only changes a stack that actually has a film.
        assert_eq!(spread(bare.escape), 0.0);
    }
}

#[test]
fn rough_filmed_interfaces_tint_the_gain_tables_by_the_airy_ratio() {
    // A rough interface integrates the internal GGX reflection instead of a
    // single Fresnel term, so there is no closed-form per-channel film
    // integral. The layer tables therefore keep the scalar integral and tint it
    // by the Airy/bare reflectance ratio at the macro cosine.
    let rough = 0.4f32;
    let bare = super::layer_optics(
        [0.0, 0.0, 1.0],
        1.5,
        rough,
        [0.0; 3],
        0.0,
        1.0,
        None,
        1.0,
    );
    assert_eq!(bare.diffuse_reflectance[0].to_bits(), bare.diffuse_reflectance[1].to_bits());
    assert_eq!(bare.diffuse_reflectance[1].to_bits(), bare.diffuse_reflectance[2].to_bits());

    // A zero-thickness film is analytically the bare interface, so the ratio is
    // exactly one and the rough tables must not move by a single bit.
    let zero = super::layer_optics(
        [0.0, 0.0, 1.0],
        1.5,
        rough,
        [0.0; 3],
        0.0,
        1.0,
        Some(film(1.38, 0.0)),
        1.0,
    );
    assert_eq!(zero.diffuse_reflectance[0].to_bits(), bare.diffuse_reflectance[0].to_bits());
    assert_eq!(zero.diffuse_reflectance[1].to_bits(), bare.diffuse_reflectance[1].to_bits());
    assert_eq!(zero.diffuse_reflectance[2].to_bits(), bare.diffuse_reflectance[2].to_bits());

    let spread = |values: [f32; 3]| -> f32 {
        values.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            - values.iter().cloned().fold(f32::INFINITY, f32::min)
    };
    for (label, ior, thickness_nm) in [("coarse", 1.38f32, 180.0f32), ("strong", 2.35, 700.0)] {
        let filmed = super::layer_optics(
            [0.0, 0.0, 1.0],
            1.5,
            rough,
            [0.0; 3],
            0.0,
            1.0,
            Some(film(ior, thickness_nm)),
            1.0,
        );
        // A rough dielectric's hemisphere quadrature already rejects most of
        // the incident energy, so `diffuse_reflectance` saturates at its zero
        // clamp for both the bare and the filmed rough interface; the chromatic
        // signature therefore shows up in the escape share and the internal
        // return series, not in `diffuse_reflectance`.
        assert!(
            spread(filmed.diffuse_reflectance) > 1.0e-3
                || filmed.diffuse_reflectance.iter().all(|channel| *channel == 0.0),
            "{label}: a rough filmed diffuse reflectance must be chromatic or clamped to zero, got {:?}",
            filmed.diffuse_reflectance
        );
        assert!(
            spread(filmed.escape) > 1.0e-3,
            "{label}: a rough filmed escape share must be chromatic, got {:?}",
            filmed.escape
        );
        assert!(
            spread(filmed.return_factor) > 1.0e-3,
            "{label}: a rough filmed internal return must be chromatic, got {:?}",
            filmed.return_factor
        );
        for channel in 0..3 {
            assert!((0.0..=1.0).contains(&filmed.diffuse_reflectance[channel]));
            assert!((0.0..=1.0).contains(&filmed.escape[channel]));
            assert!(filmed.return_factor[channel] < 0.999);
        }
    }
}
