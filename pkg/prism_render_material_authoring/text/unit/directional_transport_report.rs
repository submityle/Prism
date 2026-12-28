use super::*;
use prism_render_material::directional_transport::{
    linear_layer_stack, DirectionalTransportPlan, TransportOp, MAX_EXPANDED_SCOPES,
    MAX_LEAF_BRANCHES, MAX_STATIC_EXPANDED_NODES,
};
use prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES;
use prism_render_material::rough_transport::ROUGH_LOBE_COUNTS;
use prism_render_material::directional_codegen::{
    compile_directional_optical_response_body, DirectionalOpticalTerminal,
};
use prism_render_material::{GpuSurfaceParameters, OpticalGraphBuilder};

#[test]
fn directional_work_is_a_structural_count_and_can_be_budgeted() {
    let program = layered(false, 0, false);
    let target = profile();
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Ok(None),
        },
        &target,
    ));
    assert_eq!(report.version, COMPILE_REPORT_VERSION);
    for (resource, count) in [
        (CompileResource::DirectionalContexts, 2),
        (CompileResource::DirectionalEvaluations, 3),
        (CompileResource::DirectionalTerminalEvaluations, 2),
    ] {
        assert_eq!(report.costs[&resource], CompileObservation::Known(count));
    }
    assert_eq!(
        report.costs[&CompileResource::ExpandedInstructions],
        CompileObservation::Unknown(CompileUnknown::NotDerivable)
    );
    assert_eq!(
        report.costs[&CompileResource::GpuTimeNanoseconds],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    // The report's selected topology and source IDs remain diagnostic data.
    let renamed = layered(false, 100, true);
    let second = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &renamed,
            source: Ok(None),
        },
        &target,
    ));
    assert_eq!(report.costs, second.costs);
    let mut constrained = target;
    constrained
        .limits
        .insert(CompileResource::DirectionalTerminalEvaluations, 1);
    let rejected = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Ok(None),
        },
        &constrained,
    ));
    assert_eq!(rejected.decision, CompileDecision::Rejected);
    assert!(rejected
        .diagnostics
        .iter()
        .any(|d| d.code == CompileReportDiagnosticCode::BudgetExceeded));
}

#[derive(Clone, Copy, Debug)]
enum NonlinearRoughTopology {
    MixedLayers,
    CoverageStack,
    LayerOverMix,
}

fn nonlinear_rough_program(topology: NonlinearRoughTopology, hash_offset: u64) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let root = match topology {
        NonlinearRoughTopology::MixedLayers => {
            let top_a = b
                .surface_with_content_hash(schema, 1 + hash_offset)
                .unwrap();
            let bottom_a = b
                .surface_with_content_hash(schema, 2 + hash_offset)
                .unwrap();
            let top_b = b
                .surface_with_content_hash(schema, 3 + hash_offset)
                .unwrap();
            let bottom_b = b
                .surface_with_content_hash(schema, 4 + hash_offset)
                .unwrap();
            let interface_a = b.rough_interface(1.0, 1.5, 0.45).unwrap();
            let interface_b = b.rough_interface(1.5, 1.0, 0.65).unwrap();
            let medium_a = b.medium([0.1, 0.2, 0.3], 0.25).unwrap();
            let medium_b = b.medium([0.05, 0.1, 0.2], 0.15).unwrap();
            let layer_a = b.layer(top_a, bottom_a, interface_a, medium_a).unwrap();
            let layer_b = b.layer(top_b, bottom_b, interface_b, medium_b).unwrap();
            let weight = b.scalar(0.35).unwrap();
            b.mix(layer_a, layer_b, weight).unwrap()
        }
        NonlinearRoughTopology::CoverageStack => {
            let top = b
                .surface_with_content_hash(schema, 1 + hash_offset)
                .unwrap();
            let middle = b
                .surface_with_content_hash(schema, 2 + hash_offset)
                .unwrap();
            let substrate = b
                .surface_with_content_hash(schema, 3 + hash_offset)
                .unwrap();
            let outer_interface = b.rough_interface(1.0, 1.5, 0.3).unwrap();
            let inner_interface = b.rough_interface(1.5, 1.0, 0.7).unwrap();
            let outer_medium = b.medium([0.08, 0.12, 0.16], 0.2).unwrap();
            let inner_medium = b.medium([0.04, 0.06, 0.08], 0.1).unwrap();
            let inner = b
                .layer(middle, substrate, inner_interface, inner_medium)
                .unwrap();
            let outer = b
                .layer(top, inner, outer_interface, outer_medium)
                .unwrap();
            let mask = b.coverage_mask(0.85).unwrap();
            b.coverage(outer, mask).unwrap()
        }
        NonlinearRoughTopology::LayerOverMix => {
            let top = b
                .surface_with_content_hash(schema, 1 + hash_offset)
                .unwrap();
            let substrate_a = b
                .surface_with_content_hash(schema, 2 + hash_offset)
                .unwrap();
            let substrate_b = b
                .surface_with_content_hash(schema, 3 + hash_offset)
                .unwrap();
            let interface = b.rough_interface(1.5, 1.0, 0.5).unwrap();
            let medium = b.medium([0.06, 0.09, 0.12], 0.18).unwrap();
            let weight = b.scalar(0.4).unwrap();
            let bottom = b.mix(substrate_a, substrate_b, weight).unwrap();
            b.layer(top, bottom, interface, medium).unwrap()
        }
    };
    b.finish(root, Default::default()).unwrap()
}

fn lower_nonlinear_rough_source(program: &OpticalProgram) -> String {
    compile_directional_optical_response_body(program, &|_, _| {
        DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.5; 3]).ok()
    })
    .expect("real static lowering")
}

#[test]
fn nonlinear_rough_static_fallback_report_budgets_effective_work_and_source() {
    let target = profile();
    let mut report_lines = String::new();
    for (label, topology) in [
        ("mix-two-rough-layers", NonlinearRoughTopology::MixedLayers),
        ("coverage-two-layer-stack", NonlinearRoughTopology::CoverageStack),
        ("rough-layer-over-mix", NonlinearRoughTopology::LayerOverMix),
    ] {
        let program = nonlinear_rough_program(topology, 0);
        assert!(
            linear_layer_stack(&program).is_none(),
            "{label}: must use the nonlinear static fallback"
        );
        let plan = DirectionalTransportPlan::compile(&program, MAX_RESPONSE_BODY_BYTES).unwrap();
        assert!(plan.nodes.len() <= MAX_STATIC_EXPANDED_NODES);
        assert!(plan.scopes.len() <= MAX_EXPANDED_SCOPES);
        let mut path_branches = vec![1u64; plan.scopes.len()];
        for (index, scope) in plan.scopes.iter().enumerate().skip(1) {
            path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
            assert!(path_branches[index] <= MAX_LEAF_BRANCHES);
        }
        assert!(path_branches.iter().any(|branches| *branches > 1));
        assert!(plan
            .interface_lobes
            .values()
            .all(|lobes| ROUGH_LOBE_COUNTS.contains(lobes)));
        assert!(plan.interface_lobes.values().any(|lobes| *lobes > 1));
        let terminal_evaluations = plan
            .nodes
            .iter()
            .filter(|node| matches!(node.op, TransportOp::Terminal))
            .count();

        let source = lower_nonlinear_rough_source(&program);
        assert_eq!(
            source,
            lower_nonlinear_rough_source(&program),
            "{label}: source lowering must be deterministic"
        );
        assert!(source.len() < MAX_RESPONSE_BODY_BYTES);
        let report = compile_report(CompileReportRequest::new(
            CompileReportInput::Optical {
                program: &program,
                source: Ok(Some(&source)),
            },
            &target,
        ));
        assert_eq!(
            report.decision,
            CompileDecision::Admitted,
            "{label}: {:?}",
            report.diagnostics
        );
        assert_eq!(
            report.costs[&CompileResource::DirectionalContexts],
            CompileObservation::Known(plan.scopes.len() as u64)
        );
        assert_eq!(
            report.costs[&CompileResource::DirectionalEvaluations],
            CompileObservation::Known(plan.nodes.len() as u64)
        );
        assert_eq!(
            report.costs[&CompileResource::DirectionalTerminalEvaluations],
            CompileObservation::Known(terminal_evaluations as u64)
        );
        assert_eq!(
            report.costs[&CompileResource::OpticalSourceBytes],
            CompileObservation::Known(source.len() as u64)
        );
        assert_eq!(
            report.costs[&CompileResource::ExpandedInstructions],
            CompileObservation::Unknown(CompileUnknown::NotDerivable)
        );
        assert_eq!(
            report.costs[&CompileResource::GpuTimeNanoseconds],
            CompileObservation::Unknown(CompileUnknown::NotMeasured)
        );

        // A renamed topology with identical structure keeps the same
        // structural directional costs.
        let renamed = nonlinear_rough_program(topology, 50);
        let renamed_source = lower_nonlinear_rough_source(&renamed);
        let renamed_report = compile_report(CompileReportRequest::new(
            CompileReportInput::Optical {
                program: &renamed,
                source: Ok(Some(&renamed_source)),
            },
            &target,
        ));
        assert_eq!(renamed_report.decision, CompileDecision::Admitted);
        for resource in [
            CompileResource::DirectionalContexts,
            CompileResource::DirectionalEvaluations,
            CompileResource::DirectionalTerminalEvaluations,
        ] {
            assert_eq!(
                report.costs[&resource], renamed_report.costs[&resource],
                "{label}: {resource:?} must be invariant to node identity"
            );
        }

        // Limits below the actual structural/source work reject explicitly.
        for (resource, limit) in [
            (CompileResource::DirectionalContexts, plan.scopes.len() as u64 - 1),
            (CompileResource::DirectionalEvaluations, plan.nodes.len() as u64 - 1),
            (CompileResource::DirectionalTerminalEvaluations, terminal_evaluations as u64 - 1),
            (CompileResource::OpticalSourceBytes, source.len() as u64 - 1),
        ] {
            let mut constrained = target.clone();
            constrained.limits.insert(resource, limit);
            let rejected = compile_report(CompileReportRequest::new(
                CompileReportInput::Optical {
                    program: &program,
                    source: Ok(Some(&source)),
                },
                &constrained,
            ));
            assert_eq!(
                rejected.decision,
                CompileDecision::Rejected,
                "{label}: {resource:?} limit {limit} must reject work {:?}",
                report.costs[&resource]
            );
            assert!(
                rejected
                    .diagnostics
                    .iter()
                    .any(|d| d.code == CompileReportDiagnosticCode::BudgetExceeded),
                "{label}: {resource:?} rejection must name BudgetExceeded"
            );
        }
        report_lines.push_str(&format!(
            "{label}: nodes={}/{} scopes={}/{} terminal_evals={} leaf_branches={} source={}B\n",
            plan.nodes.len(),
            MAX_STATIC_EXPANDED_NODES,
            plan.scopes.len(),
            MAX_EXPANDED_SCOPES,
            terminal_evaluations,
            path_branches.iter().copied().max().unwrap(),
            source.len(),
        ));
    }
    eprintln!("[authoring-rough-dag] {report_lines}");
}
