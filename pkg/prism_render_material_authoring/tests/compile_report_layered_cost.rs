//! Layered transport structure cost in author-side reports, budgets and views.
//!
//! The `Layered*` resources are charged from the compiled layered response
//! (`CompiledLayeredResponse::transport_cost`), so these tests recompute the
//! same numbers from an independent `DirectionalTransportPlan::compile` and
//! check that budgets, previews and workbench views agree with the report.

#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_architecture::abi::GenerationalHandle;
use prism_render_material::directional_codegen::DirectionalOpticalTerminal;
use prism_render_material::directional_transport::{DirectionalTransportPlan, TransportOp};
use prism_render_material::{
    compile_optical_response_body, ClosureSchemaId, GpuSurfaceParameters, OpticalBudget,
    OpticalGraph, OpticalNode, OpticalNodeId, OpticalOp, OpticalProgram, OpticalTerminalPayload,
};
use prism_render_material_authoring::compile_report::{
    compile_report, CompileBudgetDecision, CompileBudgetStatus, CompileCapability, CompileDecision,
    CompileObservation, CompilePath, CompileReport, CompileReportDiagnostic,
    CompileReportDiagnosticCode, CompileReportInput, CompileReportProfile, CompileReportRequest,
    CompileResource, CompileUnknown, COMPILE_REPORT_VERSION,
};
use prism_render_material_authoring::{
    export_materialx, parse_materialx, Document, LayerParameter, LayerParameterValue, LayerSpec,
    LayerStack, LayerStackStrategy, LayerStackWorkbench, MaterialArtifact, MaterialArtifactRequest,
    SurfaceIdentity, LAYER_STACK_WORKBENCH_VIEW_VERSION,
};
use prism_render_shading::layered::{CompiledLayeredResponse, LayeredTransportCost};

/// The resources added by this change, in report declaration order.
const LAYERED_RESOURCES: [CompileResource; 5] = [
    CompileResource::LayeredTransportOperations,
    CompileResource::LayeredTransportNodes,
    CompileResource::LayeredTransportScopes,
    CompileResource::LayeredTerminalEvaluations,
    CompileResource::LayeredLeafBranches,
];

fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
}

fn layer(
    id: &str,
    schema: u64,
    hash: u64,
    eta_a: f32,
    eta_b: f32,
    absorption: [f32; 3],
    thickness: f32,
) -> LayerSpec {
    LayerSpec::new(
        id,
        surface(schema, hash),
        eta_a,
        eta_b,
        absorption,
        thickness,
    )
    .expect("valid layer spec")
}

/// One smooth interface over the substrate: the smallest layered program.
fn smooth_single_layer_stack() -> LayerStack {
    let mut stack =
        LayerStack::new("stack", "material", surface(4, 10)).expect("valid empty stack");
    stack
        .add_bottom_layer(layer("base", 4, 12, 1.5, 1.0, [0.0; 3], 0.0))
        .expect("add base");
    stack
}

/// Two interfaces with a nonzero authored roughness, so transport branches.
fn rough_two_layer_stack() -> LayerStack {
    let mut stack = smooth_single_layer_stack();
    stack
        .add_top_layer(layer("coat", 4, 11, 1.0, 1.5, [0.1, 0.2, 0.3], 0.25))
        .expect("add coat");
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.4),
        )
        .expect("set roughness");
    stack
}

fn profile(
    capabilities: &[CompileCapability],
    schemas: &[u64],
    optical_budget: OpticalBudget,
) -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("target/test", optical_budget);
    profile.capabilities = capabilities.iter().copied().collect();
    profile.schemas = schemas
        .iter()
        .map(|schema| ClosureSchemaId::new(*schema))
        .collect();
    profile
}

fn capable_profile(schemas: &[u64]) -> CompileReportProfile {
    profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ],
        schemas,
        OpticalBudget::default(),
    )
}

fn known(report: &CompileReport, resource: CompileResource) -> u64 {
    match report.costs.get(&resource) {
        Some(CompileObservation::Known(value)) => *value,
        other => panic!("{resource:?} is {other:?}, expected a known value"),
    }
}

fn observation(report: &CompileReport, resource: CompileResource) -> CompileObservation<u64> {
    report
        .costs
        .get(&resource)
        .cloned()
        .unwrap_or_else(|| panic!("{resource:?} is absent from the report"))
}

fn budget<'report>(
    report: &'report CompileReport,
    resource: CompileResource,
) -> &'report CompileBudgetDecision {
    report
        .budgets
        .iter()
        .find(|decision| decision.resource == resource)
        .unwrap_or_else(|| panic!("no budget decision for {resource:?}"))
}

fn diagnostic<'report>(
    report: &'report CompileReport,
    code: CompileReportDiagnosticCode,
) -> &'report CompileReportDiagnostic {
    report
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == code)
        .unwrap_or_else(|| panic!("no {code:?} diagnostic"))
}

/// Independent recomputation of the plan-derived layered counts.
///
/// Mirrors the accounting in `LayeredTransportCost` from the public transport
/// plan alone, so a drift between the report and the plan is visible here.
fn plan_counts(program: &OpticalProgram) -> (u64, u64, u64, u64) {
    let plan = DirectionalTransportPlan::compile(program, 64 * 1024).expect("transport plan");
    let terminals = plan
        .nodes
        .iter()
        .filter(|node| matches!(node.op, TransportOp::Terminal))
        .count() as u64;
    let mut branches = Vec::with_capacity(plan.scopes.len());
    for (index, scope) in plan.scopes.iter().enumerate() {
        branches.push(if index == 0 {
            1
        } else {
            branches[scope.parent] * scope.branch_count as u64
        });
    }
    (
        plan.nodes.len() as u64,
        plan.scopes.len() as u64,
        terminals,
        branches.iter().copied().max().unwrap_or(1),
    )
}

fn layered_known(report: &CompileReport) -> [u64; 5] {
    LAYERED_RESOURCES.map(|resource| known(report, resource))
}

fn compiled_cost(program: &OpticalProgram) -> LayeredTransportCost {
    CompiledLayeredResponse::compile(program.clone())
        .expect("layered program compiles")
        .transport_cost()
}

fn terminal_resolver(
    schema: u64,
    hashes: &[u64],
) -> impl Fn(ClosureSchemaId, u64) -> Option<DirectionalOpticalTerminal> + '_ {
    move |candidate: ClosureSchemaId, hash: u64| {
        (candidate == ClosureSchemaId::new(schema) && hashes.contains(&hash))
            .then(|| {
                DirectionalOpticalTerminal::new(
                    GpuSurfaceParameters {
                        specular_roughness: 0.35,
                        ..Default::default()
                    },
                    [0.7; 3],
                )
                .ok()
            })
            .flatten()
    }
}

fn surface_document() -> Document {
    parse_materialx(
        r#"<materialx><nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph></materialx>"#,
    )
    .expect("valid surface document")
}

fn document_with_stack(stack: &LayerStack) -> Document {
    let mut document = surface_document();
    stack
        .apply_to_document(&mut document)
        .expect("stack attaches to the document");
    parse_materialx(&export_materialx(&document)).expect("round-tripped document parses")
}

/// A legacy single-terminal program: no `Mix`, `Layer` or `Coverage` root.
fn terminal_program() -> OpticalProgram {
    let root = OpticalNodeId::new(1);
    OpticalGraph::new(
        vec![OpticalNode::new(
            root,
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(4),
                content_hash: 100,
            },
        )],
        root,
    )
    .expect("single closure is a valid graph")
    .admit(OpticalBudget::default())
    .expect("admitted terminal program")
}

#[test]
fn preview_charges_layered_cost_that_recomputes_from_the_transport_plan() {
    for (name, stack) in [
        ("smooth single layer", smooth_single_layer_stack()),
        ("rough two layer", rough_two_layer_stack()),
    ] {
        let target = capable_profile(&[4]);
        let preview = stack.preview(&target);
        assert!(
            preview.target_admitted(),
            "{name} is admitted: {:?}",
            preview.blocking_diagnostics()
        );
        let program = preview.program.as_ref().expect("lowered program");
        let expected = compiled_cost(program);
        assert_eq!(preview.transport_cost, Some(expected), "{name}");

        let (nodes, scopes, terminals, leaf_branches) = plan_counts(program);
        assert_eq!(
            layered_known(&preview.report),
            [
                expected.operations as u64,
                nodes,
                scopes,
                terminals,
                leaf_branches,
            ],
            "{name} report agrees with the independent transport plan"
        );
        assert_eq!(nodes, expected.transport_nodes as u64, "{name}");
        assert_eq!(scopes, expected.transport_scopes as u64, "{name}");
        assert_eq!(terminals, expected.terminal_evaluations as u64, "{name}");
        // The values are a real structural count, never a placeholder zero.
        assert!(expected.operations > 0, "{name}");
        assert!(
            expected.transport_nodes >= expected.terminal_evaluations,
            "{name}"
        );
    }
}

#[test]
fn layered_budget_admits_the_exact_limit_and_rejects_one_over() {
    let stack = rough_two_layer_stack();
    let target = capable_profile(&[4]);
    let admitted = stack.preview(&target);
    assert!(admitted.target_admitted());
    let operations = known(
        &admitted.report,
        CompileResource::LayeredTransportOperations,
    );
    let branches = known(&admitted.report, CompileResource::LayeredLeafBranches);

    for (resource, value) in [
        (CompileResource::LayeredTransportOperations, operations),
        (CompileResource::LayeredLeafBranches, branches),
    ] {
        let mut exact = capable_profile(&[4]);
        exact.limits.insert(resource, value);
        let preview = stack.preview(&exact);
        assert_eq!(
            preview.report.decision,
            CompileDecision::Admitted,
            "{resource:?} == {value} must not be reported as exceeded"
        );
        assert_eq!(preview.strategy, LayerStackStrategy::KeepAuthored);
        let decision = budget(&preview.report, resource);
        assert_eq!(decision.limit, value);
        assert_eq!(decision.status, CompileBudgetStatus::WithinLimit);
        assert!(
            !preview.report.diagnostics.iter().any(|diagnostic| matches!(
                diagnostic.code,
                CompileReportDiagnosticCode::BudgetExceeded
                    | CompileReportDiagnosticCode::BudgetUnverified
            ))
        );

        assert!(value > 0, "{resource:?} must be a counted structure");
        let mut over = capable_profile(&[4]);
        over.limits.insert(resource, value - 1);
        let preview = stack.preview(&over);
        assert_eq!(preview.report.decision, CompileDecision::Rejected);
        assert!(matches!(
            preview.strategy,
            LayerStackStrategy::RetainAndReject { .. }
        ));
        let decision = budget(&preview.report, resource);
        assert_eq!(decision.limit, value - 1);
        assert_eq!(decision.status, CompileBudgetStatus::Exceeded);
        let exceeded = diagnostic(&preview.report, CompileReportDiagnosticCode::BudgetExceeded);
        assert!(
            exceeded.reason.starts_with(&format!("{resource:?}")),
            "{}",
            exceeded.reason
        );
    }
}

#[test]
fn gpu_time_stays_unmeasured_and_unverified_budgets_never_become_measurements() {
    let stack = rough_two_layer_stack();
    let preview = stack.preview(&capable_profile(&[4]));
    for resource in [
        CompileResource::GpuTimeNanoseconds,
        CompileResource::PersistentGpuBytes,
        CompileResource::TransientGpuBytes,
        CompileResource::Registers,
        CompileResource::SpillBytes,
    ] {
        assert_eq!(
            observation(&preview.report, resource),
            CompileObservation::Unknown(CompileUnknown::NotMeasured),
            "{resource:?}"
        );
    }

    let mut target = capable_profile(&[4]);
    target
        .limits
        .insert(CompileResource::GpuTimeNanoseconds, 1_000_000);
    let preview = stack.preview(&target);
    assert_eq!(preview.report.decision, CompileDecision::Incomplete);
    let decision = budget(&preview.report, CompileResource::GpuTimeNanoseconds);
    assert_eq!(decision.status, CompileBudgetStatus::Unverified);
    let unverified = diagnostic(
        &preview.report,
        CompileReportDiagnosticCode::BudgetUnverified,
    );
    assert!(unverified.reason.contains("GpuTimeNanoseconds"));
}

#[test]
fn non_layered_optical_inputs_charge_no_layered_structures() {
    let program = terminal_program();
    let source = compile_optical_response_body(&program, &|_, _| {
        OpticalTerminalPayload::new([0.1; 3], [0.5; 3]).ok()
    })
    .expect("static response source");
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Ok(Some(&source)),
        },
        &capable_profile(&[4]),
    ));

    assert_eq!(report.version, COMPILE_REPORT_VERSION);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(report.decision, CompileDecision::Admitted);

    // A program that never composes a layered response performs no layered
    // transport, so the five new resources are exactly zero.
    for resource in LAYERED_RESOURCES {
        assert_eq!(
            observation(&report, resource),
            CompileObservation::Known(0),
            "{resource:?}"
        );
    }
    // The resource set is exactly the previous set plus the five new entries.
    assert_eq!(report.costs.len(), 37);

    // Existing observations keep their evidence class and value.
    assert_eq!(known(&report, CompileResource::OpticalNodes), 1);
    assert_eq!(known(&report, CompileResource::TerminalNodes), 1);
    assert_eq!(known(&report, CompileResource::LayerNodes), 0);
    assert_eq!(known(&report, CompileResource::DirectionalContexts), 1);
    assert_eq!(known(&report, CompileResource::DirectionalEvaluations), 1);
    assert_eq!(
        known(&report, CompileResource::DirectionalTerminalEvaluations),
        1
    );
    assert_eq!(
        known(&report, CompileResource::OpticalSourceBytes),
        source.len() as u64
    );
    assert!(matches!(
        observation(&report, CompileResource::OpticalParameterWords),
        CompileObservation::Estimated(_)
    ));
    assert!(matches!(
        observation(&report, CompileResource::OpticalInstructionCost),
        CompileObservation::Estimated(_)
    ));
    assert_eq!(
        observation(&report, CompileResource::MaximumActiveClosures),
        CompileObservation::Unknown(CompileUnknown::NotDerivable)
    );
    assert_eq!(
        observation(&report, CompileResource::GpuTimeNanoseconds),
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );

    // A layered limit therefore admits a non-layered asset instead of
    // reporting it as unverified work.
    let mut constrained = capable_profile(&[4]);
    constrained
        .limits
        .insert(CompileResource::LayeredTransportOperations, 0);
    constrained
        .limits
        .insert(CompileResource::LayeredLeafBranches, 0);
    let constrained = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Ok(Some(&source)),
        },
        &constrained,
    ));
    assert_eq!(constrained.decision, CompileDecision::Admitted);
    for resource in [
        CompileResource::LayeredTransportOperations,
        CompileResource::LayeredLeafBranches,
    ] {
        let decision = budget(&constrained, resource);
        assert_eq!(decision.limit, 0, "{resource:?}");
        assert_eq!(decision.status, CompileBudgetStatus::WithinLimit);
    }
}

#[test]
fn legacy_artifact_reports_charge_no_layered_structures() {
    let document = surface_document();
    let artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        [],
    )
    .expect("surface artifact builds");
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(3, 1), 1)
        .expect("surface runtime response compiles");
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &capable_profile(&[4]),
    ));

    // A plain OpenPBR surface never publishes an optical program, so the
    // report keeps its legacy fast path and its legacy per-field costs.
    assert_eq!(report.path, CompilePath::SurfaceFastPath);
    assert!(response.optical_program.is_none());
    for resource in LAYERED_RESOURCES {
        assert_eq!(
            observation(&report, resource),
            CompileObservation::Known(0),
            "{resource:?}"
        );
    }
    for resource in [
        CompileResource::OpticalNodes,
        CompileResource::TerminalNodes,
        CompileResource::LayerNodes,
        CompileResource::DirectionalContexts,
        CompileResource::DirectionalEvaluations,
        CompileResource::DirectionalTerminalEvaluations,
    ] {
        assert_eq!(known(&report, resource), 0, "{resource:?}");
    }
    assert_eq!(report.costs.len(), 37);

    // The legacy fast path also satisfies a zero layered budget.
    let mut constrained = capable_profile(&[4]);
    constrained
        .limits
        .insert(CompileResource::LayeredTransportOperations, 0);
    let constrained = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &constrained,
    ));
    let decision = budget(&constrained, CompileResource::LayeredTransportOperations);
    assert_eq!(decision.status, CompileBudgetStatus::WithinLimit);
    assert!(constrained.diagnostics.iter().all(|diagnostic| !matches!(
        diagnostic.code,
        CompileReportDiagnosticCode::BudgetExceeded | CompileReportDiagnosticCode::BudgetUnverified
    )));
}

#[test]
fn layer_stack_artifact_report_charges_the_stored_preview_cost() {
    let stack = rough_two_layer_stack();
    let target = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let request = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack_from_document(&document, target.clone())
        .expect("document provides one valid layer stack");
    let artifact =
        MaterialArtifact::build(&document, request, []).expect("layer stack artifact builds");
    let stored = artifact
        .layer_stack
        .as_ref()
        .expect("artifact retains the admitted layer stack preview");
    let expected = stored.transport_cost.expect("stored preview cost");

    let resolver = terminal_resolver(4, &[10, 11, 12]);
    let (response, report) = artifact.compile_runtime_response_with_bound_directional_report(
        GenerationalHandle::new(1, 1),
        1,
        &resolver,
        &target,
    );
    response.expect("bound response compiles");

    assert_eq!(report.version, COMPILE_REPORT_VERSION);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(known(&report, CompileResource::LayerNodes), 2);
    assert_eq!(report.decision, CompileDecision::Admitted);
    assert_eq!(
        layered_known(&report),
        [
            expected.operations as u64,
            expected.transport_nodes as u64,
            expected.transport_scopes as u64,
            expected.terminal_evaluations as u64,
            expected.leaf_branches,
        ]
    );
    // Pre-existing artifact costs are still charged on the same path.
    assert!(known(&report, CompileResource::OpticalSourceBytes) > 0);
    assert!(known(&report, CompileResource::RuntimeOpticalParameterWords) > 0);
    assert!(known(&report, CompileResource::DirectionalEvaluations) > 0);
    assert_eq!(
        observation(&report, CompileResource::GpuTimeNanoseconds),
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
}

#[test]
fn workbench_view_exposes_layered_costs_and_their_budget_decisions() {
    let stack = rough_two_layer_stack();
    let workbench = LayerStackWorkbench::from_layer_stack(stack).expect("valid workbench");
    let target = capable_profile(&[4]);
    let admitted = workbench.view(&target).expect("workbench view");
    assert_eq!(admitted.preview.version, LAYER_STACK_WORKBENCH_VIEW_VERSION);
    let preview = workbench.preview(&target).expect("workbench preview");
    let expected = preview.transport_cost.expect("preview transport cost");
    assert_eq!(
        LAYERED_RESOURCES.map(|resource| known_cost(&admitted.preview.costs, resource)),
        [
            expected.operations as u64,
            expected.transport_nodes as u64,
            expected.transport_scopes as u64,
            expected.terminal_evaluations as u64,
            expected.leaf_branches,
        ]
    );
    assert!(admitted.preview.admitted);

    let operations = expected.operations as u64;
    let mut exact = capable_profile(&[4]);
    exact
        .limits
        .insert(CompileResource::LayeredTransportOperations, operations);
    let view = workbench.view(&exact).expect("workbench view with limit");
    let decision = find_budget(
        &view.preview.budgets,
        CompileResource::LayeredTransportOperations,
    );
    assert_eq!(decision.limit, operations);
    assert_eq!(decision.status, CompileBudgetStatus::WithinLimit);
    assert!(view.preview.admitted);

    let mut over = capable_profile(&[4]);
    over.limits
        .insert(CompileResource::LayeredTransportOperations, operations - 1);
    let view = workbench.view(&over).expect("workbench view over limit");
    assert!(!view.preview.admitted);
    assert_eq!(view.preview.decision, CompileDecision::Rejected);
    let decision = find_budget(
        &view.preview.budgets,
        CompileResource::LayeredTransportOperations,
    );
    assert_eq!(decision.status, CompileBudgetStatus::Exceeded);
    assert!(view
        .preview
        .blocking
        .iter()
        .any(|diagnostic| diagnostic.code == CompileReportDiagnosticCode::BudgetExceeded));
}

fn known_cost(
    costs: &std::collections::BTreeMap<CompileResource, CompileObservation<u64>>,
    resource: CompileResource,
) -> u64 {
    match costs.get(&resource) {
        Some(CompileObservation::Known(value)) => *value,
        other => panic!("{resource:?} is {other:?}, expected a known value"),
    }
}

fn find_budget(
    budgets: &[CompileBudgetDecision],
    resource: CompileResource,
) -> &CompileBudgetDecision {
    budgets
        .iter()
        .find(|decision| decision.resource == resource)
        .unwrap_or_else(|| panic!("no budget decision for {resource:?}"))
}
