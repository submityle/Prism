//! CPU-only contract tests. Kept under compile_report to respect task scope.

use super::*;

#[path = "../../text/unit/runtime_budget.rs"]
mod runtime_budget;
#[path = "../../text/unit/directional_transport_report.rs"]
mod directional_transport_report;
use core::mem::size_of;
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_material::{
    compile_optical_response_body, GpuMaterialTexture, MaterialGraph, MaterialNode, MaterialNodeId,
    MaterialValue, MaterialVtFormat, MaterialVtSourceDescriptor, MaterialVtSourceSnapshot,
    OpticalGraph, OpticalNode, OpticalTerminalPayload,
};

fn profile() -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("test-target/native/v1", OpticalBudget::default());
    profile.capabilities.extend([
        CompileCapability::SurfaceFastPath,
        CompileCapability::ExistingResponsePlan,
        CompileCapability::StaticOpticalProgram,
        CompileCapability::ParameterBlend,
        CompileCapability::Mix,
        CompileCapability::OrderedLayer,
        CompileCapability::Coverage,
        CompileCapability::MaterialVt,
    ]);
    profile.schemas.insert(ClosureSchemaId::new(7));
    profile
}

fn layered(swapped: bool, offset: u32, reverse_storage: bool) -> OpticalProgram {
    let id = |value| OpticalNodeId::new(value + offset);
    let (top, bottom) = if swapped {
        (id(1), id(0))
    } else {
        (id(0), id(1))
    };
    let mut nodes = vec![
        OpticalNode::new(
            id(0),
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(7),
                content_hash: 100,
            },
        ),
        OpticalNode::new(
            id(1),
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(7),
                content_hash: 200,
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
                thickness: 0.25,
            },
        ),
        OpticalNode::new(
            id(4),
            OpticalOp::Layer {
                top,
                bottom,
                interface: id(2),
                medium: id(3),
            },
        ),
        // An unreachable terminal must not leak into topology, schemas or cost.
        OpticalNode::new(
            id(5),
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(999),
                content_hash: 300,
            },
        ),
    ];
    if reverse_storage {
        nodes.reverse();
    }
    OpticalGraph::new(nodes, id(4))
        .expect("valid graph")
        .admit(OpticalBudget::default())
        .expect("admitted layers")
}

fn source(program: &OpticalProgram) -> String {
    compile_optical_response_body(program, &|_, content| {
        OpticalTerminalPayload::new([if content == 100 { 0.1 } else { 0.3 }; 3], [0.5; 3]).ok()
    })
    .expect("real static lowering")
}

fn report(program: &OpticalProgram, profile: &CompileReportProfile) -> CompileReport {
    let source = source(program);
    compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program,
            source: Ok(Some(&source)),
        },
        profile,
    ))
}

#[test]
fn preserves_canonical_topology_schema_layer_slots_and_ir_costs() {
    let program = layered(false, 0, false);
    let result = report(&program, &profile());
    assert_eq!(result.decision, CompileDecision::Admitted);
    assert_eq!(result.path, CompilePath::StaticOpticalProgram);
    assert_eq!(result.optical_cost, Some(program.cost()));
    assert_eq!(result.nodes.len(), 5);
    assert_eq!(result.schemas, BTreeSet::from([ClosureSchemaId::new(7)]));
    let root = &result.nodes[result.root.expect("canonical root")];
    assert_eq!(
        root.inputs
            .iter()
            .map(|edge| edge.input)
            .collect::<Vec<_>>(),
        vec!["top", "bottom", "interface", "medium"]
    );
    assert_eq!(
        root.inputs.iter().map(|edge| edge.node).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        result.costs[&CompileResource::TerminalNodes],
        CompileObservation::Known(2)
    );
    assert_eq!(
        result.costs[&CompileResource::LayerNodes],
        CompileObservation::Known(1)
    );
    assert_eq!(
        result.costs[&CompileResource::OpticalParameterBytesEstimate],
        CompileObservation::Estimated(program.cost().parameter_words * 4)
    );
    assert_eq!(
        result.costs[&CompileResource::OpticalInstructionCost],
        CompileObservation::Estimated(program.cost().instruction_cost)
    );
}

#[test]
fn reordering_storage_is_identical_and_source_ids_do_not_change_semantic_identity() {
    let original = layered(false, 0, false);
    let reordered = layered(false, 0, true);
    let renumbered = layered(false, 100, true);
    let swapped = layered(true, 0, false);
    let target = profile();
    let baseline = report(&original, &target);
    assert_eq!(baseline, report(&reordered, &target));
    let renamed = report(&renumbered, &target);
    assert_eq!(baseline.topology_hash, renamed.topology_hash);
    assert_eq!(baseline.costs, renamed.costs);
    assert_eq!(
        baseline
            .nodes
            .iter()
            .map(|node| &node.inputs)
            .collect::<Vec<_>>(),
        renamed
            .nodes
            .iter()
            .map(|node| &node.inputs)
            .collect::<Vec<_>>()
    );
    assert_ne!(baseline.nodes[0].source.node, renamed.nodes[0].source.node);
    assert_ne!(
        baseline.topology_hash,
        report(&swapped, &target).topology_hash
    );
}

#[test]
fn target_rechecks_all_ir_limits_and_never_relaxes_with_extra_limits() {
    let program = layered(false, 0, false);
    let mut target = profile();
    target.optical_budget = OpticalBudget::new(0, 0, 0, 0, 0, 0);
    target
        .limits
        .insert(CompileResource::OpticalNodes, u64::MAX);
    let result = report(&program, &target);
    assert_eq!(result.decision, CompileDecision::Rejected);
    assert_eq!(result.budgets.len(), 6);
    assert_eq!(
        result
            .budgets
            .iter()
            .find(|check| check.resource == CompileResource::OpticalNodes)
            .expect("node check")
            .limit,
        0
    );
    assert_eq!(
        result
            .budgets
            .iter()
            .filter(|check| check.status == CompileBudgetStatus::Exceeded)
            .count(),
        5
    );
    assert_eq!(result.topology_hash, Some(program.hash()));
}

#[test]
fn unsupported_capability_and_schema_resolve_exact_frontend_source() {
    let program = layered(false, 0, false);
    let source = source(&program);
    let mut target = profile();
    target.capabilities.remove(&CompileCapability::OrderedLayer);
    target.schemas.clear();
    let location = CompileReportSource {
        document: "asset://paint/v3".into(),
        graph: "paint".into(),
        node: "outer_coat".into(),
        location: Some(SourceLocation {
            line: 12,
            column: 3,
        }),
    };
    let mut request = CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Ok(Some(&source)),
        },
        &target,
    );
    request
        .sources
        .insert(OpticalNodeId::new(4), location.clone());
    let result = compile_report(request);
    assert_eq!(result.decision, CompileDecision::Rejected);
    let missing = result
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::MissingCapability)
        .expect("missing layer capability");
    assert_eq!(missing.nodes.len(), 1);
    assert_eq!(missing.nodes[0].canonical_index, result.root);
    assert_eq!(missing.nodes[0].source, Some(location));
    assert!(result
        .diagnostics
        .iter()
        .any(|item| item.code == CompileReportDiagnosticCode::UnsupportedSchema));
}

#[test]
fn unknown_gpu_costs_never_turn_into_zero_or_an_admission_pass() {
    let program = layered(false, 0, false);
    let mut target = profile();
    target
        .limits
        .insert(CompileResource::GpuTimeNanoseconds, 1_000_000);
    target.limits.insert(CompileResource::TextureQueries, 32);
    let result = report(&program, &target);
    assert_eq!(
        result.costs[&CompileResource::GpuTimeNanoseconds],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    assert_eq!(
        result.costs[&CompileResource::Registers],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    assert_eq!(
        result.costs[&CompileResource::TextureQueries],
        CompileObservation::Unknown(CompileUnknown::NotDerivable)
    );
    assert_eq!(
        result.costs[&CompileResource::OpticalReservedTextureBindings],
        CompileObservation::Known(0)
    );
    assert_eq!(result.decision, CompileDecision::Incomplete);
    assert_eq!(
        result
            .budgets
            .iter()
            .filter(|check| check.status == CompileBudgetStatus::Unverified)
            .count(),
        2
    );
}

#[test]
fn missing_source_and_codegen_failure_keep_the_program_and_failed_node() {
    let program = layered(false, 0, false);
    let target = profile();
    for source in [None, Some(" \n ")] {
        let result = compile_report(CompileReportRequest::new(
            CompileReportInput::Optical {
                program: &program,
                source: Ok(source),
            },
            &target,
        ));
        assert_eq!(result.decision, CompileDecision::Incomplete);
        assert_eq!(result.topology_hash, Some(program.hash()));
    }
    let error = OpticalCodegenError::MissingTerminal {
        node: OpticalNodeId::new(1),
        schema: ClosureSchemaId::new(7),
        content_hash: 200,
    };
    let result = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Err(&error),
        },
        &target,
    ));
    assert_eq!(result.decision, CompileDecision::Rejected);
    assert_eq!(
        result.diagnostics[0].code,
        CompileReportDiagnosticCode::CodegenRejected
    );
    assert_eq!(result.diagnostics[0].nodes[0].node, OpticalNodeId::new(1));
    assert_eq!(
        result.costs[&CompileResource::OpticalSourceBytes],
        CompileObservation::Unknown(CompileUnknown::CompilationFailed)
    );
}

#[test]
fn preadmission_error_has_source_location_but_no_invented_topology() {
    let error = OpticalError::InvalidValue {
        node: OpticalNodeId::new(42),
        field: "thickness",
        reason: prism_render_material::InvalidValueReason::Negative,
    };
    let target = profile();
    let mut request = CompileReportRequest::new(CompileReportInput::Rejected(&error), &target);
    request.sources.insert(
        OpticalNodeId::new(42),
        CompileReportSource {
            document: "paint.mtlx".into(),
            graph: "g".into(),
            node: "medium".into(),
            location: Some(SourceLocation { line: 9, column: 2 }),
        },
    );
    let result = compile_report(request);
    assert_eq!(result.decision, CompileDecision::Rejected);
    assert!(result.nodes.is_empty());
    assert_eq!(result.topology_hash, None);
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpticalRejected)
        .expect("original admission error");
    assert_eq!(diagnostic.nodes[0].canonical_index, None);
    assert_eq!(
        diagnostic.nodes[0]
            .source
            .as_ref()
            .expect("mapped source")
            .node,
        "medium"
    );
}

#[test]
fn approximation_order_is_stable_requires_approval_and_keeps_error_unmeasured() {
    let program = layered(false, 0, false);
    let source = source(&program);
    let mut target = profile();
    let rule = CompileApproximation {
        rule: "test-layer-approx/v1".into(),
        reason: "caller selected bounded layer approximation".into(),
        nodes: vec![
            OpticalNodeId::new(4),
            OpticalNodeId::new(1),
            OpticalNodeId::new(4),
        ],
        error_evidence: None,
    };
    let input = CompileReportInput::Optical {
        program: &program,
        source: Ok(Some(&source)),
    };
    let mut request = CompileReportRequest::new(input, &target);
    request.approximations.push(rule.clone());
    request.fallback = Some(CompileFallback {
        asset: "asset://paint/portable/v2".into(),
        reason: "approved replacement".into(),
    });
    let rejected = compile_report(request);
    assert_eq!(rejected.decision, CompileDecision::Rejected);
    assert!(rejected.fallback.is_some());
    target.approved_approximations.insert(rule.rule.clone());
    let mut request = CompileReportRequest::new(input, &target);
    request.approximations.push(rule);
    let first = compile_report(request.clone());
    request.approximations[0].nodes.reverse();
    assert_eq!(first, compile_report(request));
    assert_eq!(first.decision, CompileDecision::Admitted);
    assert!(first
        .diagnostics
        .iter()
        .any(|item| item.reason.contains("not measured")));
    assert_eq!(
        first.approximations[0].nodes,
        vec![OpticalNodeId::new(1), OpticalNodeId::new(4)]
    );
}

fn artifact() -> MaterialArtifact {
    let document = crate::parse_materialx(r#"<materialx><nodegraph name="g">
        <image name="albedo" type="color3" file="albedo.exr"/>
        <open_pbr_surface name="surface"><input name="base_color" type="color3" nodename="albedo"/></open_pbr_surface>
        </nodegraph></materialx>"#).expect("valid surface");
    let descriptor =
        MaterialVtSourceDescriptor::new(31, 2, 2, 1, 2, 2, MaterialVtFormat::Rgba8Unorm)
            .expect("valid source descriptor");
    MaterialArtifact::build(
        &document,
        crate::MaterialArtifactRequest::surface("g", "surface"),
        [crate::MaterialVtAuthoringBinding {
            graph: "g".into(),
            node: "albedo".into(),
            semantic: 0,
            bindless_index: 17,
            generation: 4,
            sampler_index: 9,
            source: MaterialVtSourceSnapshot::new(descriptor, vec![128; 20]).expect("source bytes"),
        }],
    )
    .expect("publishable artifact")
}

#[test]
fn artifact_reports_real_source_bytes_and_abi_rows_without_claiming_residency() {
    let artifact = artifact();
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(11, 1), 1)
        .expect("compiled surface");
    let target = profile();
    let result = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &target,
    ));
    assert_eq!(result.path, CompilePath::SurfaceFastPath);
    assert_eq!(result.decision, CompileDecision::Admitted);
    assert_eq!(
        result.costs[&CompileResource::TextureRows],
        CompileObservation::Known(1)
    );
    assert_eq!(
        result.costs[&CompileResource::TextureRowBytes],
        CompileObservation::Known(size_of::<GpuMaterialTexture>() as u64)
    );
    assert_eq!(
        result.costs[&CompileResource::SourceTextureBytes],
        CompileObservation::Known(20)
    );
    assert_eq!(
        result.costs[&CompileResource::PersistentGpuBytes],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    assert_eq!(
        result.costs[&CompileResource::OpticalNodes],
        CompileObservation::Known(0)
    );
    assert!(result
        .required_capabilities
        .contains(&CompileCapability::MaterialVt));
    assert_eq!(result.optical_cost, None);
}

#[test]
fn artifact_keeps_optical_path_and_detects_missing_or_inconsistent_publication() {
    let mut artifact = artifact();
    let program = layered(false, 0, false);
    let mut graph = MaterialGraph::default();
    graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Constant(MaterialValue::Scalar(1.0)),
    );
    graph.output = Some(MaterialNodeId(0));
    graph.optical_graph =
        Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).expect("same graph"));
    artifact.procedural_graph = Some(graph);
    let mut response = artifact
        .compile_runtime_response(GenerationalHandle::new(11, 1), 1)
        .expect("compiled optical IR");
    let target = profile();
    let inspect = |response: &MaterialRuntimeResponse| {
        compile_report(CompileReportRequest::new(
            CompileReportInput::Artifact {
                artifact: &artifact,
                response: Ok(response),
            },
            &target,
        ))
    };
    assert_eq!(inspect(&response).decision, CompileDecision::Incomplete);
    response.optical_response_source = Some(source(&program));
    assert_eq!(inspect(&response).decision, CompileDecision::Admitted);
    response.optical_coverage_source = Some("return RegisteredOpticalCoverage();".into());
    assert_eq!(inspect(&response).costs[&CompileResource::OpticalCoverageSourceBytes],
        CompileObservation::Known(response.optical_coverage_source.as_ref().unwrap().len() as u64));
    let mut limited = profile();
    limited.limits.insert(CompileResource::OpticalCoverageSourceBytes, 0);
    let budget = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact { artifact: &artifact, response: Ok(&response) }, &limited,
    ));
    assert_eq!(budget.decision, CompileDecision::Rejected);
    response.record.optical_program = None;
    let result = inspect(&response);
    assert_eq!(result.path, CompilePath::StaticOpticalProgram);
    assert_eq!(result.decision, CompileDecision::Rejected);
    assert!(result
        .diagnostics
        .iter()
        .any(|item| item.code == CompileReportDiagnosticCode::InconsistentArtifact));
}

#[test]
fn single_terminal_stays_static_and_non_lit_surface_stays_existing_plan() {
    let node = OpticalNodeId::new(1);
    let program = OpticalGraph::new(
        vec![OpticalNode::new(
            node,
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(7),
                content_hash: 100,
            },
        )],
        node,
    )
    .expect("single terminal")
    .admit(OpticalBudget::default())
    .expect("admitted");
    assert_eq!(
        report(&program, &profile()).path,
        CompilePath::StaticOpticalProgram
    );
    let mut artifact = artifact();
    artifact.plan = prism_render_material::ShadingPlan::single_builtin(
        prism_render_material::BuiltinProgram::Unlit,
    );
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(11, 1), 1)
        .expect("compiled unlit");
    let target = profile();
    let result = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &target,
    ));
    assert_eq!(result.path, CompilePath::ExistingResponsePlan);
    assert_eq!(result.decision, CompileDecision::Admitted);
}

#[test]
fn wrapper_returns_compiler_result_and_keeps_gpu_budget_unverified() {
    let artifact = artifact();
    let handle = GenerationalHandle::new(11, 1);
    let resolver = |_: ClosureSchemaId, _: u64| None::<OpticalTerminalPayload>;
    let expected = artifact
        .compile_runtime_response_with_optical_resolver(handle, 3, &resolver)
        .expect("existing compiler entry");
    let mut target = profile();
    target
        .limits
        .insert(CompileResource::GpuTimeNanoseconds, 1_000_000);
    let (result, report) =
        artifact.compile_runtime_response_with_report(handle, 3, &resolver, &target);
    assert_eq!(result.expect("same successful compilation"), expected);
    assert_eq!(report.decision, CompileDecision::Incomplete);
    assert_eq!(
        report.costs[&CompileResource::GpuTimeNanoseconds],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    assert_eq!(
        report
            .budgets
            .iter()
            .find(|check| check.resource == CompileResource::GpuTimeNanoseconds)
            .expect("GPU budget check")
            .status,
        CompileBudgetStatus::Unverified
    );
    let (result, report) =
        artifact.compile_runtime_response_with_report(handle, u64::MAX, &resolver, &target);
    assert_eq!(
        result,
        Err(MaterialArtifactError::RevisionOverflow(u64::MAX))
    );
    assert_eq!(report.decision, CompileDecision::Rejected);
    assert!(report
        .diagnostics
        .iter()
        .any(|item| item.code == CompileReportDiagnosticCode::ArtifactRejected));
}

#[test]
fn wrapper_preserves_codegen_error_and_source_node_identity() {
    let mut artifact = artifact();
    let program = layered(false, 0, false);
    let mut graph = MaterialGraph::default();
    graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Constant(MaterialValue::Scalar(1.0)),
    );
    graph.output = Some(MaterialNodeId(0));
    graph.optical_graph =
        Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).expect("same graph"));
    artifact.procedural_graph = Some(graph);
    let calls = core::cell::Cell::new(0);
    let resolver = |_: ClosureSchemaId, _: u64| {
        calls.set(calls.get() + 1);
        None::<OpticalTerminalPayload>
    };
    let (result, report) = artifact.compile_runtime_response_with_report(
        GenerationalHandle::new(11, 1),
        1,
        &resolver,
        &profile(),
    );
    assert_eq!(calls.get(), 1, "report must not invoke the resolver again");
    let expected = OpticalCodegenError::MissingTerminal {
        node: OpticalNodeId::new(0),
        schema: ClosureSchemaId::new(7),
        content_hash: 100,
    };
    assert_eq!(result, Err(MaterialArtifactError::OpticalCodegen(expected)));
    assert_eq!(report.decision, CompileDecision::Rejected);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::CodegenRejected)
        .expect("preserved codegen error");
    assert_eq!(diagnostic.nodes[0].node, OpticalNodeId::new(0));
}

#[test]
fn parameter_blend_keeps_schema_and_does_not_claim_an_equivalent_fast_path() {
    let id = OpticalNodeId::new;
    let graph = OpticalGraph::new(
        vec![
            OpticalNode::new(
                id(0),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 100,
                },
            ),
            OpticalNode::new(
                id(1),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 200,
                },
            ),
            OpticalNode::new(id(2), OpticalOp::ScalarConstant { value: 0.5 }),
            OpticalNode::new(
                id(3),
                OpticalOp::ParameterBlend {
                    a: id(0),
                    b: id(1),
                    weight: id(2),
                },
            ),
        ],
        id(3),
    )
    .expect("same-schema blend");
    let program = graph
        .admit(OpticalBudget::default())
        .expect("admitted blend");
    let error = OpticalCodegenError::ParameterBlendUnavailable { node: id(3) };
    let result = compile_report(CompileReportRequest::new(
        CompileReportInput::Optical {
            program: &program,
            source: Err(&error),
        },
        &profile(),
    ));
    assert_eq!(result.path, CompilePath::StaticOpticalProgram);
    assert_eq!(
        result.nodes[result.root.expect("root")].schema,
        Some(ClosureSchemaId::new(7))
    );
    assert!(result
        .required_capabilities
        .contains(&CompileCapability::ParameterBlend));
    assert_eq!(result.decision, CompileDecision::Rejected);
}
