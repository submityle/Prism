//! Integration coverage for publishing an authored layer stack through
//! `MaterialArtifact` and its runtime optical execution-table path.

use std::collections::BTreeMap;

use prism_render_architecture::abi::GenerationalHandle;
use prism_render_material::directional_codegen::DirectionalOpticalTerminal;
use prism_render_material::execution::MaterialExecutionError;
use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{
    ClosureKind, ClosureSchemaId, GpuSurfaceParameters, MaterialExecutionTables, MaterialGraph,
    MaterialNode, MaterialNodeId, MaterialValue, OpticalBudget, OpticalGraph, OpticalNode,
    OpticalNodeId, OpticalOp,
};
use prism_render_material_authoring::compile_report::{
    CompileBudgetStatus, CompileCapability, CompileDecision, CompileObservation, CompilePath,
    CompileReportDiagnosticCode, CompileReportInput, CompileReportProfile, CompileReportRequest,
    CompileResource,
};
use prism_render_material_authoring::{
    compile_report, export_materialx, parse_materialx, Document, LayerParameter,
    LayerParameterValue, LayerSpec, LayerStack, LayerStackError, LayerStackStrategy,
    MaterialArtifact, MaterialArtifactError, MaterialArtifactRequest, MaterialOpenPbrReduction,
    MaterialOpticalSourceStatus, SurfaceIdentity,
};

fn surface_identity(schema: u64, hash: u64) -> SurfaceIdentity {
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
        surface_identity(schema, hash),
        eta_a,
        eta_b,
        absorption,
        thickness,
    )
    .expect("valid layer spec")
}

/// `coat` (rough interface) sits over `base`, which sits on the substrate.
fn two_layer_stack(roughness: f32) -> LayerStack {
    let mut stack =
        LayerStack::new("stack", "surface", surface_identity(4, 10)).expect("valid empty stack");
    stack
        .add_bottom_layer(layer("base", 4, 12, 1.5, 1.0, [0.0; 3], 0.0))
        .expect("add base");
    stack
        .add_top_layer(layer("coat", 4, 11, 1.0, 1.5, [0.1, 0.2, 0.3], 0.25))
        .expect("add coat");
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(roughness),
        )
        .expect("set roughness");
    stack
}

fn capable_profile(schemas: &[u64]) -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("target/test", OpticalBudget::default());
    profile.capabilities = [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ]
    .into_iter()
    .collect();
    profile.schemas = schemas
        .iter()
        .map(|schema| ClosureSchemaId::new(*schema))
        .collect();
    profile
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
        .expect("stack attaches to document");
    let xml = export_materialx(&document);
    parse_materialx(&xml).expect("round-tripped document parses")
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

#[test]
fn layer_stack_artifact_publishes_program_and_bound_directional_source() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let expected = stack
        .preview(&profile)
        .program
        .expect("admitted preview program");
    assert_eq!(expected.nodes().len(), 9);

    let request = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack_from_document(&document, profile.clone())
        .expect("document provides one valid layer stack");
    let artifact =
        MaterialArtifact::build(&document, request, []).expect("layer stack artifact builds");
    let stored = artifact
        .layer_stack
        .as_ref()
        .expect("artifact retains the admitted layer stack preview");
    assert_eq!(stored.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(stored.program.as_ref(), Some(&expected));

    let handle = GenerationalHandle::new(9, 1);
    let response = artifact
        .compile_runtime_response(handle, 1)
        .expect("layer stack runtime response compiles");
    assert_eq!(
        response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(expected.hash())
    );
    assert_eq!(response.optical_program.as_ref(), Some(&expected));
    assert_eq!(response.record.optical_program, response.optical_program);
    assert_eq!(
        response.optical_source_status(),
        MaterialOpticalSourceStatus::Missing
    );
    let mut tables = MaterialExecutionTables::new();
    assert!(matches!(
        response.publish_optical_program(&mut tables),
        Err(MaterialExecutionError::MissingOpticalResponseSource)
    ));

    // The bound directional path compiles the layer stack layout, asks the
    // resolver for each layer/substrate terminal, and publishes both sources.
    let resolver = terminal_resolver(4, &[10, 11, 12]);
    let bound = artifact
        .compile_runtime_response_with_bound_directional_resolver(handle, 2, &resolver)
        .expect("layer stack compiles through the bound directional resolver");
    assert_eq!(
        bound.optical_program.as_ref().map(|program| program.hash()),
        Some(expected.hash())
    );
    assert_eq!(bound.record.optical_program, bound.optical_program);
    let source = bound
        .optical_response_source
        .as_deref()
        .expect("bound response source");
    let coverage = bound
        .optical_coverage_source
        .as_deref()
        .expect("bound coverage source");
    assert!(!source.trim().is_empty());
    assert!(!coverage.trim().is_empty());
    assert_eq!(
        bound.optical_source_status(),
        MaterialOpticalSourceStatus::Ready
    );
    let mut tables = MaterialExecutionTables::new();
    let index = bound
        .publish_optical_program(&mut tables)
        .expect("layer stack response publishes")
        .expect("registered optical program index");
    assert_eq!(
        tables.optical_program(index).unwrap().hash(),
        expected.hash()
    );
    assert_eq!(tables.optical_response_source(index), Some(source));
    assert_eq!(tables.optical_coverage_source(index), Some(coverage));

    // The unbound directional and static-response resolver entries also
    // compile the same layer stack program.
    let directional = artifact
        .compile_runtime_response_with_directional_resolver(handle, 2, &resolver)
        .expect("layer stack compiles through the directional resolver");
    assert_eq!(
        directional
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(expected.hash())
    );
    assert!(directional
        .optical_response_source
        .as_deref()
        .is_some_and(|source| !source.trim().is_empty()));
    assert!(directional
        .optical_coverage_source
        .as_deref()
        .is_some_and(|source| !source.trim().is_empty()));
    let mut directional_tables = MaterialExecutionTables::new();
    assert!(directional
        .publish_optical_program(&mut directional_tables)
        .expect("directional layer stack response publishes")
        .is_some());

    let optical_resolver = |schema: ClosureSchemaId, hash: u64| {
        if schema == ClosureSchemaId::new(4) && [10, 11, 12].contains(&hash) {
            prism_render_material::OpticalTerminalPayload::new([0.2; 3], [0.7; 3]).ok()
        } else {
            None
        }
    };
    let static_response = artifact
        .compile_runtime_response_with_optical_resolver(handle, 2, &optical_resolver)
        .expect("layer stack compiles through the static optical resolver");
    assert_eq!(
        static_response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(expected.hash())
    );
    assert!(static_response
        .optical_response_source
        .as_deref()
        .is_some_and(|source| !source.trim().is_empty()));
    assert!(static_response
        .optical_coverage_source
        .as_deref()
        .is_some_and(|source| !source.trim().is_empty()));

    // Consecutive builds of the same authored stack keep the same program.
    let second_document = document_with_stack(&stack);
    let second_request = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack(stack.clone(), profile.clone());
    let second = MaterialArtifact::build(&second_document, second_request, [])
        .expect("second build succeeds");
    let second_response = second
        .compile_runtime_response(handle, 3)
        .expect("second response compiles");
    assert_eq!(
        second_response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(expected.hash())
    );
}

#[test]
fn layer_stack_artifact_changes_hash_between_smooth_and_rough_interfaces() {
    let profile = capable_profile(&[4]);
    let smooth_stack = two_layer_stack(0.0);
    let rough_stack = two_layer_stack(0.4);
    let smooth_document = document_with_stack(&smooth_stack);
    let rough_document = document_with_stack(&rough_stack);
    let smooth_program = smooth_stack
        .preview(&profile)
        .program
        .expect("smooth program");
    let rough_program = rough_stack
        .preview(&profile)
        .program
        .expect("rough program");
    assert_ne!(smooth_program.hash(), rough_program.hash());

    let smooth_artifact = MaterialArtifact::build(
        &smooth_document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack(smooth_stack, profile.clone()),
        [],
    )
    .expect("smooth artifact builds");
    let rough_artifact = MaterialArtifact::build(
        &rough_document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack(rough_stack, profile),
        [],
    )
    .expect("rough artifact builds");
    let smooth_response = smooth_artifact
        .compile_runtime_response(GenerationalHandle::new(9, 2), 1)
        .expect("smooth response compiles");
    let rough_response = rough_artifact
        .compile_runtime_response(GenerationalHandle::new(9, 2), 1)
        .expect("rough response compiles");
    assert_eq!(
        smooth_response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(smooth_program.hash())
    );
    assert_eq!(
        rough_response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(rough_program.hash())
    );
    assert_ne!(
        smooth_response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        rough_response
            .optical_program
            .as_ref()
            .map(|program| program.hash())
    );
}

#[test]
fn layer_stack_artifact_rejects_blocking_target_profiles() {
    let stack = two_layer_stack(0.4);
    let document = document_with_stack(&stack);

    // Missing OrderedLayer capability blocks admission.
    let mut no_layer = CompileReportProfile::new("target/no-layer", OpticalBudget::default());
    no_layer.capabilities = [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::RuntimeOpticalParameters,
    ]
    .into_iter()
    .collect();
    no_layer.schemas = [ClosureSchemaId::new(4)].into_iter().collect();
    let error = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack(stack.clone(), no_layer),
        [],
    )
    .expect_err("a target without OrderedLayer must reject the stack");
    let MaterialArtifactError::LayerStackRejected { reason } = &error else {
        panic!("unexpected error {error:?}");
    };
    assert!(!reason.is_empty());
    assert!(error.to_string().contains("layer stack rejected by target"));
    assert!(
        reason.contains("OrderedLayer") || reason.contains("capability"),
        "{reason}"
    );

    // Tight optical node budget blocks admission.
    let tight = CompileReportProfile::new(
        "target/tight",
        OpticalBudget::new(5, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX),
    );
    let mut tight = tight;
    tight.capabilities = [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ]
    .into_iter()
    .collect();
    tight.schemas = [ClosureSchemaId::new(4)].into_iter().collect();
    let error = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface").with_layer_stack(stack, tight),
        [],
    )
    .expect_err("an over-budget stack must be rejected");
    let MaterialArtifactError::LayerStackRejected { reason } = &error else {
        panic!("unexpected error {error:?}");
    };
    assert!(reason.contains("BudgetExceeded"), "{reason}");
}

#[test]
fn layer_stack_artifact_fails_closed_for_missing_multiple_and_invalid_stacks() {
    let profile = capable_profile(&[4]);

    // No stack element in the document.
    let missing_document = surface_document();
    let error = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack_from_document(&missing_document, profile.clone())
        .expect_err("a document without a stack is rejected");
    assert_eq!(error, LayerStackError::MissingStack);

    // Two stack elements in the document.
    let stack = two_layer_stack(0.4);
    let mut duplicate_document = document_with_stack(&stack);
    let element = stack.to_document_element().expect("stack element");
    duplicate_document.elements.push(element);
    let duplicate_document = parse_materialx(&export_materialx(&duplicate_document))
        .expect("duplicate stack document parses");
    assert_eq!(
        LayerStack::from_document(&duplicate_document).expect_err("two stacks are ambiguous"),
        LayerStackError::MultipleStacks { count: 2 }
    );
    let error = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack_from_document(&duplicate_document, profile.clone())
        .expect_err("multiple stacks are rejected");
    assert_eq!(error, LayerStackError::MultipleStacks { count: 2 });

    // An out-of-range authored roughness is rejected before any artifact exists.
    let invalid_xml = r#"<materialx version="1.39"><prism_layer_stack name="s" graph="g" version="1"><input name="substrate_schema" type="string" value="4" /><input name="substrate_content_hash" type="string" value="10" /><prism_layer name="coat"><input name="surface_schema" type="string" value="4" /><input name="surface_content_hash" type="string" value="11" /><input name="interface_eta_a" type="float" value="1" /><input name="interface_eta_b" type="float" value="1.5" /><input name="interface_roughness" type="float" value="1.5" /><input name="medium_absorption" type="color3" value="0.1, 0.2, 0.3" /><input name="medium_thickness" type="float" value="0.25" /></prism_layer></prism_layer_stack></materialx>"#;
    let invalid_document = parse_materialx(invalid_xml).expect("invalid values stay parseable");
    let error = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack_from_document(&invalid_document, profile)
        .expect_err("invalid stack values are rejected");
    assert!(
        matches!(
            error,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::InterfaceRoughness,
                ..
            }
        ),
        "unexpected error {error:?}"
    );
}

#[test]
fn layer_stack_artifact_allows_procedural_graph_without_optical_program() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let mut document = parse_materialx(
        r#"<materialx>
            <nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph>
            <nodegraph name="procedural">
              <constant name="value" type="float" value="0.25"/>
              <output name="out" type="float" nodename="value"/>
            </nodegraph>
        </materialx>"#,
    )
    .expect("valid surface and procedural document");
    stack.apply_to_document(&mut document).unwrap();
    let document = parse_materialx(&export_materialx(&document)).expect("document parses");
    let expected = stack.preview(&profile).program.expect("preview program");

    let mut request =
        MaterialArtifactRequest::surface("surface", "surface").with_layer_stack(stack, profile);
    request.procedural_graph = Some("procedural".into());
    let artifact = MaterialArtifact::build(&document, request, [])
        .expect("a procedural graph without an optical program may coexist with a layer stack");
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(9, 4), 1)
        .expect("response compiles");
    assert!(response.procedural.is_some());
    assert_eq!(
        response
            .optical_program
            .as_ref()
            .map(|program| program.hash()),
        Some(expected.hash())
    );
    assert_eq!(response.record.optical_program, response.optical_program);
}

#[test]
fn layer_stack_artifact_rejects_conflicting_procedural_optical_program() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface").with_layer_stack(stack, profile),
        [],
    )
    .expect("layer stack artifact builds");

    let output = MaterialNodeId(1);
    let optical_root = OpticalNodeId::new(1);
    artifact.procedural_graph = Some(MaterialGraph {
        nodes: BTreeMap::from([
            (
                output,
                MaterialNode::Closure {
                    kind: ClosureKind::Diffuse,
                    inputs: vec![MaterialNodeId(2)],
                },
            ),
            (
                MaterialNodeId(2),
                MaterialNode::Constant(MaterialValue::Scalar(1.0)),
            ),
        ]),
        output: Some(output),
        plan: None,
        optical_graph: Some(
            OpticalGraph::new(
                vec![OpticalNode::new(
                    optical_root,
                    OpticalOp::SurfaceClosure {
                        schema: ClosureSchemaId::new(4),
                        content_hash: 10,
                    },
                )],
                optical_root,
            )
            .expect("single closure is valid"),
        ),
        ..Default::default()
    });

    let error = artifact
        .compile_runtime_response(GenerationalHandle::new(9, 5), 1)
        .expect_err("two optical program sources must not be silently resolved");
    assert!(matches!(
        error,
        MaterialArtifactError::ConflictingOpticalPrograms
    ));
    assert!(error
        .to_string()
        .contains("both a procedural optical program"));
}

#[test]
fn openpbr_reduction_does_not_drop_layer_stack_program() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let expected = stack.preview(&profile).program.expect("preview program");
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface").with_layer_stack(stack, profile),
        [],
    )
    .expect("layer stack artifact builds");
    artifact.openpbr_reduction = Some(MaterialOpenPbrReduction::new(ClosureSchemaId::new(4)));

    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(9, 6), 1)
        .expect("layer stack response compiles with reduction configured");
    assert_eq!(response.optical_program.as_ref(), Some(&expected));
    assert_eq!(response.record.optical_program, response.optical_program);
    assert_eq!(
        response.optical_source_status(),
        MaterialOpticalSourceStatus::Missing
    );
}

fn report_profile() -> CompileReportProfile {
    let mut profile = capable_profile(&[4]);
    profile
        .capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    profile
}

fn static_resolver(
    schema: u64,
    hashes: &[u64],
) -> impl Fn(ClosureSchemaId, u64) -> Option<prism_render_material::OpticalTerminalPayload> + '_ {
    move |candidate: ClosureSchemaId, hash: u64| {
        (candidate == ClosureSchemaId::new(schema) && hashes.contains(&hash))
            .then(|| prism_render_material::OpticalTerminalPayload::new([0.2; 3], [0.7; 3]).ok())
            .flatten()
    }
}

#[test]
fn layer_stack_artifact_report_uses_published_layer_program_and_capabilities() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let expected = stack.preview(&profile).program.expect("preview program");
    let artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack(stack, profile.clone()),
        [],
    )
    .expect("layer stack artifact builds");
    let resolver = terminal_resolver(4, &[10, 11, 12]);
    let response = artifact
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(9, 7),
            2,
            &resolver,
        )
        .expect("bound layer stack response compiles");
    let source = response
        .optical_response_source
        .as_deref()
        .expect("bound response source");
    let coverage = response
        .optical_coverage_source
        .as_deref()
        .expect("bound coverage source");
    let report_profile = report_profile();
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &report_profile,
    ));

    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(report.decision, CompileDecision::Admitted);
    assert_eq!(report.topology_hash, Some(expected.hash()));
    assert_eq!(report.optical_cost, Some(expected.cost()));
    assert_eq!(
        report.root,
        expected
            .topological_order()
            .position(|node| node == expected.root())
    );
    assert_eq!(report.nodes.len(), expected.nodes().len());
    assert_eq!(
        report.costs[&CompileResource::OpticalNodes],
        CompileObservation::Known(expected.cost().nodes)
    );
    assert_eq!(
        report.costs[&CompileResource::LayerNodes],
        CompileObservation::Known(2)
    );
    assert_eq!(
        report.costs[&CompileResource::TerminalNodes],
        CompileObservation::Known(3)
    );
    assert_eq!(
        report.costs[&CompileResource::OpticalSourceBytes],
        CompileObservation::Known(source.len() as u64)
    );
    assert_eq!(
        report.costs[&CompileResource::OpticalCoverageSourceBytes],
        CompileObservation::Known(coverage.len() as u64)
    );
    assert_eq!(
        report.costs[&CompileResource::RuntimeOpticalParameterWords],
        CompileObservation::Known(u64::from(
            response
                .record
                .optical_parameters
                .as_ref()
                .expect("bound response runtime layout")
                .layout()
                .word_count()
        ))
    );
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::StaticOpticalProgram));
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::OrderedLayer));
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::RuntimeOpticalParameters));
    assert!(report.schemas.contains(&ClosureSchemaId::new(4)));
    assert!(report
        .budgets
        .iter()
        .all(|budget| budget.status == CompileBudgetStatus::WithinLimit));
    assert!(report.diagnostics.iter().all(|diagnostic| {
        diagnostic.code != CompileReportDiagnosticCode::InconsistentArtifact
            && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionApplied
            && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionRetained
    }));
}

#[test]
fn layer_stack_artifact_report_agrees_for_smooth_and_reduced_stacks() {
    let profile = capable_profile(&[4]);
    for roughness in [0.0, 0.4] {
        let stack = two_layer_stack(roughness);
        let document = document_with_stack(&stack);
        let expected = stack.preview(&profile).program.expect("preview program");
        let mut artifact = MaterialArtifact::build(
            &document,
            MaterialArtifactRequest::surface("surface", "surface")
                .with_layer_stack(stack, profile.clone()),
            [],
        )
        .expect("layer stack artifact builds");
        artifact.openpbr_reduction = Some(MaterialOpenPbrReduction::new(ClosureSchemaId::new(4)));
        let resolver = static_resolver(4, &[10, 11, 12]);
        let response = artifact
            .compile_runtime_response_with_optical_resolver(
                GenerationalHandle::new(9, 8),
                2,
                &resolver,
            )
            .expect("static layer stack response compiles");
        assert_eq!(response.optical_program.as_ref(), Some(&expected));
        let report = compile_report(CompileReportRequest::new(
            CompileReportInput::Artifact {
                artifact: &artifact,
                response: Ok(&response),
            },
            &profile,
        ));
        assert_eq!(report.path, CompilePath::StaticOpticalProgram);
        assert_eq!(report.decision, CompileDecision::Admitted);
        assert_eq!(report.topology_hash, Some(expected.hash()));
        assert_eq!(report.optical_cost, Some(expected.cost()));
        assert!(report
            .required_capabilities
            .contains(&CompileCapability::OrderedLayer));
        assert!(report.diagnostics.iter().all(|diagnostic| {
            diagnostic.code != CompileReportDiagnosticCode::InconsistentArtifact
                && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionApplied
                && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionRetained
        }));
    }
}

#[test]
fn layer_stack_artifact_report_collects_procedural_graph_without_false_reduction() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let mut document = parse_materialx(
        r#"<materialx>
            <nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph>
            <nodegraph name="procedural">
              <constant name="value" type="float" value="0.25"/>
              <output name="out" type="float" nodename="value"/>
            </nodegraph>
        </materialx>"#,
    )
    .expect("valid surface and procedural document");
    stack.apply_to_document(&mut document).unwrap();
    let document = parse_materialx(&export_materialx(&document)).expect("document parses");
    let expected = stack.preview(&profile).program.expect("preview program");
    let mut request = MaterialArtifactRequest::surface("surface", "surface")
        .with_layer_stack(stack, profile.clone());
    request.procedural_graph = Some("procedural".into());
    let artifact = MaterialArtifact::build(&document, request, [])
        .expect("procedural graph without an optical program coexists with the layer stack");
    let resolver = static_resolver(4, &[10, 11, 12]);
    let response = artifact
        .compile_runtime_response_with_optical_resolver(GenerationalHandle::new(9, 9), 2, &resolver)
        .expect("layer stack response compiles with procedural metadata");
    assert!(response.procedural.is_some());
    assert_eq!(response.optical_program.as_ref(), Some(&expected));
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &profile,
    ));
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(report.decision, CompileDecision::Admitted);
    assert_eq!(report.topology_hash, Some(expected.hash()));
    assert!(report.diagnostics.iter().all(|diagnostic| {
        diagnostic.code != CompileReportDiagnosticCode::InconsistentArtifact
            && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionApplied
            && diagnostic.code != CompileReportDiagnosticCode::OpenPbrReductionRetained
    }));
}

#[test]
fn layer_stack_artifact_report_rejects_missing_ordered_layer_capability() {
    let stack = two_layer_stack(0.4);
    let profile = capable_profile(&[4]);
    let document = document_with_stack(&stack);
    let artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack(stack, profile.clone()),
        [],
    )
    .expect("layer stack artifact builds");
    let resolver = static_resolver(4, &[10, 11, 12]);
    let response = artifact
        .compile_runtime_response_with_optical_resolver(
            GenerationalHandle::new(9, 10),
            2,
            &resolver,
        )
        .expect("static layer stack response compiles");
    let mut limited = profile;
    assert!(limited
        .capabilities
        .remove(&CompileCapability::OrderedLayer));
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &artifact,
            response: Ok(&response),
        },
        &limited,
    ));
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(report.decision, CompileDecision::Rejected);
    assert!(report.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == CompileReportDiagnosticCode::MissingCapability
            && diagnostic.reason.contains("OrderedLayer")
    }));
    assert!(report.diagnostics.iter().all(|diagnostic| {
        diagnostic.code != CompileReportDiagnosticCode::InconsistentArtifact
    }));
}

/// A strongly dispersive film on the top layer, far outside the flat
/// three-channel approximation at the sampled wavelengths.
fn filmed_stack(spectrum: FilmSpectrum) -> LayerStack {
    let mut stack = two_layer_stack(0.4);
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmIor,
            LayerParameterValue::Scalar(2.35),
        )
        .expect("author film index");
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(700.0),
        )
        .expect("author film thickness");
    stack.set_film_spectrum(spectrum);
    stack
}

#[test]
fn layer_stack_artifact_carries_the_authored_film_spectrum_into_its_source_and_report() {
    let profile = capable_profile(&[4]);
    let handle = GenerationalHandle::new(9, 11);
    let resolver = terminal_resolver(4, &[10, 11, 12]);

    let three_stack = filmed_stack(FilmSpectrum::ThreeChannel);
    let three_document = document_with_stack(&three_stack);
    let three_artifact = MaterialArtifact::build(
        &three_document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack_from_document(&three_document, profile.clone())
            .expect("document provides one valid layer stack"),
        [],
    )
    .expect("three channel artifact builds");
    assert_eq!(three_artifact.film_spectrum, FilmSpectrum::ThreeChannel);
    assert_eq!(
        three_artifact
            .layer_stack
            .as_ref()
            .expect("retained preview")
            .film_spectrum,
        FilmSpectrum::ThreeChannel
    );
    let three = three_artifact
        .compile_runtime_response_with_bound_directional_resolver(handle, 2, &resolver)
        .expect("three channel bound response compiles");
    let three_source = three
        .optical_response_source
        .as_deref()
        .expect("three channel source");
    assert!(
        !three_source.contains("layer_film_wl"),
        "the historical artifact must keep the recorded three channel bytes"
    );

    // The authored attribute reaches the artifact, the retained preview and
    // the published bound source.
    let spectral_stack = filmed_stack(FilmSpectrum::Spectral);
    let spectral_document = document_with_stack(&spectral_stack);
    let spectral_artifact = MaterialArtifact::build(
        &spectral_document,
        MaterialArtifactRequest::surface("surface", "surface")
            .with_layer_stack_from_document(&spectral_document, profile.clone())
            .expect("document provides one valid layer stack"),
        [],
    )
    .expect("spectral artifact builds");
    assert_eq!(spectral_artifact.film_spectrum, FilmSpectrum::Spectral);
    assert_eq!(
        spectral_artifact
            .layer_stack
            .as_ref()
            .expect("retained preview")
            .film_spectrum,
        FilmSpectrum::Spectral
    );
    let spectral = spectral_artifact
        .compile_runtime_response_with_bound_directional_resolver(handle, 2, &resolver)
        .expect("spectral bound response compiles");
    let spectral_source = spectral
        .optical_response_source
        .as_deref()
        .expect("spectral source");
    assert!(
        spectral_source.contains("let layer_film_wl=vec4<f32>"),
        "the spectral body must bake the wavelength register"
    );
    let delta = spectral_source.len() as i64 - three_source.len() as i64;
    eprintln!(
        "[artifact-spectral] three_bytes={} spectral_bytes={} delta={delta:+}B",
        three_source.len(),
        spectral_source.len()
    );
    assert!(delta > 0, "the baked sampler must cost bytes: {delta:+}B");

    // The report describes exactly the mode that was compiled.
    let report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &spectral_artifact,
            response: Ok(&spectral),
        },
        &report_profile(),
    ));
    assert_eq!(report.decision, CompileDecision::Admitted);
    assert!(
        report.diagnostics.iter().all(|diagnostic| {
            diagnostic.code != CompileReportDiagnosticCode::InconsistentArtifact
        }),
        "{:?}",
        report.diagnostics
    );

    // A drifted artifact cannot claim a mode its preview did not compile:
    // the report detects the mismatch instead of publishing a self
    // contradictory response.
    let mut drifted = spectral_artifact;
    drifted.film_spectrum = FilmSpectrum::ThreeChannel;
    let drifted_report = compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact: &drifted,
            response: Ok(&spectral),
        },
        &report_profile(),
    ));
    let diagnostic = drifted_report
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == CompileReportDiagnosticCode::InconsistentArtifact)
        .expect("mode drift is an inconsistent artifact");
    assert!(
        diagnostic.reason.contains("film spectrum"),
        "{}",
        diagnostic.reason
    );
    assert_ne!(drifted_report.decision, CompileDecision::Admitted);
}
