//! Integration coverage for OpenPBR equivalence reduction in authoring.

use prism_render_architecture::abi::GenerationalHandle;
use prism_render_material::directional_codegen::{
    DirectionalOpticalResolver, DirectionalOpticalTerminal, DirectionalParameterBlendSchema,
};
use prism_render_material::{
    ClosureSchemaId, GpuSurfaceParameters, MaterialExecutionTables, MaterialGraph,
    MaterialNode, MaterialNodeId, MaterialValue, MaterialVtFormat, MaterialVtSourceDescriptor,
    MaterialVtSourceSnapshot, OpticalBudget, OpticalGraph, OpticalNode, OpticalNodeId, OpticalOp,
    OpticalProgram,
};
use prism_render_material_authoring::compile_report::{
    CompileCapability, CompileDecision, CompilePath, CompileReportDiagnosticCode,
    CompileReportInput, CompileReportProfile, CompileReportRequest,
};
use prism_render_material_authoring::{
    compile_report, parse_materialx, MaterialArtifact, MaterialArtifactRequest,
    MaterialOpenPbrReduction, MaterialOpticalSourceStatus, MaterialVtAuthoringBinding,
};

const SCHEMA: ClosureSchemaId = ClosureSchemaId::new(7);

fn surface_artifact(optical_graph: OpticalGraph) -> MaterialArtifact {
    let document = parse_materialx(
        r#"<materialx><nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph></materialx>"#,
    )
    .expect("surface parses");
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        [],
    )
    .expect("surface artifact builds");
    let output = MaterialNodeId(1);
    artifact.procedural_graph = Some(MaterialGraph {
        nodes: std::collections::BTreeMap::from([
            (
                output,
                MaterialNode::Closure {
                    kind: prism_render_material::ClosureKind::Diffuse,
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
        optical_graph: Some(optical_graph),
        ..Default::default()
    });
    artifact
}

fn single_terminal_program() -> OpticalGraph {
    let root = OpticalNodeId::new(0);
    OpticalGraph::new(
        vec![OpticalNode::new(
            root,
            OpticalOp::SurfaceClosure {
                schema: SCHEMA,
                content_hash: 17,
            },
        )],
        root,
    )
    .expect("single closure is valid")
}

fn layer_program() -> OpticalGraph {
    let top = OpticalNodeId::new(0);
    let bottom = OpticalNodeId::new(1);
    let interface = OpticalNodeId::new(2);
    let medium = OpticalNodeId::new(3);
    let root = OpticalNodeId::new(4);
    OpticalGraph::new(
        vec![
            OpticalNode::new(
                top,
                OpticalOp::SurfaceClosure {
                    schema: SCHEMA,
                    content_hash: 100,
                },
            ),
            OpticalNode::new(
                bottom,
                OpticalOp::SurfaceClosure {
                    schema: SCHEMA,
                    content_hash: 200,
                },
            ),
            OpticalNode::new(
                interface,
                OpticalOp::Interface {
                    eta_a: 1.0,
                    eta_b: 1.5,
                },
            ),
            OpticalNode::new(
                medium,
                OpticalOp::Medium {
                    absorption: [0.0; 3],
                    thickness: 0.0,
                },
            ),
            OpticalNode::new(
                root,
                OpticalOp::Layer {
                    top,
                    bottom,
                    interface,
                    medium,
                },
            ),
        ],
        root,
    )
    .expect("layer graph is valid")
}

fn parameter_blend_program(weight: f32) -> OpticalGraph {
    let left = OpticalNodeId::new(0);
    let right = OpticalNodeId::new(1);
    let weight_node = OpticalNodeId::new(2);
    let root = OpticalNodeId::new(3);
    OpticalGraph::new(
        vec![
            OpticalNode::new(
                left,
                OpticalOp::SurfaceClosure {
                    schema: SCHEMA,
                    content_hash: 101,
                },
            ),
            OpticalNode::new(
                right,
                OpticalOp::SurfaceClosure {
                    schema: SCHEMA,
                    content_hash: 202,
                },
            ),
            OpticalNode::new(weight_node, OpticalOp::ScalarConstant { value: weight }),
            OpticalNode::new(
                root,
                OpticalOp::ParameterBlend {
                    a: left,
                    b: right,
                    weight: weight_node,
                },
            ),
        ],
        root,
    )
    .expect("blend graph is valid")
}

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
        CompileCapability::RuntimeOpticalParameters,
    ]);
    profile.schemas.insert(SCHEMA);
    profile
}

fn report_for(
    artifact: &MaterialArtifact,
    response: &prism_render_material_authoring::MaterialRuntimeResponse,
) -> prism_render_material_authoring::CompileReport {
    let profile = profile();
    compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact,
            response: Ok(response),
        },
        &profile,
    ))
}

struct OpenPbrResolver;

impl DirectionalOpticalResolver for OpenPbrResolver {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<DirectionalOpticalTerminal> {
        (schema == SCHEMA)
            .then(|| directional_terminal(content_hash))
            .flatten()
    }

    fn parameter_blend(
        &self,
        _program: &OpticalProgram,
        _node: OpticalNodeId,
    ) -> Option<DirectionalOpticalTerminal> {
        None
    }

    fn parameter_blend_schema(
        &self,
        schema: ClosureSchemaId,
    ) -> Option<DirectionalParameterBlendSchema> {
        (schema == SCHEMA).then_some(DirectionalParameterBlendSchema::OpenPbrSurface)
    }
}

fn directional_terminal(hash: u64) -> Option<DirectionalOpticalTerminal> {
    if hash != 101 && hash != 202 {
        return None;
    }
    let roughness = if hash == 101 { 0.2 } else { 0.7 };
    DirectionalOpticalTerminal::new(
        GpuSurfaceParameters {
            specular_roughness: roughness,
            ..Default::default()
        },
        [0.7; 3],
    )
    .ok()
}

fn texture_binding() -> MaterialVtAuthoringBinding {
    let descriptor = MaterialVtSourceDescriptor::new(31, 2, 2, 1, 2, 2, MaterialVtFormat::Rgba8Unorm)
        .expect("valid descriptor");
    MaterialVtAuthoringBinding {
        graph: "surface".into(),
        node: "albedo".into(),
        semantic: 0,
        bindless_index: 17,
        generation: 4,
        sampler_index: 9,
        source: MaterialVtSourceSnapshot::new(descriptor, vec![128; 20]).expect("valid source"),
    }
}

#[test]
fn existing_openpbr_terminal_reduces_to_legacy_fast_path_and_reports_proof() {
    let mut artifact = surface_artifact(single_terminal_program());
    artifact.openpbr_reduction = Some(MaterialOpenPbrReduction::new(SCHEMA));

    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(1, 1), 1)
        .expect("reduced response compiles");
    assert!(response.optical_program.is_none());
    assert!(response.record.optical_program.is_none());
    assert!(response
        .procedural
        .as_ref()
        .is_some_and(|procedural| procedural.optical_program.is_some()));
    assert_eq!(
        response.optical_source_status(),
        MaterialOpticalSourceStatus::Absent
    );
    let mut tables = MaterialExecutionTables::new();
    assert!(response
        .publish_optical_program(&mut tables)
        .expect("reduced response publishes without an optical program")
        .is_none());

    let resolved = artifact
        .compile_runtime_response_with_optical_resolver(
            GenerationalHandle::new(1, 1),
            1,
            &|_, _| None,
        )
        .expect("reduced program never invokes terminal codegen");
    assert_eq!(
        resolved.optical_source_status(),
        MaterialOpticalSourceStatus::Absent
    );
    let bound = artifact
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(1, 1),
            1,
            &OpenPbrResolver,
        )
        .expect("reduced program skips bound directional codegen");
    assert!(bound.optical_program.is_none());
    assert!(bound.record.optical_program.is_none());
    assert!(bound.record.optical_parameters.is_none());
    assert_eq!(
        bound.optical_source_status(),
        MaterialOpticalSourceStatus::Absent
    );
    assert!(bound
        .publish_optical_program(&mut tables)
        .expect("reduced bound response publishes")
        .is_none());

    let report = report_for(&artifact, &response);
    assert_eq!(report.path, CompilePath::SurfaceFastPath);
    assert_eq!(report.decision, CompileDecision::Admitted);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpenPbrReductionApplied)
        .expect("reduction report diagnostic");
    assert!(diagnostic.reason.contains("proof_hash="));
    assert!(diagnostic.reason.contains("openpbr_reduction.applied"));
    assert!(diagnostic.reason.contains("fast_path=existing_terminal"));
}

#[test]
fn frozen_parameter_blend_reduces_only_without_resource_dependencies() {
    let weight = OpticalNodeId::new(2);
    let mut artifact = surface_artifact(parameter_blend_program(0.25));
    artifact.openpbr_reduction = Some(
        MaterialOpenPbrReduction::new(SCHEMA)
            .with_parameter_blend_contract(Some(
                DirectionalParameterBlendSchema::OpenPbrSurface,
            ))
            .with_frozen_inputs(vec![weight]),
    );

    let reduced = artifact
        .compile_runtime_response(GenerationalHandle::new(2, 1), 1)
        .expect("frozen blend compiles");
    assert!(reduced.optical_program.is_none());
    assert_eq!(
        reduced.optical_source_status(),
        MaterialOpticalSourceStatus::Absent
    );
    let report = report_for(&artifact, &reduced);
    assert_eq!(report.path, CompilePath::SurfaceFastPath);
    assert_eq!(report.decision, CompileDecision::Admitted);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpenPbrReductionApplied)
        .expect("frozen blend report diagnostic");
    assert!(diagnostic.reason.contains("fast_path=frozen_parameter_blend"));

    let mut textured = artifact.clone();
    textured.textures.push(texture_binding());
    let retained = textured
        .compile_runtime_response(GenerationalHandle::new(2, 1), 1)
        .expect("textured frozen blend compiles");
    assert!(retained.optical_program.is_some());
    assert!(retained.record.optical_program.is_some());
    let report = report_for(&textured, &retained);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpenPbrReductionRetained)
        .expect("resource dependency retains the program");
    assert!(diagnostic
        .reason
        .contains("openpbr_reduction.frozen_blend_requires_resources"));

    let compiled = textured
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(2, 1),
            1,
            &OpenPbrResolver,
        )
        .expect("retained program compiles through the directional resolver");
    assert_eq!(
        compiled.optical_source_status(),
        MaterialOpticalSourceStatus::Ready
    );
    let mut tables = MaterialExecutionTables::new();
    assert!(compiled
        .publish_optical_program(&mut tables)
        .expect("retained response publishes")
        .is_some());
}

#[test]
fn layered_and_runtime_weight_programs_stay_layered_with_stable_diagnostics() {
    let mut layered = surface_artifact(layer_program());
    layered.openpbr_reduction = Some(MaterialOpenPbrReduction::new(SCHEMA));
    let response = layered
        .compile_runtime_response(GenerationalHandle::new(3, 1), 1)
        .expect("layered program compiles");
    assert!(response.optical_program.is_some());
    assert!(response.record.optical_program.is_some());
    let report = report_for(&layered, &response);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_ne!(report.decision, CompileDecision::Rejected);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpenPbrReductionRetained)
        .expect("layered retention diagnostic");
    assert!(diagnostic
        .reason
        .contains("openpbr_reduction.layer_requires_ordered_transport"));
    assert_eq!(diagnostic.nodes.len(), 1);

    let mut runtime_weight = surface_artifact(parameter_blend_program(0.5));
    runtime_weight.openpbr_reduction = Some(
        MaterialOpenPbrReduction::new(SCHEMA)
            .with_parameter_blend_contract(Some(
                DirectionalParameterBlendSchema::OpenPbrSurface,
            ))
            // Weight node 2 is intentionally not frozen: it stays runtime-mutable.
    );
    let response = runtime_weight
        .compile_runtime_response(GenerationalHandle::new(3, 1), 1)
        .expect("runtime-weight program compiles");
    assert!(response.optical_program.is_some());
    assert!(response.record.optical_program.is_some());
    let report = report_for(&runtime_weight, &response);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|item| item.code == CompileReportDiagnosticCode::OpenPbrReductionRetained)
        .expect("runtime weight retention diagnostic");
    assert!(diagnostic.reason.contains("openpbr_reduction.runtime_weight"));
    assert!(diagnostic.reason.contains("fast_path=runtime_weight"));
}

#[test]
fn absent_policy_preserves_historical_behavior_without_diagnostics() {
    let artifact = surface_artifact(parameter_blend_program(0.5));
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(4, 1), 1)
        .expect("unconfigured artifact compiles");
    assert!(response.optical_program.is_some());
    assert!(response.record.optical_program.is_some());
    let report = report_for(&artifact, &response);
    assert!(report.diagnostics.iter().all(|item| {
        item.code != CompileReportDiagnosticCode::OpenPbrReductionApplied
            && item.code != CompileReportDiagnosticCode::OpenPbrReductionRetained
    }));
}
