//! Serialized runtime storage has exact costs, separate from IR estimates.

use super::*;
use prism_render_material::directional_codegen::DirectionalOpticalTerminal;

fn bound_artifact() -> (MaterialArtifact, MaterialRuntimeResponse) {
    let mut artifact = artifact();
    let program = layered(false, 0, false);
    let mut graph = MaterialGraph::default();
    graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Constant(MaterialValue::Scalar(1.0)),
    );
    graph.output = Some(MaterialNodeId(0));
    graph.optical_graph =
        Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).unwrap());
    artifact.procedural_graph = Some(graph);
    let mut response = artifact
        .compile_runtime_response_with_bound_directional_resolver(
            GenerationalHandle::new(11, 1),
            1,
            &|_, _| DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).ok(),
        )
        .unwrap();
    response.bind_layer_texture_partition(0, &[1, 0]).unwrap();
    (artifact, response)
}

fn inspect(
    artifact: &MaterialArtifact,
    response: &MaterialRuntimeResponse,
    profile: &CompileReportProfile,
) -> CompileReport {
    compile_report(CompileReportRequest::new(
        CompileReportInput::Artifact {
            artifact,
            response: Ok(response),
        },
        profile,
    ))
}

/// Real packed bytes must be known and finite without inventing residency,
/// texture-query counts or elapsed GPU time from a CPU-side layout.
#[test]
fn runtime_storage_costs_match_serialized_span_and_enforce_exact_budget() {
    let (artifact, response) = bound_artifact();
    let data = response.record.optical_parameters.as_ref().unwrap();
    let bytes = data.pack().len() as u64 * 4;
    let mut target = profile();
    target
        .capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    let result = inspect(&artifact, &response, &target);
    assert_eq!(result.decision, CompileDecision::Admitted);
    for (key, value) in [
        (CompileResource::RuntimeOpticalParameterWords, bytes / 4),
        (CompileResource::RuntimeOpticalParameterBytes, bytes),
        (CompileResource::RuntimeOpticalTerminals, 2),
        (CompileResource::LayerTextureRows, 1),
    ] {
        assert_eq!(result.costs[&key], CompileObservation::Known(value));
    }
    assert_eq!(
        result.costs[&CompileResource::PersistentGpuBytes],
        CompileObservation::Unknown(CompileUnknown::NotMeasured)
    );
    assert_eq!(
        result.costs[&CompileResource::TextureQueries],
        CompileObservation::Unknown(CompileUnknown::NotDerivable)
    );
    target
        .limits
        .insert(CompileResource::RuntimeOpticalParameterBytes, bytes);
    assert_eq!(
        inspect(&artifact, &response, &target).decision,
        CompileDecision::Admitted
    );
    target
        .limits
        .insert(CompileResource::RuntimeOpticalParameterBytes, bytes - 1);
    assert_eq!(
        inspect(&artifact, &response, &target).decision,
        CompileDecision::Rejected
    );
}

/// A static-source capability alone does not admit a new runtime data ABI;
/// foreign layout/resource snapshots remain unknown and cannot pass a budget.
#[test]
fn runtime_span_requires_capability_and_rejects_mismatched_ownership() {
    let (artifact, mut response) = bound_artifact();
    let mut target = profile();
    assert_eq!(
        inspect(&artifact, &response, &target).decision,
        CompileDecision::Rejected
    );
    target
        .capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    response.record.textures.clear();
    let report = inspect(&artifact, &response, &target);
    assert_eq!(report.decision, CompileDecision::Rejected);
    assert_eq!(
        report.costs[&CompileResource::RuntimeOpticalParameterBytes],
        CompileObservation::Unknown(CompileUnknown::CompilationFailed)
    );
}

/// Plain materials have zero optical storage. Missing compilation evidence
/// remains unknown rather than an invented zero-byte runtime allocation.
#[test]
fn plain_surface_and_ir_only_report_have_distinct_runtime_storage_evidence() {
    let artifact = artifact();
    let response = artifact
        .compile_runtime_response(GenerationalHandle::new(11, 1), 1)
        .unwrap();
    let target = profile();
    let plain = inspect(&artifact, &response, &target);
    assert_eq!(
        plain.costs[&CompileResource::RuntimeOpticalParameterBytes],
        CompileObservation::Known(0)
    );
    assert!(!plain
        .required_capabilities
        .contains(&CompileCapability::RuntimeOpticalParameters));
    let p = layered(false, 0, false);
    let ir = report(&p, &target);
    assert_eq!(
        ir.costs[&CompileResource::RuntimeOpticalParameterBytes],
        CompileObservation::Unknown(CompileUnknown::NotProvided)
    );
}

/// A target-policy rejection is separate from compilation, and missing
/// terminal input remains a compiler error rather than a fabricated fallback.
#[test]
fn bound_report_wrapper_preserves_result_and_requires_caller_admission() {
    let (artifact, _) = bound_artifact();
    let mut target = profile();
    target
        .capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    target
        .limits
        .insert(CompileResource::RuntimeOpticalParameterBytes, 0);
    let resolver = |_, _| DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).ok();
    let (result, report) = artifact.compile_runtime_response_with_bound_directional_report(
        GenerationalHandle::new(11, 1),
        1,
        &resolver,
        &target,
    );
    assert!(
        result.is_ok(),
        "budget rejection must preserve the compiled artifact"
    );
    assert_eq!(report.decision, CompileDecision::Rejected);
    let (result, report) = artifact.compile_runtime_response_with_bound_directional_report(
        GenerationalHandle::new(11, 1),
        1,
        &|_, _| None,
        &target,
    );
    assert!(result.is_err());
    assert_eq!(report.decision, CompileDecision::Rejected);
}
