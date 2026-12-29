//! Collect only quantities justified by public immutable compiler outputs.

use super::*;
use core::mem::size_of;
use prism_render_material::{GpuMaterialTexture, GpuSurfaceParameters, ShadingPlan};
use prism_render_shading::layered::{CompiledLayeredResponse, LayeredTransportCost};

pub(super) fn unknown_costs() -> BTreeMap<CompileResource, CompileObservation<u64>> {
    use CompileResource::*;
    let mut costs = BTreeMap::new();
    for resource in [
        OpticalNodes,
        OpticalEdges,
        OpticalDepth,
        OpticalParameterWords,
        OpticalParameterBytesEstimate,
        RuntimeOpticalParameterWords,
        RuntimeOpticalParameterBytes,
        RuntimeOpticalTerminals,
        LayerTextureRows,
        OpticalReservedTextureBindings,
        OpticalInstructionCost,
        DirectionalContexts,
        DirectionalEvaluations,
        DirectionalTerminalEvaluations,
        TerminalNodes,
        LayerNodes,
        TextureRows,
        TextureRowBytes,
        SurfaceParameterBytes,
        SourceTextureBytes,
        OpticalSourceBytes,
        OpticalCoverageSourceBytes,
    ] {
        costs.insert(
            resource,
            CompileObservation::Unknown(CompileUnknown::NotProvided),
        );
    }
    for resource in [
        MaximumActiveClosures,
        ExpandedInstructions,
        TextureQueries,
        VtQueries,
        TemporaryValues,
        LayeredTransportOperations,
        LayeredTransportNodes,
        LayeredTransportScopes,
        LayeredTerminalEvaluations,
        LayeredLeafBranches,
    ] {
        costs.insert(
            resource,
            CompileObservation::Unknown(CompileUnknown::NotDerivable),
        );
    }
    for resource in [
        PersistentGpuBytes,
        TransientGpuBytes,
        GpuTimeNanoseconds,
        Registers,
        SpillBytes,
    ] {
        costs.insert(
            resource,
            CompileObservation::Unknown(CompileUnknown::NotMeasured),
        );
    }
    costs
}

pub(super) fn collect_input(report: &mut CompileReport, request: &CompileReportRequest<'_>) {
    match request.input {
        CompileReportInput::Optical { program, source } => {
            collect_program(report, request, program);
            collect_source(report, request, source);
        }
        CompileReportInput::OpticalSources {
            program,
            response,
            coverage,
            layout,
        } => {
            collect_program(report, request, program);
            match layout {
                Ok(Some(layout)) => collect_layout(report, request, program, layout),
                Ok(None) => {}
                Err(error) => {
                    for resource in [
                        CompileResource::RuntimeOpticalParameterWords,
                        CompileResource::RuntimeOpticalParameterBytes,
                        CompileResource::RuntimeOpticalTerminals,
                    ] {
                        report.costs.insert(
                            resource,
                            CompileObservation::Unknown(CompileUnknown::CompilationFailed),
                        );
                    }
                    diagnostics::codegen_error(report, request, error);
                }
            }
            if let Some(response) = response {
                collect_source(report, request, response);
            }
            if let Some(coverage) = coverage {
                collect_coverage_source(report, request, coverage);
            }
        }
        CompileReportInput::Rejected(error) => {
            diagnostics::optical_error(report, request, error);
        }
        CompileReportInput::Artifact { artifact, response } => {
            collect_artifact(report, artifact);
            match response {
                Err(error) => diagnostics::artifact_error(report, request, error),
                Ok(response) => {
                    report.response_plan = Some(response.record.response_plan.clone());
                    collect_runtime_parameters(report, request, response);
                    let admitted_program = response
                        .procedural
                        .as_ref()
                        .and_then(|value| value.optical_program.as_ref());
                    let layer_stack_program = artifact
                        .layer_stack
                        .as_ref()
                        .and_then(|preview| preview.program.as_ref());
                    // An authored layer stack is the unique optical program
                    // source and is published verbatim; OpenPBR reduction
                    // diagnostics only describe the procedural graph path.
                    if layer_stack_program.is_none() {
                        if let Some(program) = admitted_program {
                            let evaluation =
                                crate::reduction::evaluate_material_reduction(artifact, program);
                            if let Some(diagnostic) = evaluation.diagnostic {
                                let nodes: Vec<_> = diagnostic.node.into_iter().collect();
                                diagnostics::push(
                                    report,
                                    request,
                                    if evaluation.retained {
                                        CompileReportDiagnosticCode::OpenPbrReductionRetained
                                    } else {
                                        CompileReportDiagnosticCode::OpenPbrReductionApplied
                                    },
                                    CompileDecision::Admitted,
                                    format!("{}: {}", diagnostic.code, diagnostic.reason),
                                    &nodes,
                                );
                            }
                        }
                    }
                    if let Some(program) = &response.optical_program {
                        collect_program(report, request, program);
                        collect_source(
                            report,
                            request,
                            Ok(response.optical_response_source.as_deref()),
                        );
                        report.costs.insert(
                            CompileResource::OpticalCoverageSourceBytes,
                            count(
                                response
                                    .optical_coverage_source
                                    .as_ref()
                                    .map_or(0, String::len),
                            ),
                        );
                    } else {
                        report.path = if response.record.response_plan == ShadingPlan::default() {
                            CompilePath::SurfaceFastPath
                        } else {
                            CompilePath::ExistingResponsePlan
                        };
                        report.required_capabilities.insert(match report.path {
                            CompilePath::SurfaceFastPath => CompileCapability::SurfaceFastPath,
                            _ => CompileCapability::ExistingResponsePlan,
                        });
                        absent_optical_costs(report);
                        if response.optical_response_source.is_some()
                            || response.optical_coverage_source.is_some()
                        {
                            inconsistent(
                                report,
                                request,
                                "optical source exists without an optical program",
                            );
                        }
                    }
                    check_snapshot(report, request, artifact, response);
                }
            }
        }
    }
}

fn collect_runtime_parameters(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    response: &MaterialRuntimeResponse,
) {
    use CompileResource::*;
    let resources = [
        RuntimeOpticalParameterWords,
        RuntimeOpticalParameterBytes,
        RuntimeOpticalTerminals,
        LayerTextureRows,
    ];
    let Some(data) = response.record.optical_parameters.as_ref() else {
        for resource in resources {
            report.costs.insert(resource, CompileObservation::Known(0));
        }
        return;
    };
    report
        .required_capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    if !response
        .optical_program
        .as_ref()
        .is_some_and(|p| data.layout().matches(p))
        || data.validate_textures(&response.record.textures).is_err()
    {
        for resource in resources {
            report.costs.insert(
                resource,
                CompileObservation::Unknown(CompileUnknown::CompilationFailed),
            );
        }
        inconsistent(
            report,
            request,
            "runtime optical layout or texture partition does not belong to the compiled response",
        );
        return;
    }
    let words = CompileObservation::Known(u64::from(data.layout().word_count()));
    report
        .costs
        .insert(RuntimeOpticalParameterBytes, multiply(&words, 4));
    report.costs.insert(RuntimeOpticalParameterWords, words);
    report
        .costs
        .insert(RuntimeOpticalTerminals, count(data.layout().slots().len()));
    report.costs.insert(
        LayerTextureRows,
        CompileObservation::Known(u64::from(data.texture_count() - data.base_texture_count())),
    );
}

fn check_snapshot(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    artifact: &MaterialArtifact,
    response: &MaterialRuntimeResponse,
) {
    let procedural_program = response
        .procedural
        .as_ref()
        .and_then(|value| value.optical_program.as_ref());
    let layer_stack_program = artifact
        .layer_stack
        .as_ref()
        .and_then(|preview| preview.program.as_ref());
    let declares_optical = artifact
        .procedural_graph
        .as_ref()
        .is_some_and(|graph| graph.optical_graph.is_some());
    let expected_program = match layer_stack_program {
        Some(program) => Some(program),
        None => match procedural_program {
            Some(program) => {
                let evaluation = crate::reduction::evaluate_material_reduction(artifact, program);
                evaluation.retained.then_some(program)
            }
            None => None,
        },
    };
    let conflicting_programs = layer_stack_program.is_some() && procedural_program.is_some();
    if response.record.optical_program != response.optical_program
        || expected_program != response.optical_program.as_ref()
        || declares_optical != procedural_program.is_some()
        || conflicting_programs
    {
        inconsistent(
            report,
            request,
            "artifact, normalized response and record disagree on the optical program",
        );
    }
    if artifact
        .layer_stack
        .as_ref()
        .is_some_and(|preview| preview.film_spectrum != artifact.film_spectrum)
    {
        inconsistent(
            report,
            request,
            "artifact and layer stack preview disagree on the film spectrum mode",
        );
    }
    if artifact.procedural_graph.is_some() != response.procedural.is_some()
        || artifact.texture_rows() != response.record.textures
        || artifact.plan != response.record.response_plan
        || artifact.surface.parameters != response.record.surface
        || artifact.render_class != response.record.render_class
        || artifact.render_domain != response.record.render_domain
    {
        inconsistent(
            report,
            request,
            "artifact and compiled record disagree on surface, plan, domain or texture rows",
        );
    }
    if artifact.procedural_source.is_some() != artifact.procedural_publication.is_some() {
        inconsistent(
            report,
            request,
            "procedural source and publication metadata must be present together",
        );
    }
}

fn inconsistent(report: &mut CompileReport, request: &CompileReportRequest<'_>, reason: &str) {
    diagnostics::push(
        report,
        request,
        CompileReportDiagnosticCode::InconsistentArtifact,
        CompileDecision::Rejected,
        reason.to_owned(),
        &[],
    );
}

fn collect_artifact(report: &mut CompileReport, artifact: &MaterialArtifact) {
    use CompileResource::*;
    let rows = count(artifact.texture_rows().len());
    report.costs.insert(
        TextureRowBytes,
        multiply(&rows, size_of::<GpuMaterialTexture>()),
    );
    report.costs.insert(TextureRows, rows);
    report.costs.insert(
        SurfaceParameterBytes,
        count(size_of::<GpuSurfaceParameters>()),
    );
    let source_bytes = artifact
        .textures
        .iter()
        .map(|texture| texture.source.byte_len())
        .chain(
            artifact
                .procedural_source
                .iter()
                .map(prism_render_material::MaterialVtSourceSnapshot::byte_len),
        )
        .try_fold(0_u64, u64::checked_add);
    report.costs.insert(
        SourceTextureBytes,
        source_bytes.map_or(
            CompileObservation::Unknown(CompileUnknown::Overflow),
            CompileObservation::Known,
        ),
    );
    if !artifact.textures.is_empty() || artifact.procedural_source.is_some() {
        report
            .required_capabilities
            .insert(CompileCapability::MaterialVt);
    }
}

fn collect_source(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    source: Result<Option<&str>, &OpticalCodegenError>,
) {
    match source {
        Ok(Some(source)) if !source.trim().is_empty() => {
            report
                .costs
                .insert(CompileResource::OpticalSourceBytes, count(source.len()));
        }
        Ok(_) => {
            let root = diagnostics::root_nodes(report);
            diagnostics::push(
                report,
                request,
                CompileReportDiagnosticCode::MissingOpticalSource,
                CompileDecision::Incomplete,
                "admitted optical IR has no generated static response body".to_owned(),
                &root,
            );
        }
        Err(error) => {
            report.costs.insert(
                CompileResource::OpticalSourceBytes,
                CompileObservation::Unknown(CompileUnknown::CompilationFailed),
            );
            diagnostics::codegen_error(report, request, error);
        }
    }
}

fn collect_coverage_source(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    source: Result<Option<&str>, &OpticalCodegenError>,
) {
    match source {
        Ok(source) => {
            report.costs.insert(
                CompileResource::OpticalCoverageSourceBytes,
                count(source.map_or(0, str::len)),
            );
        }
        Err(error) => {
            report.costs.insert(
                CompileResource::OpticalCoverageSourceBytes,
                CompileObservation::Unknown(CompileUnknown::CompilationFailed),
            );
            diagnostics::codegen_error(report, request, error);
        }
    }
}

fn collect_layout(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    program: &OpticalProgram,
    layout: &DirectionalParameterLayout,
) {
    use CompileResource::*;
    let resources = [
        RuntimeOpticalParameterWords,
        RuntimeOpticalParameterBytes,
        RuntimeOpticalTerminals,
    ];
    if !layout.matches(program) {
        for resource in resources {
            report.costs.insert(
                resource,
                CompileObservation::Unknown(CompileUnknown::CompilationFailed),
            );
        }
        inconsistent(
            report,
            request,
            "runtime optical layout does not belong to the reported program",
        );
        return;
    }
    report
        .required_capabilities
        .insert(CompileCapability::RuntimeOpticalParameters);
    let words = CompileObservation::Known(u64::from(layout.word_count()));
    report
        .costs
        .insert(RuntimeOpticalParameterBytes, multiply(&words, 4));
    report.costs.insert(RuntimeOpticalParameterWords, words);
    report
        .costs
        .insert(RuntimeOpticalTerminals, count(layout.slots().len()));
}

fn collect_program(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    program: &OpticalProgram,
) {
    report.path = CompilePath::StaticOpticalProgram;
    report.topology_hash = Some(program.hash());
    report.optical_cost = Some(program.cost());
    report
        .required_capabilities
        .insert(CompileCapability::StaticOpticalProgram);
    let indices: BTreeMap<_, _> = program
        .topological_order()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    report.root = indices.get(&program.root()).copied();
    let mut schemas = BTreeMap::new();
    let mut terminals = 0_u64;
    let mut layers = 0_u64;
    for node in program.nodes() {
        let schema = match &node.op {
            OpticalOp::SurfaceClosure { schema, .. } => {
                terminals += 1;
                report.schemas.insert(*schema);
                Some(*schema)
            }
            OpticalOp::ParameterBlend { a, .. } => schemas.get(a).copied().flatten(),
            _ => None,
        };
        schemas.insert(node.id, schema);
        if matches!(&node.op, OpticalOp::Layer { .. }) {
            layers += 1;
        }
        if let Some(capability) = capability(&node.op) {
            report.required_capabilities.insert(capability);
        }
        let inputs = dependencies(&node.op)
            .into_iter()
            .filter_map(|(input, id)| {
                indices.get(&id).map(|index| CompileReportEdge {
                    input,
                    node: *index,
                })
            })
            .collect();
        report.nodes.push(CompileReportNode {
            source: CompileNodeReference {
                node: node.id,
                canonical_index: indices.get(&node.id).copied(),
                source: request.sources.get(&node.id).cloned(),
            },
            operation: node.op.clone(),
            inputs,
            schema,
        });
    }
    insert_ir_costs(report, program.cost());
    report.costs.insert(
        CompileResource::TerminalNodes,
        CompileObservation::Known(terminals),
    );
    report.costs.insert(
        CompileResource::LayerNodes,
        CompileObservation::Known(layers),
    );
    use prism_render_material::directional_transport::{DirectionalTransportPlan, TransportOp};
    match DirectionalTransportPlan::compile(program, 64 * 1024) {
        Ok(plan) => {
            for (resource, count) in [
                (CompileResource::DirectionalContexts, plan.scopes.len()),
                (CompileResource::DirectionalEvaluations, plan.nodes.len()),
                (
                    CompileResource::DirectionalTerminalEvaluations,
                    plan.nodes
                        .iter()
                        .filter(|n| matches!(n.op, TransportOp::Terminal))
                        .count(),
                ),
            ] {
                report
                    .costs
                    .insert(resource, CompileObservation::Known(count as u64));
            }
        }
        Err(_) => {
            for resource in [
                CompileResource::DirectionalContexts,
                CompileResource::DirectionalEvaluations,
                CompileResource::DirectionalTerminalEvaluations,
            ] {
                report.costs.insert(
                    resource,
                    CompileObservation::Unknown(CompileUnknown::CompilationFailed),
                );
            }
        }
    }
    insert_layered_costs(report, program);
}

/// Structural cost of the compiled layered response for `program`.
///
/// The numbers come from [`CompiledLayeredResponse::transport_cost`], the same
/// accounting the runtime executes for the bound response, instead of being
/// re-derived from IR shape (where one sweep would have to mirror the
/// compiler's private active-op resolution). `None` means no layered structural
/// cost can be accounted for this input: the program never composes a response
/// (no reachable `Mix`, `Layer` or `Coverage` operation, for example the legacy
/// single-terminal fast path) or the layered compiler rejects it.
pub(crate) fn layered_transport_cost(program: &OpticalProgram) -> Option<LayeredTransportCost> {
    if !composes_layered_response(program) {
        return None;
    }
    // `compile` consumes the program and the caller still owns it.
    CompiledLayeredResponse::compile(program.clone())
        .ok()
        .map(|response| response.transport_cost())
}

/// Whether the root evaluates a composed response rather than one terminal.
///
/// `Mix`, `Layer` and `Coverage` are the only operations that bind response
/// edges, so they are also the only roots whose evaluation set differs from a
/// single terminal; a program rooted in one of them is a layered program.
fn composes_layered_response(program: &OpticalProgram) -> bool {
    let root = program
        .nodes()
        .iter()
        .find(|node| node.id == program.root())
        .map(|node| &node.op);
    matches!(
        root,
        Some(OpticalOp::Mix { .. } | OpticalOp::Layer { .. } | OpticalOp::Coverage { .. })
    )
}

/// Charges the layered structural resources from the compiled response.
///
/// A program that never composes a response performs no layered transport, so
/// its layered structure cost is exactly zero even though the compiled layered
/// response never ran. A program that does compose one but fails to compile
/// keeps `Unknown(NotDerivable)`: its layered work is real, only unaccounted
/// here, and the DAG alone does not prove the compiler's evaluation set.
fn insert_layered_costs(report: &mut CompileReport, program: &OpticalProgram) {
    let Some(cost) = layered_transport_cost(program) else {
        if !composes_layered_response(program) {
            insert_layered_zero(report);
        }
        return;
    };
    for (resource, value) in [
        (
            CompileResource::LayeredTransportOperations,
            cost.operations as u64,
        ),
        (
            CompileResource::LayeredTransportNodes,
            cost.transport_nodes as u64,
        ),
        (
            CompileResource::LayeredTransportScopes,
            cost.transport_scopes as u64,
        ),
        (
            CompileResource::LayeredTerminalEvaluations,
            cost.terminal_evaluations as u64,
        ),
        (CompileResource::LayeredLeafBranches, cost.leaf_branches),
    ] {
        report
            .costs
            .insert(resource, CompileObservation::Known(value));
    }
}

/// Charges zero layered transport for an input that carries no layered program.
fn insert_layered_zero(report: &mut CompileReport) {
    for resource in [
        CompileResource::LayeredTransportOperations,
        CompileResource::LayeredTransportNodes,
        CompileResource::LayeredTransportScopes,
        CompileResource::LayeredTerminalEvaluations,
        CompileResource::LayeredLeafBranches,
    ] {
        report.costs.insert(resource, CompileObservation::Known(0));
    }
}

fn absent_optical_costs(report: &mut CompileReport) {
    insert_ir_costs(report, OpticalCost::default());
    // Without an optical program there is no layered program either: those
    // structures cost exactly zero rather than being unverifiable.
    insert_layered_zero(report);
    for resource in [
        CompileResource::TerminalNodes,
        CompileResource::LayerNodes,
        CompileResource::DirectionalContexts,
        CompileResource::DirectionalEvaluations,
        CompileResource::DirectionalTerminalEvaluations,
        CompileResource::OpticalSourceBytes,
        CompileResource::OpticalCoverageSourceBytes,
    ] {
        report.costs.insert(resource, CompileObservation::Known(0));
    }
}

fn insert_ir_costs(report: &mut CompileReport, cost: OpticalCost) {
    use CompileResource::*;
    for (resource, value) in [
        (OpticalNodes, cost.nodes),
        (OpticalEdges, cost.edges),
        (OpticalDepth, cost.depth),
        (OpticalReservedTextureBindings, cost.texture_bindings),
    ] {
        report
            .costs
            .insert(resource, CompileObservation::Known(value));
    }
    report.costs.insert(
        OpticalParameterWords,
        CompileObservation::Estimated(cost.parameter_words),
    );
    report.costs.insert(
        OpticalInstructionCost,
        CompileObservation::Estimated(cost.instruction_cost),
    );
    report.costs.insert(
        OpticalParameterBytesEstimate,
        cost.parameter_words.checked_mul(4).map_or(
            CompileObservation::Unknown(CompileUnknown::Overflow),
            CompileObservation::Estimated,
        ),
    );
}

pub(super) fn capability(op: &OpticalOp) -> Option<CompileCapability> {
    match op {
        OpticalOp::ParameterBlend { .. } => Some(CompileCapability::ParameterBlend),
        OpticalOp::Mix { .. } => Some(CompileCapability::Mix),
        OpticalOp::Layer { .. } => Some(CompileCapability::OrderedLayer),
        OpticalOp::Coverage { .. } => Some(CompileCapability::Coverage),
        _ => None,
    }
}

fn dependencies(op: &OpticalOp) -> Vec<(&'static str, OpticalNodeId)> {
    match op {
        OpticalOp::ParameterBlend { a, b, weight } | OpticalOp::Mix { a, b, weight } => {
            vec![("a", *a), ("b", *b), ("weight", *weight)]
        }
        OpticalOp::Layer {
            top,
            bottom,
            interface,
            medium,
        } => vec![
            ("top", *top),
            ("bottom", *bottom),
            ("interface", *interface),
            ("medium", *medium),
        ],
        OpticalOp::Coverage { surface, mask } => vec![("surface", *surface), ("mask", *mask)],
        _ => Vec::new(),
    }
}

fn count(value: usize) -> CompileObservation<u64> {
    u64::try_from(value).map_or(
        CompileObservation::Unknown(CompileUnknown::Overflow),
        CompileObservation::Known,
    )
}

fn multiply(value: &CompileObservation<u64>, width: usize) -> CompileObservation<u64> {
    match value {
        CompileObservation::Known(value) => u64::try_from(width)
            .ok()
            .and_then(|width| value.checked_mul(width))
            .map_or(
                CompileObservation::Unknown(CompileUnknown::Overflow),
                CompileObservation::Known,
            ),
        other => other.clone(),
    }
}
