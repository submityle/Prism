//! Target decisions retain missing evidence and original compiler failures.

use super::*;
use prism_render_material::{BudgetResource, MaterialValidationError};

pub(super) fn evaluate(report: &mut CompileReport, request: &CompileReportRequest<'_>) {
    if request.profile.identity.trim().is_empty() {
        push(
            report,
            request,
            CompileReportDiagnosticCode::InvalidMetadata,
            CompileDecision::Rejected,
            "target profile identity is empty".to_owned(),
            &[],
        );
    }
    for capability in report.required_capabilities.clone() {
        if !request.profile.capabilities.contains(&capability) {
            let mut nodes: Vec<_> = report
                .nodes
                .iter()
                .filter(|node| collect::capability(&node.operation) == Some(capability))
                .map(|node| node.source.node)
                .collect();
            if nodes.is_empty() {
                nodes = root_nodes(report);
            }
            push(
                report,
                request,
                CompileReportDiagnosticCode::MissingCapability,
                CompileDecision::Rejected,
                format!("target lacks {capability:?}"),
                &nodes,
            );
        }
    }
    for schema in report.schemas.clone() {
        if !request.profile.schemas.contains(&schema) {
            let nodes: Vec<_> = report
                .nodes
                .iter()
                .filter(|node| node.schema == Some(schema))
                .map(|node| node.source.node)
                .collect();
            push(
                report,
                request,
                CompileReportDiagnosticCode::UnsupportedSchema,
                CompileDecision::Rejected,
                format!("target does not support terminal schema {}", schema.get()),
                &nodes,
            );
        }
    }
    evaluate_approximations(report, request);
    evaluate_budgets(report, request);
    report.diagnostics.sort_by(|a, b| {
        a.code
            .cmp(&b.code)
            .then_with(|| {
                a.nodes
                    .iter()
                    .map(|node| (node.canonical_index, node.node))
                    .cmp(b.nodes.iter().map(|node| (node.canonical_index, node.node)))
            })
            .then(a.reason.cmp(&b.reason))
    });
    report.diagnostics.dedup();
    report.decision = if report
        .diagnostics
        .iter()
        .any(|item| item.decision == CompileDecision::Rejected)
    {
        CompileDecision::Rejected
    } else if report
        .diagnostics
        .iter()
        .any(|item| item.decision == CompileDecision::Incomplete)
    {
        CompileDecision::Incomplete
    } else {
        CompileDecision::Admitted
    };
}

fn evaluate_approximations(report: &mut CompileReport, request: &CompileReportRequest<'_>) {
    let indices: BTreeMap<_, _> = report
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.source.node, index))
        .collect();
    for rule in &mut report.approximations {
        rule.nodes
            .sort_by_key(|node| (indices.get(node).copied(), *node));
        rule.nodes.dedup();
    }
    report.approximations.sort_by(|a, b| {
        a.rule
            .cmp(&b.rule)
            .then(a.nodes.cmp(&b.nodes))
            .then(a.reason.cmp(&b.reason))
            .then(a.error_evidence.cmp(&b.error_evidence))
    });
    report.approximations.dedup();
    for rule in report.approximations.clone() {
        if rule.rule.trim().is_empty()
            || rule.reason.trim().is_empty()
            || rule.nodes.iter().any(|node| !indices.contains_key(node))
        {
            push(
                report,
                request,
                CompileReportDiagnosticCode::InvalidMetadata,
                CompileDecision::Rejected,
                format!(
                    "approximation '{}' has an empty identity/reason or unknown affected node",
                    rule.rule
                ),
                &rule.nodes,
            );
        }
        let approved = request.profile.approved_approximations.contains(&rule.rule);
        push(
            report,
            request,
            if approved {
                CompileReportDiagnosticCode::Approximation
            } else {
                CompileReportDiagnosticCode::UnapprovedApproximation
            },
            if approved {
                CompileDecision::Admitted
            } else {
                CompileDecision::Rejected
            },
            format!(
                "{}: {}; error evidence: {}",
                rule.rule,
                rule.reason,
                rule.error_evidence
                    .as_deref()
                    .filter(|value| !value.trim().is_empty())
                    .unwrap_or("not measured")
            ),
            &rule.nodes,
        );
    }
    if let Some(fallback) = &report.fallback {
        if fallback.asset.trim().is_empty() || fallback.reason.trim().is_empty() {
            push(
                report,
                request,
                CompileReportDiagnosticCode::InvalidMetadata,
                CompileDecision::Rejected,
                "fallback requires an explicit asset identity and reason".to_owned(),
                &[],
            );
        }
    }
}

fn evaluate_budgets(report: &mut CompileReport, request: &CompileReportRequest<'_>) {
    use CompileResource::*;
    let budget = request.profile.optical_budget;
    let mut limits = request.profile.limits.clone();
    for (resource, limit) in [
        (OpticalNodes, budget.max_nodes),
        (OpticalEdges, budget.max_edges),
        (OpticalDepth, budget.max_depth),
        (OpticalParameterWords, budget.max_parameter_words),
        (OpticalReservedTextureBindings, budget.max_texture_bindings),
        (OpticalInstructionCost, budget.max_instruction_cost),
    ] {
        limits
            .entry(resource)
            .and_modify(|existing| *existing = (*existing).min(limit))
            .or_insert(limit);
    }
    for (resource, limit) in limits {
        // Aggregate budgets belong to the complete program. Point to its root
        // rather than inventing a per-node breakdown of opaque terminal cost.
        let root = root_nodes(report);
        let observation = report
            .costs
            .get(&resource)
            .cloned()
            .unwrap_or(CompileObservation::Unknown(CompileUnknown::NotProvided));
        let status = match observation {
            CompileObservation::Known(actual) | CompileObservation::Estimated(actual)
                if actual > limit =>
            {
                CompileBudgetStatus::Exceeded
            }
            CompileObservation::Known(_) | CompileObservation::Estimated(_) => {
                CompileBudgetStatus::WithinLimit
            }
            CompileObservation::Unknown(_) => CompileBudgetStatus::Unverified,
        };
        match status {
            CompileBudgetStatus::Exceeded => push(
                report,
                request,
                CompileReportDiagnosticCode::BudgetExceeded,
                CompileDecision::Rejected,
                format!("{resource:?}: {observation:?} exceeds target limit {limit}"),
                &root,
            ),
            CompileBudgetStatus::Unverified => push(
                report,
                request,
                CompileReportDiagnosticCode::BudgetUnverified,
                CompileDecision::Incomplete,
                format!("{resource:?}: {observation:?}; target limit {limit} is unverified"),
                &root,
            ),
            CompileBudgetStatus::WithinLimit => {}
        }
        report.budgets.push(CompileBudgetDecision {
            resource,
            limit,
            observation,
            status,
        });
    }
}

pub(super) fn root_nodes(report: &CompileReport) -> Vec<OpticalNodeId> {
    report
        .root
        .and_then(|root| report.nodes.get(root))
        .map(|node| node.source.node)
        .into_iter()
        .collect()
}

pub(super) fn push(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    code: CompileReportDiagnosticCode,
    decision: CompileDecision,
    reason: String,
    nodes: &[OpticalNodeId],
) {
    let mut nodes: Vec<_> = nodes
        .iter()
        .map(|id| CompileNodeReference {
            node: *id,
            canonical_index: report.nodes.iter().position(|node| node.source.node == *id),
            source: request.sources.get(id).cloned(),
        })
        .collect();
    nodes.sort_by_key(|node| (node.canonical_index, node.node));
    nodes.dedup();
    report.diagnostics.push(CompileReportDiagnostic {
        code,
        decision,
        reason,
        nodes,
    });
}

pub(super) fn optical_error(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    error: &OpticalError,
) {
    let nodes = match error {
        OpticalError::DuplicateNodeId(node)
        | OpticalError::MissingRoot(node)
        | OpticalError::Cycle { node }
        | OpticalError::TypeMismatch { node, .. }
        | OpticalError::SchemaMismatch { node, .. }
        | OpticalError::ParameterBlendRequiresSchema { node }
        | OpticalError::InvalidValue { node, .. } => vec![*node],
        OpticalError::MissingInput { node, target, .. } => vec![*node, *target],
        _ => Vec::new(),
    };
    if let OpticalError::BudgetExceeded {
        resource, actual, ..
    } = error
    {
        let (resource, observation) = match resource {
            BudgetResource::Nodes => (
                CompileResource::OpticalNodes,
                CompileObservation::Known(*actual),
            ),
            BudgetResource::Edges => (
                CompileResource::OpticalEdges,
                CompileObservation::Known(*actual),
            ),
            BudgetResource::Depth => (
                CompileResource::OpticalDepth,
                CompileObservation::Known(*actual),
            ),
            BudgetResource::ParameterWords => (
                CompileResource::OpticalParameterWords,
                CompileObservation::Estimated(*actual),
            ),
            BudgetResource::TextureBindings => (
                CompileResource::OpticalReservedTextureBindings,
                CompileObservation::Known(*actual),
            ),
            BudgetResource::InstructionCost => (
                CompileResource::OpticalInstructionCost,
                CompileObservation::Estimated(*actual),
            ),
        };
        report.costs.insert(resource, observation);
    }
    push(
        report,
        request,
        CompileReportDiagnosticCode::OpticalRejected,
        CompileDecision::Rejected,
        error.to_string(),
        &nodes,
    );
}

pub(super) fn codegen_error(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    error: &OpticalCodegenError,
) {
    let nodes = match error {
        OpticalCodegenError::MissingTerminal { node, .. }
        | OpticalCodegenError::ParameterBlendUnavailable { node }
        | OpticalCodegenError::UnsupportedOperation { node, .. } => vec![*node],
        OpticalCodegenError::MissingDependency { node, dependency } => vec![*node, *dependency],
        OpticalCodegenError::ExteriorMediumMismatch { interface, .. } => vec![*interface],
        OpticalCodegenError::InvalidTerminalPayload | OpticalCodegenError::SourceTooLarge => {
            Vec::new()
        }
    };
    push(
        report,
        request,
        CompileReportDiagnosticCode::CodegenRejected,
        CompileDecision::Rejected,
        error.to_string(),
        &nodes,
    );
}

pub(super) fn artifact_error(
    report: &mut CompileReport,
    request: &CompileReportRequest<'_>,
    error: &MaterialArtifactError,
) {
    match error {
        MaterialArtifactError::OpticalCodegen(error) => codegen_error(report, request, error),
        MaterialArtifactError::RuntimeValidation(MaterialValidationError::Optical(error)) => {
            optical_error(report, request, error)
        }
        _ => push(
            report,
            request,
            CompileReportDiagnosticCode::ArtifactRejected,
            CompileDecision::Rejected,
            error.to_string(),
            &[],
        ),
    }
}
