use super::*;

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
    assert_eq!(report.version, 3);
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
