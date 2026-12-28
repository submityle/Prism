//! Integration tests for automatic layer-stack validation reports.

#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_architecture::reference_pt::{bsdf::Bsdf, layered_path::LayeredPathBudget, Vec3};
use prism_render_material::{
    directional_parameters::DirectionalParameterBlock, ClosureSchemaId, OpticalBudget,
    OpticalNodeId, OpticalProgram,
};
use prism_render_material_authoring::compile_report::{
    CompileCapability, CompileDecision, CompileReportDiagnosticCode, CompileReportProfile,
    CompileResource,
};
use prism_render_material_authoring::*;
use prism_render_shading::{
    layered::{LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal},
    SurfaceSample,
};

fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
}

fn layer(id: &str, eta_a: f32, eta_b: f32, absorption: [f32; 3], thickness: f32) -> LayerSpec {
    LayerSpec::new(id, surface(4, 1), eta_a, eta_b, absorption, thickness)
        .expect("valid layer spec")
}

fn stack_with_layers(name: &str, layers: Vec<LayerSpec>) -> LayerStack {
    let mut stack = LayerStack::new(name, "material", surface(4, 2)).expect("valid stack");
    for layer in layers {
        stack
            .add_bottom_layer(layer)
            .expect("valid layer insertion");
    }
    stack
}

fn set_roughness(stack: &mut LayerStack, id: &str, roughness: f32) {
    stack
        .set_parameter(
            id,
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(roughness),
        )
        .expect("valid roughness");
}

fn capable_profile() -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("validation/test", OpticalBudget::default());
    for capability in [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ] {
        profile.capabilities.insert(capability);
    }
    profile.schemas.insert(ClosureSchemaId::new(4));
    profile
}

fn transparent_terminal() -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_weight: 0.0,
            specular_weight: 0.0,
            metallic: 0.0,
            ..SurfaceSample::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

fn lambert_terminal(albedo: [f32; 3]) -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_color: albedo,
            base_weight: 1.0,
            metallic: 0.0,
            specular_weight: 0.0,
            diffuse_roughness: 0.0,
            ..SurfaceSample::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

struct Provider {
    top: LayeredTerminal,
    bottom: LayeredTerminal,
}

impl Provider {
    fn lambert(albedo: [f32; 3]) -> Self {
        Self {
            top: transparent_terminal(),
            bottom: lambert_terminal(albedo),
        }
    }
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        match hash {
            1 => Some(self.top),
            2 => Some(self.bottom),
            _ => None,
        }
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

struct EmptyProvider;

impl LayeredSurfaceProvider for EmptyProvider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        _: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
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

fn smooth_stack() -> LayerStack {
    stack_with_layers("smooth", vec![layer("coat", 1.0, 1.5, [0.0; 3], 0.05)])
}

fn white_options() -> LayerStackValidationOptions {
    let mut options = LayerStackValidationOptions::default();
    options.reference_substrate = Bsdf::Lambert { albedo: Vec3::ONE };
    options
}

#[test]
fn smooth_white_furnace_passes_energy_reciprocity_and_parity() {
    let stack = smooth_stack();
    let provider = Provider::lambert([1.0; 3]);
    let report = validate_layer_stack(
        &stack,
        &capable_profile(),
        Some(&provider),
        &white_options(),
    )
    .expect("validation succeeds");

    assert_eq!(report.status, LayerStackValidationStatus::Passed);
    assert_eq!(
        report.check("white_furnace").expect("white check").status,
        LayerStackCheckStatus::Pass
    );
    assert_eq!(
        report
            .check("reciprocity")
            .expect("reciprocity check")
            .status,
        LayerStackCheckStatus::Pass
    );
    assert_eq!(
        report.check("pt_comparison").expect("parity check").status,
        LayerStackCheckStatus::Pass
    );
    assert_eq!(
        report.check("ior_chain").expect("ior check").status,
        LayerStackCheckStatus::Pass
    );
    let rms = report.measurements.relative_rms.expect("relative rms");
    assert!(rms <= 0.05, "smooth relative rms {rms}");
    let max_abs = report
        .measurements
        .max_abs_error
        .expect("absolute max error");
    assert!(max_abs.is_finite() && max_abs >= 0.0, "max_abs {max_abs}");
    let pt = report.check("pt_comparison").expect("parity check");
    assert!(pt
        .measurements
        .iter()
        .any(|measurement| measurement.name == "max_abs_error"));
    let ratio = report.measurements.energy_ratio.expect("energy ratio");
    assert!(
        ratio.iter().all(|value| (value - 1.0).abs() <= 0.05),
        "energy ratio {ratio:?}"
    );
    let furnace = report
        .check("white_furnace")
        .expect("white check")
        .measurements
        .iter()
        .find(|measurement| measurement.name == "white_furnace_energy")
        .expect("furnace energy")
        .value;
    assert!(furnace <= 1.001, "white furnace energy {furnace}");
    assert!(report.to_json().contains("\"status\":\"passed\""));
    assert!(report.to_json().contains("\"max_abs_error\""));
}

#[test]
fn rough_stack_reports_residuals_and_threshold_verdict() {
    let mut stack = stack_with_layers("rough", vec![layer("coat", 1.0, 1.5, [0.0; 3], 0.05)]);
    set_roughness(&mut stack, "coat", 0.4);
    let provider = Provider::lambert([0.6; 3]);
    let report = validate_layer_stack(
        &stack,
        &capable_profile(),
        Some(&provider),
        &LayerStackValidationOptions::default(),
    )
    .expect("validation succeeds");

    assert!(matches!(
        report.status,
        LayerStackValidationStatus::Passed | LayerStackValidationStatus::PassedWithWarnings
    ));
    let pt = report.check("pt_comparison").expect("parity check");
    assert_ne!(pt.status, LayerStackCheckStatus::Fail);
    assert!(report.measurements.relative_rms.is_some());
    assert!(report.measurements.relative_max.is_some());
    assert!(report.measurements.max_abs_error.is_some());
    assert_eq!(report.measurements.reference_energy_source, "sample");
    assert_ne!(
        report
            .check("reciprocity")
            .expect("reciprocity check")
            .status,
        LayerStackCheckStatus::Fail
    );
    assert_ne!(
        report.check("white_furnace").expect("white check").status,
        LayerStackCheckStatus::Fail
    );
}

#[test]
fn absorbing_stack_reports_beer_decay_trend() {
    let stack = stack_with_layers(
        "absorbing",
        vec![layer("coat", 1.0, 1.5, [0.8, 0.4, 0.15], 0.5)],
    );
    let provider = Provider::lambert([0.6; 3]);
    let report = validate_layer_stack(
        &stack,
        &capable_profile(),
        Some(&provider),
        &LayerStackValidationOptions::default(),
    )
    .expect("validation succeeds");

    assert_eq!(
        report
            .check("beer_absorption_trend")
            .expect("beer check")
            .status,
        LayerStackCheckStatus::Pass
    );
    let ratio = report.measurements.beer_ratio.expect("beer ratio");
    assert!(
        ratio.iter().all(|value| *value < 1.0),
        "doubling absorbing thickness should reduce response: {ratio:?}"
    );
    assert!(report.measurements.beer_original_response.is_some());
    assert!(report.measurements.beer_doubled_response.is_some());
}

#[test]
fn tir_scenario_reports_closed_and_open_directions() {
    let stack = stack_with_layers(
        "tir",
        vec![
            layer("top", 1.5, 1.5, [0.0; 3], 0.02),
            layer("low", 1.5, 1.0, [0.0; 3], 0.05),
        ],
    );
    let provider = Provider::lambert([0.6; 3]);
    let mut options = LayerStackValidationOptions::default();
    options.exterior_ior = 1.5;
    options.tir = Some(TirValidationConfig::new(41.81));
    let report = validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options)
        .expect("validation succeeds");

    let tir = report.check("tir").expect("tir check");
    assert_ne!(tir.status, LayerStackCheckStatus::Fail);
    assert!(report.measurements.tir_closed_max.is_some());
    assert!(report.measurements.tir_open_min.is_some());
    assert_eq!(
        report.check("ior_chain").expect("ior check").status,
        LayerStackCheckStatus::Pass
    );
}

#[test]
fn ior_mismatch_is_reported_without_interrupting_other_checks() {
    let stack = stack_with_layers(
        "ior_mismatch",
        vec![layer("coat", 1.1, 1.5, [0.0; 3], 0.05)],
    );
    let provider = Provider::lambert([0.6; 3]);
    let report = validate_layer_stack(
        &stack,
        &capable_profile(),
        Some(&provider),
        &LayerStackValidationOptions::default(),
    )
    .expect("validation succeeds");

    assert_eq!(report.status, LayerStackValidationStatus::Failed);
    assert_eq!(
        report.check("ior_chain").expect("ior check").status,
        LayerStackCheckStatus::Fail
    );
    assert_ne!(
        report.check("pt_comparison").expect("parity check").status,
        LayerStackCheckStatus::Skipped
    );
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.code == "ior_mismatch"));
}

#[test]
fn compile_rejected_stack_reports_blocking_diagnostics_without_panic() {
    let stack = smooth_stack();
    let mut profile = CompileReportProfile::new("validation/no-runtime", OpticalBudget::default());
    profile
        .capabilities
        .insert(CompileCapability::StaticOpticalProgram);
    profile.capabilities.insert(CompileCapability::OrderedLayer);
    profile.schemas.insert(ClosureSchemaId::new(4));
    let report = validate_layer_stack(
        &stack,
        &profile,
        None,
        &LayerStackValidationOptions::default(),
    )
    .expect("compile rejection is reported structurally");

    assert_eq!(report.status, LayerStackValidationStatus::Failed);
    assert_eq!(report.preview.report.decision, CompileDecision::Rejected);
    assert!(!report.blocking_diagnostics.is_empty());
    assert!(report
        .blocking_diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == CompileReportDiagnosticCode::MissingCapability));
    assert_eq!(
        report
            .check("compile_preview")
            .expect("compile check")
            .status,
        LayerStackCheckStatus::Fail
    );
    assert_eq!(
        report
            .check("realtime_finite")
            .expect("realtime check")
            .status,
        LayerStackCheckStatus::Skipped
    );
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.code == "compile_rejected"));
}

#[test]
fn compile_budget_exceeded_reports_budget_diagnostic() {
    let stack = smooth_stack();
    let mut profile = capable_profile();
    profile
        .limits
        .insert(CompileResource::OpticalSourceBytes, 0);
    let report = validate_layer_stack(
        &stack,
        &profile,
        None,
        &LayerStackValidationOptions::default(),
    )
    .expect("budget rejection is reported structurally");

    assert_eq!(report.status, LayerStackValidationStatus::Failed);
    assert_eq!(report.preview.report.decision, CompileDecision::Rejected);
    assert!(report
        .blocking_diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == CompileReportDiagnosticCode::BudgetExceeded));
    assert_eq!(
        report
            .check("compile_budgets")
            .expect("budget check")
            .status,
        LayerStackCheckStatus::Fail
    );
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.code == "compile_budget_exceeded"));
}

#[test]
fn invalid_options_and_exhausted_budget_are_structured() {
    let stack = smooth_stack();
    let provider = Provider::lambert([0.6; 3]);
    let mut options = LayerStackValidationOptions::default();

    options.exterior_ior = 0.0;
    assert!(matches!(
        validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options),
        Err(LayerStackValidationError::InvalidExteriorIor(0.0))
    ));

    let mut options = LayerStackValidationOptions::default();
    options.reference_budget = LayeredPathBudget {
        max_events: 4096,
        roulette_start: 4096,
        evaluation_walks: 0,
        max_draws: 4_000_000,
    };
    assert!(matches!(
        validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options),
        Err(LayerStackValidationError::InvalidBudget(_))
    ));

    let mut options = LayerStackValidationOptions::default();
    options.grid.views.clear();
    assert!(matches!(
        validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options),
        Err(LayerStackValidationError::InvalidGrid(_))
    ));

    let mut options = LayerStackValidationOptions::default();
    options.reference_substrate = Bsdf::Dielectric {
        ior: 1.5,
        reflectance: Vec3::ONE,
        transmittance: Vec3::ONE,
    };
    assert!(matches!(
        validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options),
        Err(LayerStackValidationError::InvalidReferenceSubstrate(_))
    ));

    let mut options = LayerStackValidationOptions::default();
    options.reference_budget = LayeredPathBudget {
        max_events: 1,
        roulette_start: 1,
        evaluation_walks: 1,
        max_draws: 1,
    };
    let report = validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options)
        .expect("budget exhaustion is reported structurally");
    assert_eq!(report.status, LayerStackValidationStatus::Failed);
    assert_eq!(
        report.check("pt_comparison").expect("parity check").status,
        LayerStackCheckStatus::Fail
    );
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.code == "budget_exhausted"));
}

#[test]
fn missing_provider_and_invalid_terminal_are_reported() {
    let stack = smooth_stack();
    let missing = validate_layer_stack(
        &stack,
        &capable_profile(),
        None,
        &LayerStackValidationOptions::default(),
    )
    .expect("missing provider is reported structurally");
    assert_eq!(missing.status, LayerStackValidationStatus::Incomplete);
    assert!(missing
        .issues
        .iter()
        .any(|issue| issue.code == "missing_provider"));
    let realtime = missing.check("realtime_finite").expect("realtime check");
    assert_eq!(realtime.status, LayerStackCheckStatus::Skipped);
    assert!(realtime.required);
    assert_eq!(
        missing.check("pt_comparison").expect("parity check").status,
        LayerStackCheckStatus::Skipped
    );

    let invalid = validate_layer_stack(
        &stack,
        &capable_profile(),
        Some(&EmptyProvider),
        &LayerStackValidationOptions::default(),
    )
    .expect("invalid terminal is reported structurally");
    assert_eq!(invalid.status, LayerStackValidationStatus::Failed);
    let realtime = invalid.check("realtime_finite").expect("realtime check");
    assert_eq!(realtime.status, LayerStackCheckStatus::Fail);
    assert!(!realtime.details.is_empty());
    assert!(invalid
        .issues
        .iter()
        .any(|issue| issue.code == "realtime_response"));
}

#[test]
fn validation_report_is_deterministic_and_serializable() {
    let stack = smooth_stack();
    let provider = Provider::lambert([0.6; 3]);
    let options = LayerStackValidationOptions::default();
    let first = validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options)
        .expect("validation succeeds");
    let second = validate_layer_stack(&stack, &capable_profile(), Some(&provider), &options)
        .expect("validation succeeds");

    assert_eq!(first, second);
    assert_eq!(first.to_json(), second.to_json());
    assert_eq!(first.version, LAYER_STACK_VALIDATION_REPORT_VERSION);
    assert_eq!(
        first.checks.len(),
        12,
        "the exterior medium report adds one check"
    );
    let value: serde_json::Value =
        serde_json::from_str(&first.to_json()).expect("valid JSON report");
    assert_eq!(value["version"], 1);
    assert_eq!(value["checks"].as_array().expect("checks array").len(), 12);
    assert!(first.to_string().contains("layer stack validation v1"));
}
