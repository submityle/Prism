//! Automatic validation reports for authored layer stacks.
//!
//! The validator combines the deterministic compile preview with bounded
//! directional measurements: realtime response finiteness, a white-furnace
//! energy budget, Beer attenuation, reciprocity, grazing stability, TIR
//! closure, and a seeded comparison against the independent layered path
//! tracer. All work uses the budgets in [`LayerStackValidationOptions`]; the
//! validator never fabricates a surface response and never loops without a
//! bound.

use core::f32::consts::PI;
use std::fmt::{Display, Formatter};
use std::time::{Duration, Instant};

use prism_render_architecture::reference_pt::{
    bsdf::Bsdf,
    layered_path::{
        LayeredPath, LayeredPathBudget, LayeredPathError, PathLayer, ReflectiveSubstrate,
    },
    sampler::Rng,
    Vec3,
};
use prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES;
use prism_render_shading::{
    layered::{CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider},
    DirectLightSample, LobeSampleBudget, ShadingFrame, ShadingQuality,
};

use crate::compile_report::{
    CompileBudgetStatus, CompileDecision, CompileReportDiagnostic, CompileReportProfile,
};
use crate::{
    ExteriorMedium, LayerParameter, LayerParameterValue, LayerStack, LayerStackPreview,
    LayerStackSourceDiagnostic,
};

/// Version of the structured validation report.
pub const LAYER_STACK_VALIDATION_REPORT_VERSION: u16 = 1;

const DEFAULT_GRID_THETAS: [f32; 8] = [0.0, 18.0, 36.0, 54.0, 68.0, 78.0, 84.0, 87.0];
const DEFAULT_GRID_PHIS: [f32; 8] = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0];
const DEFAULT_REFERENCE_WALKS: u32 = 256;
const DEFAULT_REFERENCE_BATCHES: u32 = 4;
const DEFAULT_REFERENCE_ENERGY_SAMPLES: u32 = 64;
const DEFAULT_GRAZING_THETA_DEGREES: f32 = 89.0;
const BOUNDED_GRID_THETAS: [f32; 4] = [0.0, 36.0, 68.0, 84.0];
const BOUNDED_GRID_PHIS: [f32; 4] = [0.0, 90.0, 180.0, 270.0];
const BOUNDED_REFERENCE_BATCHES: u32 = 4;
const BOUNDED_REFERENCE_ENERGY_SAMPLES: u32 = 64;
const BOUNDED_MAX_EVENTS: u32 = 1024;
const BOUNDED_ROULETTE_START: u32 = 1024;
const BOUNDED_EVALUATION_WALKS: u32 = 128;
const BOUNDED_MAX_DRAWS: u64 = 1_000_000;
const TIME_BUDGET_REASON: &str = "validation time budget exhausted";

/// Direction on the hemisphere, expressed as polar and azimuth angles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValidationDirection {
    /// Polar angle from the surface normal in degrees.
    pub theta_degrees: f32,
    /// Azimuth angle around the normal in degrees.
    pub phi_degrees: f32,
}

impl ValidationDirection {
    /// Unit direction for this polar/azimuth pair.
    pub fn direction(self) -> [f32; 3] {
        direction_from_angles(self.theta_degrees, self.phi_degrees)
    }
}

/// A deterministic grid of view and light directions.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationDirectionGrid {
    /// Directions used as outgoing/view directions.
    pub views: Vec<ValidationDirection>,
    /// Directions used as incoming/light directions.
    pub lights: Vec<ValidationDirection>,
}

impl Default for ValidationDirectionGrid {
    fn default() -> Self {
        let directions = DEFAULT_GRID_THETAS
            .iter()
            .zip(DEFAULT_GRID_PHIS.iter())
            .map(|(theta, phi)| ValidationDirection {
                theta_degrees: *theta,
                phi_degrees: *phi,
            })
            .collect::<Vec<_>>();
        Self {
            views: directions.clone(),
            lights: directions,
        }
    }
}

/// Thresholds and tolerances used by the validation checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerStackValidationThresholds {
    /// Relative IOR mismatch tolerated before a warning is raised.
    pub ior_consistency_relative: f32,
    /// Multiplier applied to the tolerance before an IOR mismatch fails.
    pub ior_consistency_fail_factor: f32,
    /// Smallest response value accepted as non-negative.
    pub nonnegative_epsilon: f32,
    /// Upper bound for a finite grazing-angle response.
    pub grazing_max_value: f32,
    /// Allowed excess above unit hemispherical energy for a lossless stack.
    pub white_furnace_energy_excess: f32,
    /// Relative increase tolerated when thickness doubles for Beer attenuation.
    pub beer_trend_tolerance: f32,
    /// Minimum relative decrease that counts as measurable Beer attenuation.
    pub beer_min_decay: f32,
    /// Maximum reciprocity asymmetry for a fully smooth stack.
    pub reciprocity_smooth_max: f32,
    /// Maximum reciprocity asymmetry for a stack with rough interfaces.
    pub reciprocity_rough_max: f32,
    /// Relative RMS threshold for smooth realtime/reference parity.
    pub smooth_relative_rms: f32,
    /// Relative maximum-error threshold for smooth realtime/reference parity.
    pub smooth_relative_max: f32,
    /// Allowed deviation of the energy ratio from one for smooth parity.
    pub smooth_energy_ratio_tolerance: f32,
    /// Relative RMS above which rough parity becomes a warning.
    pub rough_relative_rms: f32,
    /// Relative maximum error above which rough parity becomes a warning.
    pub rough_relative_max: f32,
    /// Multiplier on the reference energy in the rough energy bound.
    pub rough_energy_safety_factor: f32,
    /// Multiplier on the reference standard error in the rough energy bound.
    pub rough_energy_noise_factor: f32,
    /// Additive allowance in the rough energy bound.
    pub rough_energy_additive: f32,
    /// Maximum response allowed above a configured TIR critical angle.
    pub tir_closed_max: f32,
    /// Minimum response expected below a configured TIR critical angle.
    pub tir_open_min: f32,
}

impl Default for LayerStackValidationThresholds {
    fn default() -> Self {
        Self {
            ior_consistency_relative: 1e-4,
            ior_consistency_fail_factor: 10.0,
            nonnegative_epsilon: 1e-6,
            grazing_max_value: 1e4,
            white_furnace_energy_excess: 1e-3,
            beer_trend_tolerance: 1e-4,
            beer_min_decay: 1e-4,
            reciprocity_smooth_max: 1e-4,
            reciprocity_rough_max: 2e-3,
            smooth_relative_rms: 0.05,
            smooth_relative_max: 0.12,
            smooth_energy_ratio_tolerance: 0.05,
            rough_relative_rms: 0.5,
            rough_relative_max: 2.0,
            rough_energy_safety_factor: 1.25,
            rough_energy_noise_factor: 4.0,
            rough_energy_additive: 0.02,
            tir_closed_max: 1e-5,
            tir_open_min: 1e-3,
        }
    }
}

/// Optional total-internal-reflection scenario for the validation grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TirValidationConfig {
    /// Critical angle in degrees for the configured stack.
    pub critical_angle_degrees: f32,
    /// Maximum response allowed when either direction is above the critical angle.
    pub closed_max: f32,
    /// Minimum response expected when both directions are below the critical angle.
    pub open_min: f32,
}

impl TirValidationConfig {
    /// Create a TIR scenario with the default closure and openness thresholds.
    pub fn new(critical_angle_degrees: f32) -> Self {
        Self {
            critical_angle_degrees,
            closed_max: 1e-5,
            open_min: 1e-3,
        }
    }
}

/// Options controlling validation work and thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackValidationOptions {
    /// Index of refraction of the medium above the stack.
    ///
    /// This is the fallback for stacks that do not declare an exterior medium.
    /// When [`LayerStack::exterior_medium`] is `Some`, the authored exterior
    /// IOR replaces this value for the reference path, the IOR-chain check, the
    /// delta-reflection probe and the reported `exterior_ior`.
    pub exterior_ior: f32,
    /// Reflective substrate used by the independent reference path.
    pub reference_substrate: Bsdf,
    /// Budget applied to every reference path instance.
    pub reference_budget: LayeredPathBudget,
    /// View/light grid used for directional measurements.
    pub grid: ValidationDirectionGrid,
    /// Number of independent batches used for reference means and standard errors.
    pub reference_batches: u32,
    /// Number of path samples per batch for rough continuous-energy estimates.
    pub reference_energy_samples: u32,
    /// Base seed for deterministic reference sampling.
    pub seed: u64,
    /// Thresholds for every check.
    pub thresholds: LayerStackValidationThresholds,
    /// Lobe budget used by the realtime response evaluator.
    pub lobe_budget: LobeSampleBudget,
    /// Polar angle used for the grazing stability probes.
    pub grazing_theta_degrees: f32,
    /// Optional TIR scenario.
    pub tir: Option<TirValidationConfig>,
    /// Optional wall-clock ceiling for one validation call, checked between
    /// phases. The sample, walk and draw budgets are always the primary
    /// bounds; when this ceiling is reached before a phase starts, the
    /// remaining directional checks are reported as skipped with a
    /// `time_budget_exhausted` issue and the report status becomes
    /// `Incomplete` (unless another check failed). `None` disables the
    /// wall-clock ceiling, which makes repeated runs bit-for-bit identical.
    pub time_budget: Option<Duration>,
}

impl Default for LayerStackValidationOptions {
    fn default() -> Self {
        Self {
            exterior_ior: 1.0,
            reference_substrate: Bsdf::Lambert {
                albedo: Vec3::splat(0.6),
            },
            reference_budget: LayeredPathBudget {
                max_events: 4096,
                roulette_start: 4096,
                evaluation_walks: DEFAULT_REFERENCE_WALKS,
                max_draws: 4_000_000,
            },
            grid: ValidationDirectionGrid::default(),
            reference_batches: DEFAULT_REFERENCE_BATCHES,
            reference_energy_samples: DEFAULT_REFERENCE_ENERGY_SAMPLES,
            seed: 0x5EED_0000,
            thresholds: LayerStackValidationThresholds::default(),
            lobe_budget: ShadingQuality::High.budget(),
            grazing_theta_degrees: DEFAULT_GRAZING_THETA_DEGREES,
            tir: None,
            time_budget: None,
        }
    }
}

impl LayerStackValidationOptions {
    /// Deterministic bounded preset intended for interactive editors and
    /// workbench validation.
    ///
    /// It reduces the directional grid to four polar/azimuth pairs, uses four
    /// reference batches with 64 energy samples per batch, and caps the
    /// reference path at 1024 events, 128 evaluation walks and 1_000_000
    /// draws. Every bound is explicit and deterministic: with no time budget
    /// the same stack, profile and provider always produce the same report.
    pub fn bounded() -> Self {
        let views = BOUNDED_GRID_THETAS
            .iter()
            .zip(BOUNDED_GRID_PHIS)
            .map(|(theta_degrees, phi_degrees)| ValidationDirection {
                theta_degrees: *theta_degrees,
                phi_degrees,
            })
            .collect::<Vec<_>>();
        let lights = views.clone();
        Self {
            reference_budget: LayeredPathBudget {
                max_events: BOUNDED_MAX_EVENTS,
                roulette_start: BOUNDED_ROULETTE_START,
                evaluation_walks: BOUNDED_EVALUATION_WALKS,
                max_draws: BOUNDED_MAX_DRAWS,
            },
            grid: ValidationDirectionGrid { views, lights },
            reference_batches: BOUNDED_REFERENCE_BATCHES,
            reference_energy_samples: BOUNDED_REFERENCE_ENERGY_SAMPLES,
            ..Self::default()
        }
    }

    /// Bounded preset with an explicit wall-clock ceiling for one validation
    /// call. Determinism across runs is only guaranteed while the ceiling is
    /// not reached.
    pub fn bounded_within(time_budget: Duration) -> Self {
        Self {
            time_budget: Some(time_budget),
            ..Self::bounded()
        }
    }
}

/// Structured error returned when validation inputs cannot be used.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackValidationError {
    /// The exterior index of refraction is not finite and positive.
    InvalidExteriorIor(f32),
    /// The directional grid is empty or contains an invalid direction.
    InvalidGrid(&'static str),
    /// The reference path budget is invalid.
    InvalidBudget(&'static str),
    /// Another option or threshold is invalid.
    InvalidOptions(&'static str),
    /// The reflective reference substrate could not be constructed.
    InvalidReferenceSubstrate(LayeredPathError),
    /// The reference path could not be constructed for the stack.
    ReferencePath(LayeredPathError),
}

impl Display for LayerStackValidationError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExteriorIor(value) => {
                write!(f, "invalid exterior IOR {value}")
            }
            Self::InvalidGrid(reason) => write!(f, "invalid validation grid: {reason}"),
            Self::InvalidBudget(reason) => write!(f, "invalid reference budget: {reason}"),
            Self::InvalidOptions(reason) => write!(f, "invalid validation options: {reason}"),
            Self::InvalidReferenceSubstrate(error) => {
                write!(f, "invalid reference substrate: {error}")
            }
            Self::ReferencePath(error) => write!(f, "invalid reference path: {error}"),
        }
    }
}

impl std::error::Error for LayerStackValidationError {}

/// Status of a single validation check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerStackCheckStatus {
    /// The check passed.
    Pass,
    /// The check passed with a non-blocking concern.
    Warn,
    /// The check failed.
    Fail,
    /// The check could not be performed.
    Skipped,
}

impl LayerStackCheckStatus {
    /// Stable lowercase name used in text and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Fail => "fail",
            Self::Skipped => "skipped",
        }
    }
}

/// Overall validation status.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerStackValidationStatus {
    /// Every required check passed.
    Passed,
    /// Required checks passed but at least one warning or optional skip was reported.
    PassedWithWarnings,
    /// No check failed, but a required check was skipped or incomplete.
    Incomplete,
    /// At least one check failed.
    Failed,
}

impl LayerStackValidationStatus {
    /// Stable lowercase name used in text and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::PassedWithWarnings => "passed_with_warnings",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
        }
    }

    /// Returns `true` when this status must block publication.
    ///
    /// Only a complete run without a failed required check authorizes
    /// publication: `Incomplete` means required evidence is missing (skipped
    /// check, exhausted work budget, absent provider) and `Failed` means a
    /// required check failed. `PassedWithWarnings` does not block, so a caller
    /// can decide to publish with the warnings recorded as issues.
    #[must_use]
    pub const fn blocks_publish(self) -> bool {
        matches!(self, Self::Incomplete | Self::Failed)
    }
}

/// A numeric measurement attached to a check.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackValidationMeasurement {
    /// Stable measurement name.
    pub name: &'static str,
    /// Measured value.
    pub value: f64,
    /// Optional threshold the value was compared against.
    pub threshold: Option<f64>,
    /// Unit label, empty for dimensionless values.
    pub unit: &'static str,
}

/// One validation check with its numeric measurements and detail lines.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackValidationCheck {
    /// Stable check identifier.
    pub id: &'static str,
    /// Result of the check.
    pub status: LayerStackCheckStatus,
    /// Whether skipping this check makes the overall result incomplete.
    pub required: bool,
    /// Human-readable summary.
    pub summary: String,
    /// Numeric measurements.
    pub measurements: Vec<LayerStackValidationMeasurement>,
    /// Additional deterministic details.
    pub details: Vec<String>,
}

/// A failure issue explaining a non-passing report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerStackValidationIssue {
    /// Stable issue code.
    pub code: &'static str,
    /// Human-readable message.
    pub message: String,
}

/// Source body sizes charged by the compile preview.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerStackValidationSourceBytes {
    /// Generated directional response body length, when available.
    pub response_body: Option<usize>,
    /// Generated directional coverage body length, when available.
    pub coverage_body: Option<usize>,
    /// Fixed response body budget.
    pub response_limit: usize,
    /// Fixed coverage body budget.
    pub coverage_limit: usize,
}

/// One view/light pair of realtime and reference BRDF measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackDirectionalMeasurement {
    /// Index into the view grid.
    pub view_index: usize,
    /// Index into the light grid.
    pub light_index: usize,
    /// View direction.
    pub view: ValidationDirection,
    /// Light direction.
    pub light: ValidationDirection,
    /// Realtime BRDF, when the response evaluated successfully.
    pub realtime_brdf: Option<[f32; 3]>,
    /// Independent reference BRDF, when the reference evaluated successfully.
    pub reference_brdf: Option<[f32; 3]>,
    /// Standard error of the reference mean.
    pub reference_se: Option<[f32; 3]>,
    /// Whether the realtime value is finite.
    pub finite: bool,
    /// Whether the realtime value is non-negative within epsilon.
    pub nonnegative: bool,
}

/// Per-view continuous energy and analytic delta reflection.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackViewEnergy {
    /// Index into the view grid.
    pub view_index: usize,
    /// View direction.
    pub view: ValidationDirection,
    /// Realtime continuous hemispherical energy for this view.
    pub realtime_continuous_energy: [f32; 3],
    /// Reference continuous hemispherical energy for this view, when complete.
    pub reference_continuous_energy: Option<[f32; 3]>,
    /// Standard error of the reference continuous energy.
    pub reference_se: Option<[f32; 3]>,
    /// Analytic smooth-interface delta reflection, when the top interface is smooth.
    pub delta_reflection: Option<[f32; 3]>,
}

/// Directional and aggregate measurements produced by validation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerStackValidationMeasurements {
    /// Number of view directions.
    pub view_count: usize,
    /// Number of light directions.
    pub light_count: usize,
    /// Per-pair directional measurements.
    pub samples: Vec<LayerStackDirectionalMeasurement>,
    /// Per-view continuous energy measurements.
    pub view_energies: Vec<LayerStackViewEnergy>,
    /// Aggregate realtime continuous energy.
    pub realtime_energy: Option<[f32; 3]>,
    /// Aggregate reference energy used for the energy ratio.
    pub reference_energy: Option<[f32; 3]>,
    /// Standard error of the aggregate reference energy.
    pub reference_energy_se: Option<[f32; 3]>,
    /// Source of the aggregate reference energy (`grid` or `sample`).
    pub reference_energy_source: &'static str,
    /// Realtime divided by reference energy per channel.
    pub energy_ratio: Option<[f32; 3]>,
    /// Relative RMS error across compared directional samples.
    pub relative_rms: Option<f32>,
    /// Maximum relative error across compared directional samples.
    pub relative_max: Option<f32>,
    /// Maximum absolute error across compared directional channels.
    pub max_abs_error: Option<f32>,
    /// RMS of reference standard errors normalized by the reference value.
    pub reference_se_rms: Option<f32>,
    /// Maximum reciprocity asymmetry on a symmetric grid.
    pub reciprocity_max_asymmetry: Option<f32>,
    /// Maximum finite value observed by the grazing probes.
    pub grazing_max_value: Option<f32>,
    /// Maximum response observed above the configured TIR critical angle.
    pub tir_closed_max: Option<f32>,
    /// Minimum response observed below the configured TIR critical angle.
    pub tir_open_min: Option<f32>,
    /// Normal-incidence response before doubling absorbing thickness.
    pub beer_original_response: Option<[f32; 3]>,
    /// Normal-incidence response after doubling absorbing thickness.
    pub beer_doubled_response: Option<[f32; 3]>,
    /// Per-channel ratio of doubled to original response.
    pub beer_ratio: Option<[f32; 3]>,
}

/// Complete deterministic validation report for a layer stack.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackValidationReport {
    /// Report format version.
    pub version: u16,
    /// Overall validation status.
    pub status: LayerStackValidationStatus,
    /// First failure issue, when any.
    pub error: Option<LayerStackValidationIssue>,
    /// All issues in deterministic order.
    pub issues: Vec<LayerStackValidationIssue>,
    /// Stack name.
    pub stack_name: String,
    /// Stack graph name.
    pub graph: String,
    /// Number of layers.
    pub layer_count: usize,
    /// Exterior index of refraction.
    pub exterior_ior: f32,
    /// Reflective reference substrate.
    pub reference_substrate: Bsdf,
    /// Compile preview for the stack and profile.
    pub preview: LayerStackPreview,
    /// Blocking compile diagnostics.
    pub blocking_diagnostics: Vec<CompileReportDiagnostic>,
    /// Incomplete compile diagnostics.
    pub incomplete_diagnostics: Vec<CompileReportDiagnostic>,
    /// Structured source blocker, when source generation was blocked.
    pub source_diagnostic: Option<LayerStackSourceDiagnostic>,
    /// Source body sizes charged by the preview.
    pub source_bytes: LayerStackValidationSourceBytes,
    /// Directional and aggregate measurements.
    pub measurements: LayerStackValidationMeasurements,
    /// Individual validation checks in deterministic order.
    pub checks: Vec<LayerStackValidationCheck>,
}

impl LayerStackValidationReport {
    /// Find a check by its stable identifier.
    pub fn check(&self, id: &str) -> Option<&LayerStackValidationCheck> {
        self.checks.iter().find(|check| check.id == id)
    }

    /// Serialize the report as compact deterministic JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.to_json_value()).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Serialize the report as pretty deterministic JSON.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(&self.to_json_value()).unwrap_or_else(|_| "{}".to_owned())
    }

    fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "version": self.version,
            "status": self.status.as_str(),
            "error": self.error.as_ref().map(json_issue),
            "issues": self.issues.iter().map(json_issue).collect::<Vec<_>>(),
            "stack": {
                "name": self.stack_name,
                "graph": self.graph,
                "layer_count": self.layer_count,
                "exterior_ior": finite_f32(self.exterior_ior),
                "reference_substrate": format!("{:?}", self.reference_substrate),
            },
            "preview": {
                "decision": format!("{:?}", self.preview.report.decision),
                "strategy": format!("{:?}", self.preview.strategy),
                "target_admitted": self.preview.target_admitted(),
                "blocking_diagnostics": self.blocking_diagnostics.iter().map(json_diagnostic).collect::<Vec<_>>(),
                "incomplete_diagnostics": self.incomplete_diagnostics.iter().map(json_diagnostic).collect::<Vec<_>>(),
                "source_diagnostic": self.source_diagnostic.as_ref().map(json_source_diagnostic),
                "source_bytes": {
                    "response_body": self.source_bytes.response_body,
                    "coverage_body": self.source_bytes.coverage_body,
                    "response_limit": self.source_bytes.response_limit,
                    "coverage_limit": self.source_bytes.coverage_limit,
                },
                "budgets": self.preview.report.budgets.iter().map(|budget| {
                    serde_json::json!({
                        "resource": format!("{:?}", budget.resource),
                        "limit": budget.limit,
                        "observation": format!("{:?}", budget.observation),
                        "status": format!("{:?}", budget.status),
                    })
                }).collect::<Vec<_>>(),
                "costs": self.preview.report.costs.iter().map(|(resource, observation)| {
                    (format!("{:?}", resource), serde_json::json!(format!("{:?}", observation)))
                }).collect::<serde_json::Map<String, serde_json::Value>>(),
            },
            "measurements": json_measurements(&self.measurements),
            "checks": self.checks.iter().map(json_check).collect::<Vec<_>>(),
        })
    }
}

impl Display for LayerStackValidationReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "layer stack validation v{}: {} ({})",
            self.version,
            self.status.as_str(),
            self.stack_name
        )?;
        writeln!(
            f,
            "stack: {} ({} layers, exterior IOR {})",
            self.graph, self.layer_count, self.exterior_ior
        )?;
        writeln!(
            f,
            "preview: {:?} / {:?}",
            self.preview.report.decision, self.preview.strategy
        )?;
        if let Some(error) = &self.error {
            writeln!(f, "error: [{}] {}", error.code, error.message)?;
        }
        for check in &self.checks {
            writeln!(
                f,
                "  [{}] {} ({}): {}",
                check.status.as_str(),
                check.id,
                if check.required {
                    "required"
                } else {
                    "optional"
                },
                check.summary
            )?;
            for measurement in &check.measurements {
                if let Some(threshold) = measurement.threshold {
                    writeln!(
                        f,
                        "      {} = {:.6} (threshold {:.6}){}",
                        measurement.name,
                        measurement.value,
                        threshold,
                        unit_suffix(measurement.unit)
                    )?;
                } else {
                    writeln!(
                        f,
                        "      {} = {:.6}{}",
                        measurement.name,
                        measurement.value,
                        unit_suffix(measurement.unit)
                    )?;
                }
            }
            for detail in &check.details {
                writeln!(f, "      {detail}")?;
            }
        }
        Ok(())
    }
}

/// Validate a layer stack against a compile profile and an independent reference.
///
/// The `provider` supplies realtime surface terminals; it is never synthesized
/// by the validator. Passing `None` yields structured skipped directional
/// checks rather than a panic. Errors are returned only when the inputs are
/// structurally unusable (invalid options, grid, budget, or reference
/// construction); compile and numerical failures are reported in the returned
/// [`LayerStackValidationReport`].
pub fn validate_layer_stack(
    stack: &LayerStack,
    profile: &CompileReportProfile,
    provider: Option<&dyn LayeredSurfaceProvider>,
    options: &LayerStackValidationOptions,
) -> Result<LayerStackValidationReport, LayerStackValidationError> {
    // The authored exterior medium is data, not an option: a stack that
    // declares one is validated against it. `LayerStackValidationOptions::
    // exterior_ior` stays the fallback for stacks written before exterior
    // media existed (and for stacks that never declare one).
    let mut effective_options = options.clone();
    if let Some(exterior) = stack.exterior_medium() {
        effective_options.exterior_ior = exterior.ior();
    }
    let options = &effective_options;
    validate_options(options)?;
    let deadline = options
        .time_budget
        .and_then(|time_budget| Instant::now().checked_add(time_budget));
    let time_budget_exhausted =
        |deadline: Option<Instant>| deadline.is_some_and(|deadline| Instant::now() >= deadline);

    let reference_substrate = ReflectiveSubstrate::new(options.reference_substrate)
        .map_err(LayerStackValidationError::InvalidReferenceSubstrate)?;
    let path_layers = stack
        .layers()
        .iter()
        .map(|layer| {
            let (_, eta_b) = layer.interface();
            let (absorption, thickness) = layer.medium();
            PathLayer {
                ior: eta_b,
                roughness: layer.interface_roughness(),
                absorption: Vec3::from_array(absorption),
                thickness,
            }
        })
        .collect::<Vec<_>>();
    let reference_path = LayeredPath::new(
        options.exterior_ior,
        path_layers,
        reference_substrate,
        options.reference_budget,
    )
    .map_err(LayerStackValidationError::ReferencePath)?;

    let preview = stack.preview(profile);
    let blocking_diagnostics = preview
        .blocking_diagnostics()
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    let incomplete_diagnostics = preview
        .report
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.decision == CompileDecision::Incomplete)
        .cloned()
        .collect::<Vec<_>>();
    let source_diagnostic = preview.source_diagnostic.clone();
    let source_bytes = LayerStackValidationSourceBytes {
        response_body: preview.response_source.as_ref().map(String::len),
        coverage_body: preview.coverage_source.as_ref().map(String::len),
        response_limit: MAX_RESPONSE_BODY_BYTES,
        coverage_limit: MAX_RESPONSE_BODY_BYTES,
    };

    let mut checks = Vec::new();
    let mut issues = Vec::new();
    let mut measurements = LayerStackValidationMeasurements {
        view_count: options.grid.views.len(),
        light_count: options.grid.lights.len(),
        reference_energy_source: "unavailable",
        ..Default::default()
    };

    let admitted = preview.target_admitted();
    let decision = preview.report.decision;

    let compile_status = if admitted {
        LayerStackCheckStatus::Pass
    } else if decision == CompileDecision::Incomplete {
        LayerStackCheckStatus::Warn
    } else {
        LayerStackCheckStatus::Fail
    };
    let compile_summary = format!(
        "preview decision {:?}, strategy {:?}, {} blocking diagnostic(s), {} incomplete diagnostic(s)",
        decision,
        preview.strategy,
        blocking_diagnostics.len(),
        incomplete_diagnostics.len()
    );
    let mut compile_check = make_check(
        "compile_preview",
        compile_status,
        true,
        compile_summary.clone(),
    );
    compile_check.measurements.push(measurement(
        "blocking_diagnostics",
        blocking_diagnostics.len() as f64,
        None,
        "count",
    ));
    compile_check.measurements.push(measurement(
        "incomplete_diagnostics",
        incomplete_diagnostics.len() as f64,
        None,
        "count",
    ));
    for diagnostic in &blocking_diagnostics {
        compile_check.details.push(format!(
            "blocking: {:?}: {}",
            diagnostic.code, diagnostic.reason
        ));
    }
    for diagnostic in &incomplete_diagnostics {
        compile_check.details.push(format!(
            "incomplete: {:?}: {}",
            diagnostic.code, diagnostic.reason
        ));
    }
    if let Some(diagnostic) = &source_diagnostic {
        compile_check.details.push(format!(
            "source blocker: stage {:?}, code {:?}, limit {:?}, observed {:?}, reason {}",
            diagnostic.stage,
            diagnostic.code,
            diagnostic.limit_bytes,
            diagnostic.observed_bytes,
            diagnostic.reason
        ));
    }
    checks.push(compile_check);

    let source_status = if source_diagnostic.is_some() {
        LayerStackCheckStatus::Fail
    } else if preview.response_source.is_some() || preview.coverage_source.is_some() {
        LayerStackCheckStatus::Pass
    } else {
        LayerStackCheckStatus::Skipped
    };
    let source_summary = match (&preview.response_source, &preview.coverage_source) {
        (Some(response), Some(coverage)) => format!(
            "generated directional response {} B and coverage {} B (limits {} B / {} B)",
            response.len(),
            coverage.len(),
            MAX_RESPONSE_BODY_BYTES,
            MAX_RESPONSE_BODY_BYTES
        ),
        (Some(response), None) => format!(
            "generated directional response {} B (limit {} B); coverage body not attempted",
            response.len(),
            MAX_RESPONSE_BODY_BYTES
        ),
        (None, Some(coverage)) => format!(
            "generated directional coverage {} B (limit {} B); response body not attempted",
            coverage.len(),
            MAX_RESPONSE_BODY_BYTES
        ),
        (None, None) => {
            if let Some(diagnostic) = &source_diagnostic {
                format!("source generation blocked: {}", diagnostic.reason)
            } else {
                "source generation was not attempted".to_owned()
            }
        }
    };
    let mut source_check = make_check(
        "compile_source_budget",
        source_status,
        source_diagnostic.is_some(),
        source_summary,
    );
    source_check.measurements.push(measurement(
        "response_body_bytes",
        source_bytes.response_body.unwrap_or(0) as f64,
        Some(MAX_RESPONSE_BODY_BYTES as f64),
        "bytes",
    ));
    source_check.measurements.push(measurement(
        "coverage_body_bytes",
        source_bytes.coverage_body.unwrap_or(0) as f64,
        Some(MAX_RESPONSE_BODY_BYTES as f64),
        "bytes",
    ));
    if let Some(diagnostic) = &source_diagnostic {
        source_check.details.push(format!(
            "stage {:?}, code {:?}, limit {:?}, observed {:?}",
            diagnostic.stage, diagnostic.code, diagnostic.limit_bytes, diagnostic.observed_bytes
        ));
        source_check.details.push(diagnostic.reason.clone());
    }
    checks.push(source_check);

    let exceeded = preview
        .report
        .budgets
        .iter()
        .filter(|budget| budget.status == CompileBudgetStatus::Exceeded)
        .count();
    let unverified = preview
        .report
        .budgets
        .iter()
        .filter(|budget| budget.status == CompileBudgetStatus::Unverified)
        .count();
    let budget_status = if exceeded > 0 {
        LayerStackCheckStatus::Fail
    } else if unverified > 0 {
        LayerStackCheckStatus::Warn
    } else if preview.report.budgets.is_empty() {
        LayerStackCheckStatus::Skipped
    } else {
        LayerStackCheckStatus::Pass
    };
    let budget_summary = if preview.report.budgets.is_empty() {
        "no compile budgets were configured".to_owned()
    } else {
        format!(
            "{} budget(s): {} exceeded, {} unverified",
            preview.report.budgets.len(),
            exceeded,
            unverified
        )
    };
    let mut budget_check = make_check(
        "compile_budgets",
        budget_status,
        !preview.report.budgets.is_empty(),
        budget_summary,
    );
    budget_check.measurements.push(measurement(
        "exceeded_budgets",
        exceeded as f64,
        None,
        "count",
    ));
    budget_check.measurements.push(measurement(
        "unverified_budgets",
        unverified as f64,
        None,
        "count",
    ));
    for budget in &preview.report.budgets {
        budget_check.details.push(format!(
            "{:?}: {:?} limit {} observation {:?}",
            budget.resource, budget.status, budget.limit, budget.observation
        ));
    }
    checks.push(budget_check);

    let ior_check = check_ior_chain(stack, options);
    checks.push(ior_check);

    checks.push(check_exterior_medium(stack, options));

    let directional_required = decision != CompileDecision::Rejected;
    let provider_available = provider.is_some();
    if time_budget_exhausted(deadline) {
        issues.push(issue(
            "time_budget_exhausted",
            "validation stopped before directional checks because its time budget was exhausted"
                .to_owned(),
        ));
        checks.extend(skipped_directional_checks(
            TIME_BUDGET_REASON,
            directional_required,
            stack,
            options,
        ));
    } else if !admitted || !provider_available || preview.program.is_none() {
        let reason = if !admitted {
            "compile preview is not admitted"
        } else if !provider_available {
            "no realtime terminal provider supplied"
        } else {
            "compiled preview has no optical program"
        };
        if !provider_available && preview.program.is_some() && admitted {
            issues.push(issue(
                "missing_provider",
                "no realtime terminal provider supplied; directional checks were skipped"
                    .to_owned(),
            ));
        }
        checks.extend(skipped_directional_checks(
            reason,
            directional_required,
            stack,
            options,
        ));
    } else {
        let provider = provider.expect("provider availability was checked");
        let program = preview
            .program
            .clone()
            .expect("program availability was checked");
        match CompiledLayeredResponse::compile(program) {
            Err(error) => {
                let message = format!("layered response compilation failed: {error}");
                let mut check = make_check(
                    "realtime_finite",
                    LayerStackCheckStatus::Fail,
                    true,
                    message,
                );
                check.details.push(error.to_string());
                checks.push(check);
                checks.extend(skipped_directional_checks_after_realtime(
                    "realtime response compilation failed",
                    false,
                    stack,
                    options,
                ));
            }
            Ok(response) => {
                let realtime = evaluate_realtime_grid(
                    &response,
                    provider,
                    &options.grid,
                    &options.lobe_budget,
                );
                let realtime_usable = realtime.complete
                    && realtime.nonfinite_count == 0
                    && realtime.negative_count == 0;
                let realtime_summary = if realtime_usable {
                    format!(
                        "{} sample(s) finite and non-negative; max |value| {:.6}, min value {:.6}",
                        realtime.pixels.len(),
                        realtime.max_abs,
                        realtime.min_value
                    )
                } else {
                    format!(
                        "{} sample(s): complete={}, non-finite={}, negative={}, errors={}",
                        realtime.pixels.len(),
                        realtime.complete,
                        realtime.nonfinite_count,
                        realtime.negative_count,
                        realtime.errors.len()
                    )
                };
                let mut realtime_check = make_check(
                    "realtime_finite",
                    if realtime_usable {
                        LayerStackCheckStatus::Pass
                    } else {
                        LayerStackCheckStatus::Fail
                    },
                    true,
                    realtime_summary,
                );
                realtime_check.measurements.push(measurement(
                    "max_abs_response",
                    realtime.max_abs as f64,
                    None,
                    "value",
                ));
                realtime_check.measurements.push(measurement(
                    "min_response",
                    realtime.min_value as f64,
                    Some(-(options.thresholds.nonnegative_epsilon as f64)),
                    "value",
                ));
                realtime_check.measurements.push(measurement(
                    "non_finite_samples",
                    realtime.nonfinite_count as f64,
                    Some(0.0),
                    "count",
                ));
                realtime_check.measurements.push(measurement(
                    "negative_samples",
                    realtime.negative_count as f64,
                    Some(0.0),
                    "count",
                ));
                push_limited_details(&mut realtime_check.details, &realtime.errors);
                checks.push(realtime_check);

                if !realtime_usable {
                    checks.extend(skipped_directional_checks_after_realtime(
                        "realtime response is unavailable or non-finite",
                        false,
                        stack,
                        options,
                    ));
                } else if time_budget_exhausted(deadline) {
                    issues.push(issue(
                        "time_budget_exhausted",
                        "validation stopped before reference checks because its time budget was exhausted"
                            .to_owned(),
                    ));
                    checks.extend(skipped_directional_checks_after_realtime(
                        TIME_BUDGET_REASON,
                        directional_required,
                        stack,
                        options,
                    ));
                } else {
                    let reference = evaluate_reference_grid(&reference_path, options);
                    let mut samples =
                        Vec::with_capacity(options.grid.views.len() * options.grid.lights.len());
                    for (view_index, view) in options.grid.views.iter().enumerate() {
                        for (light_index, light) in options.grid.lights.iter().enumerate() {
                            let index = view_index * options.grid.lights.len() + light_index;
                            let realtime_value = realtime.pixels[index];
                            let reference_value = reference.pixels[index];
                            let reference_se = reference.se[index];
                            let finite = realtime_value
                                .map(|value| value.iter().all(|channel| channel.is_finite()))
                                .unwrap_or(false);
                            let nonnegative = realtime_value
                                .map(|value| {
                                    value.iter().all(|channel| {
                                        *channel >= -options.thresholds.nonnegative_epsilon
                                    })
                                })
                                .unwrap_or(false);
                            samples.push(LayerStackDirectionalMeasurement {
                                view_index,
                                light_index,
                                view: *view,
                                light: *light,
                                realtime_brdf: realtime_value,
                                reference_brdf: reference_value,
                                reference_se,
                                finite,
                                nonnegative,
                            });
                        }
                    }
                    measurements.samples = samples;

                    let weights = light_weights(&options.grid.lights);
                    let quadrature_scale = quadrature_scale(&weights);
                    let view_energies = compute_view_energies(
                        stack,
                        options,
                        &options.grid,
                        &weights,
                        &realtime.pixels,
                        &reference.pixels,
                        &reference.se,
                    );
                    let mut realtime_energy = [0.0f32; 3];
                    for view in &view_energies {
                        for channel in 0..3 {
                            realtime_energy[channel] += view.realtime_continuous_energy[channel];
                        }
                    }
                    let smooth = all_layers_smooth(stack);
                    let mut reference_energy = None;
                    let mut reference_energy_se = None;
                    let mut reference_energy_error = None;
                    let mut reference_energy_source = "unavailable";
                    if smooth {
                        if let Some(total) = sum_reference_view_energy(&view_energies) {
                            reference_energy = Some(total.0);
                            reference_energy_se = Some(total.1);
                            reference_energy_source = "grid";
                        }
                    } else {
                        let mut total = [0.0f32; 3];
                        let mut total_se = [0.0f32; 3];
                        let mut complete = true;
                        for (view_index, view) in options.grid.views.iter().enumerate() {
                            match sample_reference_energy(
                                &reference_path,
                                stack,
                                options,
                                view_index,
                                view.direction(),
                            ) {
                                Ok((value, se)) => {
                                    for channel in 0..3 {
                                        total[channel] += value[channel];
                                        total_se[channel] += se[channel];
                                    }
                                }
                                Err(error) => {
                                    complete = false;
                                    reference_energy_error = Some(error);
                                    break;
                                }
                            }
                        }
                        if complete {
                            for channel in 0..3 {
                                total[channel] *= quadrature_scale;
                                total_se[channel] *= quadrature_scale;
                            }
                            reference_energy = Some(total);
                            reference_energy_se = Some(total_se);
                            reference_energy_source = "sample";
                        }
                    }
                    let energy_ratio = match (Some(realtime_energy), reference_energy) {
                        (Some(rt), Some(rf)) if rf.iter().all(|value| *value >= 0.0) => {
                            let ratio =
                                [0, 1, 2].map(|channel| rt[channel] / rf[channel].max(1e-6));
                            if ratio.iter().all(|value| value.is_finite()) {
                                Some(ratio)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    measurements.view_energies = view_energies;
                    measurements.realtime_energy = Some(realtime_energy);
                    measurements.reference_energy = reference_energy;
                    measurements.reference_energy_se = reference_energy_se;
                    measurements.reference_energy_source = reference_energy_source;
                    measurements.energy_ratio = energy_ratio;

                    let metrics = compute_relative_errors(&measurements.samples);
                    measurements.relative_rms = metrics.map(|value| value.rel_rms);
                    measurements.relative_max = metrics.map(|value| value.rel_max);
                    measurements.max_abs_error = metrics.map(|value| value.max_abs);
                    measurements.reference_se_rms = metrics.map(|value| value.se_rms);

                    let white_check = check_white_furnace(stack, options, &measurements);
                    let reciprocity_check =
                        check_reciprocity(stack, options, &measurements.samples, &options.grid);
                    let grazing_check = check_grazing(&response, provider, options);
                    let tir_check = check_tir(options, &measurements.samples);
                    let pt_check = check_pt(
                        stack,
                        options,
                        metrics,
                        &measurements,
                        &reference.errors,
                        reference.budget_exhausted,
                        reference_energy_error.as_ref(),
                    );
                    measurements.reciprocity_max_asymmetry =
                        check_measurement_value(&reciprocity_check, "reciprocity_max_asymmetry");
                    measurements.grazing_max_value =
                        check_measurement_value(&grazing_check, "grazing_max_value");
                    measurements.tir_closed_max =
                        check_measurement_value(&tir_check, "tir_closed_max");
                    measurements.tir_open_min = check_measurement_value(&tir_check, "tir_open_min");
                    let beer_check = check_beer(
                        stack,
                        profile,
                        provider,
                        &response,
                        options,
                        &mut measurements,
                    );
                    checks.push(white_check);
                    checks.push(beer_check);
                    checks.push(reciprocity_check);
                    checks.push(grazing_check);
                    checks.push(tir_check);
                    checks.push(pt_check);

                    if reference.budget_exhausted
                        || reference_energy_error.as_ref().is_some_and(is_budget_error)
                    {
                        issues.push(issue(
                            "budget_exhausted",
                            "the reference path exhausted its configured event or draw budget"
                                .to_owned(),
                        ));
                    }
                }
            }
        }
    }

    for check in &checks {
        if check.status == LayerStackCheckStatus::Fail {
            let code = issue_code_for_check(check.id);
            if !issues.iter().any(|existing| existing.code == code) {
                issues.push(issue(code, check.summary.clone()));
            }
        }
    }

    let has_fail = checks
        .iter()
        .any(|check| check.status == LayerStackCheckStatus::Fail);
    let has_warn = checks
        .iter()
        .any(|check| check.status == LayerStackCheckStatus::Warn);
    let has_required_skip = checks
        .iter()
        .any(|check| check.status == LayerStackCheckStatus::Skipped && check.required);
    let status = if has_fail {
        LayerStackValidationStatus::Failed
    } else if has_required_skip {
        LayerStackValidationStatus::Incomplete
    } else if has_warn {
        LayerStackValidationStatus::PassedWithWarnings
    } else {
        LayerStackValidationStatus::Passed
    };
    let error = issues.first().cloned();

    Ok(LayerStackValidationReport {
        version: LAYER_STACK_VALIDATION_REPORT_VERSION,
        status,
        error,
        issues,
        stack_name: stack.name().to_owned(),
        graph: stack.graph().to_owned(),
        layer_count: stack.layer_count(),
        exterior_ior: options.exterior_ior,
        reference_substrate: options.reference_substrate,
        preview,
        blocking_diagnostics,
        incomplete_diagnostics,
        source_diagnostic,
        source_bytes,
        measurements,
        checks,
    })
}

fn validate_options(
    options: &LayerStackValidationOptions,
) -> Result<(), LayerStackValidationError> {
    if !options.exterior_ior.is_finite() || options.exterior_ior <= 0.0 {
        return Err(LayerStackValidationError::InvalidExteriorIor(
            options.exterior_ior,
        ));
    }
    if options.reference_budget.max_events == 0 {
        return Err(LayerStackValidationError::InvalidBudget(
            "max_events must be non-zero",
        ));
    }
    if options.reference_budget.evaluation_walks == 0 {
        return Err(LayerStackValidationError::InvalidBudget(
            "evaluation_walks must be non-zero",
        ));
    }
    if options.reference_budget.max_draws == 0 {
        return Err(LayerStackValidationError::InvalidBudget(
            "max_draws must be non-zero",
        ));
    }
    if options.reference_batches == 0 {
        return Err(LayerStackValidationError::InvalidOptions(
            "reference_batches must be non-zero",
        ));
    }
    if options.reference_energy_samples == 0 {
        return Err(LayerStackValidationError::InvalidOptions(
            "reference_energy_samples must be non-zero",
        ));
    }
    validate_grid(&options.grid)?;
    validate_thresholds(&options.thresholds)?;
    if !options.grazing_theta_degrees.is_finite()
        || options.grazing_theta_degrees <= 0.0
        || options.grazing_theta_degrees >= 90.0
    {
        return Err(LayerStackValidationError::InvalidOptions(
            "grazing_theta_degrees must be finite and in (0, 90)",
        ));
    }
    if let Some(tir) = options.tir {
        if !tir.critical_angle_degrees.is_finite()
            || tir.critical_angle_degrees <= 0.0
            || tir.critical_angle_degrees >= 90.0
        {
            return Err(LayerStackValidationError::InvalidOptions(
                "tir.critical_angle_degrees must be finite and in (0, 90)",
            ));
        }
        if !tir.closed_max.is_finite() || tir.closed_max < 0.0 {
            return Err(LayerStackValidationError::InvalidOptions(
                "tir.closed_max must be finite and non-negative",
            ));
        }
        if !tir.open_min.is_finite() || tir.open_min < 0.0 {
            return Err(LayerStackValidationError::InvalidOptions(
                "tir.open_min must be finite and non-negative",
            ));
        }
    }
    Ok(())
}

fn validate_grid(grid: &ValidationDirectionGrid) -> Result<(), LayerStackValidationError> {
    if grid.views.is_empty() {
        return Err(LayerStackValidationError::InvalidGrid(
            "views must not be empty",
        ));
    }
    if grid.lights.is_empty() {
        return Err(LayerStackValidationError::InvalidGrid(
            "lights must not be empty",
        ));
    }
    for direction in grid.views.iter().chain(grid.lights.iter()) {
        if !direction.theta_degrees.is_finite()
            || direction.theta_degrees < 0.0
            || direction.theta_degrees >= 90.0
        {
            return Err(LayerStackValidationError::InvalidGrid(
                "theta_degrees must be finite and in [0, 90)",
            ));
        }
        if !direction.phi_degrees.is_finite() {
            return Err(LayerStackValidationError::InvalidGrid(
                "phi_degrees must be finite",
            ));
        }
    }
    Ok(())
}

fn validate_thresholds(
    thresholds: &LayerStackValidationThresholds,
) -> Result<(), LayerStackValidationError> {
    let values = [
        (
            "ior_consistency_relative",
            thresholds.ior_consistency_relative,
        ),
        (
            "ior_consistency_fail_factor",
            thresholds.ior_consistency_fail_factor,
        ),
        ("nonnegative_epsilon", thresholds.nonnegative_epsilon),
        ("grazing_max_value", thresholds.grazing_max_value),
        (
            "white_furnace_energy_excess",
            thresholds.white_furnace_energy_excess,
        ),
        ("beer_trend_tolerance", thresholds.beer_trend_tolerance),
        ("beer_min_decay", thresholds.beer_min_decay),
        ("reciprocity_smooth_max", thresholds.reciprocity_smooth_max),
        ("reciprocity_rough_max", thresholds.reciprocity_rough_max),
        ("smooth_relative_rms", thresholds.smooth_relative_rms),
        ("smooth_relative_max", thresholds.smooth_relative_max),
        (
            "smooth_energy_ratio_tolerance",
            thresholds.smooth_energy_ratio_tolerance,
        ),
        ("rough_relative_rms", thresholds.rough_relative_rms),
        ("rough_relative_max", thresholds.rough_relative_max),
        (
            "rough_energy_safety_factor",
            thresholds.rough_energy_safety_factor,
        ),
        (
            "rough_energy_noise_factor",
            thresholds.rough_energy_noise_factor,
        ),
        ("rough_energy_additive", thresholds.rough_energy_additive),
        ("tir_closed_max", thresholds.tir_closed_max),
        ("tir_open_min", thresholds.tir_open_min),
    ];
    for (name, value) in values {
        if !value.is_finite() || value < 0.0 {
            return Err(LayerStackValidationError::InvalidOptions(match name {
                "ior_consistency_relative" => {
                    "ior_consistency_relative must be finite and non-negative"
                }
                "ior_consistency_fail_factor" => {
                    "ior_consistency_fail_factor must be finite and non-negative"
                }
                "nonnegative_epsilon" => "nonnegative_epsilon must be finite and non-negative",
                "grazing_max_value" => "grazing_max_value must be finite and non-negative",
                "white_furnace_energy_excess" => {
                    "white_furnace_energy_excess must be finite and non-negative"
                }
                "beer_trend_tolerance" => "beer_trend_tolerance must be finite and non-negative",
                "beer_min_decay" => "beer_min_decay must be finite and non-negative",
                "reciprocity_smooth_max" => {
                    "reciprocity_smooth_max must be finite and non-negative"
                }
                "reciprocity_rough_max" => "reciprocity_rough_max must be finite and non-negative",
                "smooth_relative_rms" => "smooth_relative_rms must be finite and non-negative",
                "smooth_relative_max" => "smooth_relative_max must be finite and non-negative",
                "smooth_energy_ratio_tolerance" => {
                    "smooth_energy_ratio_tolerance must be finite and non-negative"
                }
                "rough_relative_rms" => "rough_relative_rms must be finite and non-negative",
                "rough_relative_max" => "rough_relative_max must be finite and non-negative",
                "rough_energy_safety_factor" => {
                    "rough_energy_safety_factor must be finite and non-negative"
                }
                "rough_energy_noise_factor" => {
                    "rough_energy_noise_factor must be finite and non-negative"
                }
                "rough_energy_additive" => "rough_energy_additive must be finite and non-negative",
                "tir_closed_max" => "tir_closed_max must be finite and non-negative",
                _ => "tir_open_min must be finite and non-negative",
            }));
        }
    }
    if thresholds.ior_consistency_fail_factor < 1.0 {
        return Err(LayerStackValidationError::InvalidOptions(
            "ior_consistency_fail_factor must be at least 1",
        ));
    }
    if thresholds.rough_energy_safety_factor < 1.0 {
        return Err(LayerStackValidationError::InvalidOptions(
            "rough_energy_safety_factor must be at least 1",
        ));
    }
    Ok(())
}

fn check_ior_chain(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
) -> LayerStackValidationCheck {
    let tolerance = options.thresholds.ior_consistency_relative;
    let fail_threshold = tolerance * options.thresholds.ior_consistency_fail_factor;
    let mut previous = options.exterior_ior;
    let mut max_mismatch = 0.0f32;
    let mut details = Vec::new();
    let mut zero_thickness_absorbing = 0usize;
    let mut active_absorption = 0usize;
    for (index, layer) in stack.layers().iter().enumerate() {
        let (eta_a, eta_b) = layer.interface();
        let mismatch = (eta_a - previous).abs() / previous.abs().max(1e-6);
        max_mismatch = max_mismatch.max(mismatch);
        if mismatch > tolerance {
            details.push(format!(
                "layer {index} '{}': eta_a {eta_a} does not match the medium above {previous} (relative {mismatch:.6})",
                layer.id()
            ));
        }
        previous = eta_b;
        let (absorption, thickness) = layer.medium();
        let has_absorption = absorption.iter().any(|channel| *channel > 1e-6);
        if has_absorption && thickness <= 1e-6 {
            zero_thickness_absorbing += 1;
            details.push(format!(
                "layer {index} '{}': absorbing medium has zero or near-zero thickness {thickness}",
                layer.id()
            ));
        }
        if has_absorption && thickness > 1e-6 {
            active_absorption += 1;
        }
    }
    let status = if max_mismatch <= tolerance && zero_thickness_absorbing == 0 {
        LayerStackCheckStatus::Pass
    } else if max_mismatch <= fail_threshold {
        LayerStackCheckStatus::Warn
    } else {
        LayerStackCheckStatus::Fail
    };
    if details.is_empty() {
        details.push(
            "all layer interfaces match the exterior and previous layer within tolerance"
                .to_owned(),
        );
    }
    let summary = format!(
        "max relative IOR mismatch {:.6} (tolerance {:.6}), {} active absorbing layer(s)",
        max_mismatch, tolerance, active_absorption
    );
    let mut check = make_check("ior_chain", status, true, summary);
    check.measurements.push(measurement(
        "max_ior_mismatch_relative",
        max_mismatch as f64,
        Some(tolerance as f64),
        "ratio",
    ));
    check.measurements.push(measurement(
        "active_absorption_layers",
        active_absorption as f64,
        None,
        "count",
    ));
    check.measurements.push(measurement(
        "zero_thickness_absorption_layers",
        zero_thickness_absorbing as f64,
        Some(0.0),
        "count",
    ));
    check.details = details;
    check
}

/// Reports the declared exterior medium and what the reference path can model.
///
/// The reference layered path models an exterior index of refraction but not
/// exterior absorption, so directional comparisons keep describing the
/// authored stack interior. The check records the authored path length and the
/// resulting Beer transmittance anyway: those are exactly what the realtime
/// side additionally applies, and a reader of the report has to see them.
fn check_exterior_medium(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
) -> LayerStackValidationCheck {
    let exterior = stack.exterior_medium();
    let declared_ior = exterior.map_or(options.exterior_ior, ExteriorMedium::ior);
    let summary = match exterior {
        None => "the stack declares no exterior medium; the legacy implicit vacuum \
                 contract applies"
            .to_owned(),
        Some(exterior) if exterior.has_absorption() => format!(
            "camera-side exterior medium ior {:.6} absorbs over the authored path \
             length {}; the reference path models the IOR only",
            exterior.ior(),
            exterior.thickness()
        ),
        Some(exterior) => format!(
            "camera-side exterior medium ior {:.6} without absorption",
            exterior.ior()
        ),
    };
    let mut check = make_check(
        "exterior_medium",
        LayerStackCheckStatus::Pass,
        false,
        summary,
    );
    check.measurements.push(measurement(
        "exterior_ior",
        declared_ior as f64,
        None,
        "dimensionless",
    ));
    let absorption = exterior.map_or([0.0; 3], ExteriorMedium::absorption);
    for (channel, name) in [
        "exterior_absorption_r",
        "exterior_absorption_g",
        "exterior_absorption_b",
    ]
    .into_iter()
    .enumerate()
    {
        check.measurements.push(measurement(
            name,
            absorption[channel] as f64,
            None,
            "1/length",
        ));
    }
    check.measurements.push(measurement(
        "exterior_thickness",
        exterior.map_or(0.0, ExteriorMedium::thickness) as f64,
        None,
        "length",
    ));
    let transmittance = exterior.map_or([1.0; 3], ExteriorMedium::beer_transmittance);
    let minimum = transmittance
        .into_iter()
        .fold(1.0f32, |minimum, channel| minimum.min(channel));
    check.measurements.push(measurement(
        "exterior_transmittance_min",
        minimum as f64,
        Some(1.0),
        "ratio",
    ));
    if matches!(exterior, Some(exterior) if exterior.has_absorption()) {
        check.details.push(
            "the reference layered path cannot model exterior absorption: directional and \
             energy measurements compare the authored stack interior, while the realtime \
             evaluator and the generated shader additionally apply the exterior Beer term"
                .to_owned(),
        );
    }
    check
}

fn check_white_furnace(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    measurements: &LayerStackValidationMeasurements,
) -> LayerStackValidationCheck {
    if !white_furnace_applicable(stack, options) {
        return skipped_check(
            "white_furnace",
            false,
            "not a lossless white-Lambert / zero-absorption scenario",
        );
    }
    let mut continuous = [0.0f32; 3];
    let mut delta = [0.0f32; 3];
    let view_count = measurements.view_energies.len().max(1) as f32;
    for view in &measurements.view_energies {
        for channel in 0..3 {
            continuous[channel] += view.realtime_continuous_energy[channel];
            if let Some(reflection) = view.delta_reflection {
                delta[channel] += reflection[channel];
            }
        }
    }
    for channel in 0..3 {
        continuous[channel] /= view_count;
        delta[channel] /= view_count;
    }
    let total = [0, 1, 2].map(|channel| continuous[channel] + delta[channel]);
    let threshold = 1.0 + options.thresholds.white_furnace_energy_excess;
    let finite = total.iter().all(|value| value.is_finite());
    let max_channel = total.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let status = if finite && max_channel <= threshold {
        LayerStackCheckStatus::Pass
    } else {
        LayerStackCheckStatus::Fail
    };
    let summary = format!(
        "lossless hemispherical energy [{:.6}, {:.6}, {:.6}] (limit {:.6})",
        total[0], total[1], total[2], threshold
    );
    let mut check = make_check("white_furnace", status, true, summary);
    check.measurements.push(measurement(
        "white_furnace_energy",
        max_channel as f64,
        Some(threshold as f64),
        "reflectance",
    ));
    check.measurements.push(measurement(
        "continuous_energy",
        continuous.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64,
        None,
        "reflectance",
    ));
    check.measurements.push(measurement(
        "delta_reflection_energy",
        delta.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64,
        None,
        "reflectance",
    ));
    check.details.push(format!(
        "normalized light quadrature over {} view(s) x {} light(s), averaged over views; smooth delta reflection added analytically",
        measurements.view_count, measurements.light_count
    ));
    check.details.push(format!(
        "continuous [{:.6}, {:.6}, {:.6}], delta [{:.6}, {:.6}, {:.6}]",
        continuous[0], continuous[1], continuous[2], delta[0], delta[1], delta[2]
    ));
    check
}

fn check_beer(
    stack: &LayerStack,
    profile: &CompileReportProfile,
    provider: &dyn LayeredSurfaceProvider,
    response: &CompiledLayeredResponse,
    options: &LayerStackValidationOptions,
    measurements: &mut LayerStackValidationMeasurements,
) -> LayerStackValidationCheck {
    if !beer_applicable(stack) {
        return skipped_check(
            "beer_absorption_trend",
            false,
            "no absorbing layer with positive thickness",
        );
    }
    let normal = [0.0, 0.0, 1.0];
    let original = match evaluate_probe(response, provider, normal, normal, &options.lobe_budget) {
        Ok(value) => value,
        Err(error) => {
            let mut check = make_check(
                "beer_absorption_trend",
                LayerStackCheckStatus::Fail,
                true,
                format!("normal-incidence response failed: {error}"),
            );
            check.details.push(error);
            return check;
        }
    };
    let mut modified = stack.clone();
    for layer in stack.layers() {
        let (absorption, thickness) = layer.medium();
        let has_absorption = absorption.iter().any(|channel| *channel > 1e-6);
        if has_absorption && thickness > 1e-6 {
            let doubled = thickness * 2.0;
            if let Err(error) = modified.set_parameter(
                layer.id(),
                LayerParameter::MediumThickness,
                LayerParameterValue::Scalar(doubled),
            ) {
                return skipped_check(
                    "beer_absorption_trend",
                    false,
                    &format!("could not double layer thickness: {error}"),
                );
            }
        }
    }
    let modified_preview = modified.preview(profile);
    if !modified_preview.target_admitted() {
        return skipped_check(
            "beer_absorption_trend",
            false,
            "doubled-thickness stack preview was not admitted",
        );
    }
    let Some(program) = modified_preview.program.clone() else {
        return skipped_check(
            "beer_absorption_trend",
            false,
            "doubled-thickness stack preview has no optical program",
        );
    };
    let modified_response = match CompiledLayeredResponse::compile(program) {
        Ok(value) => value,
        Err(error) => {
            let mut check = make_check(
                "beer_absorption_trend",
                LayerStackCheckStatus::Fail,
                true,
                format!("doubled-thickness response compilation failed: {error}"),
            );
            check.details.push(error.to_string());
            return check;
        }
    };
    let doubled = match evaluate_probe(
        &modified_response,
        provider,
        normal,
        normal,
        &options.lobe_budget,
    ) {
        Ok(value) => value,
        Err(error) => {
            let mut check = make_check(
                "beer_absorption_trend",
                LayerStackCheckStatus::Fail,
                true,
                format!("doubled-thickness response failed: {error}"),
            );
            check.details.push(error);
            return check;
        }
    };
    measurements.beer_original_response = Some(original);
    measurements.beer_doubled_response = Some(doubled);
    let ratio = [0, 1, 2].map(|channel| doubled[channel] / original[channel].max(1e-6));
    measurements.beer_ratio = Some(ratio);
    let finite = original.iter().all(|value| value.is_finite())
        && doubled.iter().all(|value| value.is_finite())
        && ratio.iter().all(|value| value.is_finite());
    let max_ratio = ratio.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_ratio = ratio.iter().copied().fold(f32::INFINITY, f32::min);
    let tolerance = options.thresholds.beer_trend_tolerance;
    let status = if !finite || max_ratio > 1.0 + tolerance {
        LayerStackCheckStatus::Fail
    } else if min_ratio <= 1.0 - options.thresholds.beer_min_decay {
        LayerStackCheckStatus::Pass
    } else {
        LayerStackCheckStatus::Warn
    };
    let summary = format!(
        "normal-incidence response ratio at doubled absorbing thickness [{:.6}, {:.6}, {:.6}]",
        ratio[0], ratio[1], ratio[2]
    );
    let mut check = make_check("beer_absorption_trend", status, true, summary);
    check.measurements.push(measurement(
        "beer_ratio_max",
        max_ratio as f64,
        Some((1.0 + tolerance) as f64),
        "ratio",
    ));
    check.measurements.push(measurement(
        "beer_ratio_min",
        min_ratio as f64,
        None,
        "ratio",
    ));
    check.details.push(format!(
        "original [{:.6}, {:.6}, {:.6}], doubled [{:.6}, {:.6}, {:.6}], ratio [{:.6}, {:.6}, {:.6}]",
        original[0], original[1], original[2], doubled[0], doubled[1], doubled[2], ratio[0], ratio[1], ratio[2]
    ));
    check.details.push(
        "probe uses normal incidence and doubles the thickness of every absorbing layer".to_owned(),
    );
    check
}

fn check_reciprocity(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    samples: &[LayerStackDirectionalMeasurement],
    grid: &ValidationDirectionGrid,
) -> LayerStackValidationCheck {
    let symmetric = grid.views.len() == grid.lights.len()
        && grid
            .views
            .iter()
            .zip(grid.lights.iter())
            .all(|(view, light)| view == light);
    if !symmetric {
        return skipped_check(
            "reciprocity",
            true,
            "view and light grids differ; reciprocity requires a symmetric grid",
        );
    }
    let count = grid.views.len();
    let mut max_asymmetry = 0.0f32;
    let mut compared = 0usize;
    for x in 0..count {
        for y in 0..count {
            let first = samples[x * count + y].realtime_brdf;
            let second = samples[y * count + x].realtime_brdf;
            if let (Some(first), Some(second)) = (first, second) {
                for channel in 0..3 {
                    let denom = first[channel].abs().max(second[channel].abs()).max(1e-4);
                    let asymmetry = (first[channel] - second[channel]).abs() / denom;
                    max_asymmetry = max_asymmetry.max(asymmetry);
                }
                compared += 1;
            }
        }
    }
    if compared == 0 {
        return skipped_check("reciprocity", true, "no realtime samples were available");
    }
    let smooth = all_layers_smooth(stack);
    let threshold = if smooth {
        options.thresholds.reciprocity_smooth_max
    } else {
        options.thresholds.reciprocity_rough_max
    };
    let status = if max_asymmetry <= threshold {
        LayerStackCheckStatus::Pass
    } else {
        LayerStackCheckStatus::Fail
    };
    let summary = format!(
        "max view/light asymmetry {:.6} (threshold {:.6}, {})",
        max_asymmetry,
        threshold,
        if smooth { "smooth" } else { "rough" }
    );
    let mut check = make_check("reciprocity", status, true, summary);
    check.measurements.push(measurement(
        "reciprocity_max_asymmetry",
        max_asymmetry as f64,
        Some(threshold as f64),
        "ratio",
    ));
    check.details.push(format!(
        "compared {compared} ordered pair(s) on a {count}x{count} symmetric grid"
    ));
    check
}

fn check_grazing(
    response: &CompiledLayeredResponse,
    provider: &dyn LayeredSurfaceProvider,
    options: &LayerStackValidationOptions,
) -> LayerStackValidationCheck {
    let theta = options.grazing_theta_degrees;
    let grazing = direction_from_angles(theta, 0.0);
    let normal = [0.0, 0.0, 1.0];
    let first = evaluate_probe(response, provider, grazing, normal, &options.lobe_budget);
    let second = evaluate_probe(response, provider, normal, grazing, &options.lobe_budget);
    let values = match (first, second) {
        (Ok(first), Ok(second)) => [first, second],
        (first, second) => {
            let errors = [first.err(), second.err()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            let mut check = make_check(
                "grazing_stability",
                LayerStackCheckStatus::Fail,
                true,
                format!("grazing probe failed: {}", errors.join("; ")),
            );
            check.details = errors;
            return check;
        }
    };
    let finite = values
        .iter()
        .all(|value| value.iter().all(|channel| channel.is_finite()));
    let nonnegative = values.iter().all(|value| {
        value
            .iter()
            .all(|channel| *channel >= -options.thresholds.nonnegative_epsilon)
    });
    let max_abs = values
        .iter()
        .flat_map(|value| value.iter())
        .filter(|value| value.is_finite())
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let status = if finite && nonnegative && max_abs <= options.thresholds.grazing_max_value {
        LayerStackCheckStatus::Pass
    } else {
        LayerStackCheckStatus::Fail
    };
    let summary = format!(
        "theta {:.1} deg grazing probes finite={} non-negative={} max |value| {:.6} (limit {:.6})",
        theta, finite, nonnegative, max_abs, options.thresholds.grazing_max_value
    );
    let mut check = make_check("grazing_stability", status, true, summary);
    check.measurements.push(measurement(
        "grazing_max_value",
        max_abs as f64,
        Some(options.thresholds.grazing_max_value as f64),
        "value",
    ));
    check.details.push(format!(
        "view-grazing [{:.6}, {:.6}, {:.6}], light-grazing [{:.6}, {:.6}, {:.6}]",
        values[0][0], values[0][1], values[0][2], values[1][0], values[1][1], values[1][2]
    ));
    check
}

fn check_tir(
    options: &LayerStackValidationOptions,
    samples: &[LayerStackDirectionalMeasurement],
) -> LayerStackValidationCheck {
    let Some(config) = options.tir else {
        return skipped_check("tir", false, "no TIR scenario configured");
    };
    let mut closed_count = 0usize;
    let mut open_count = 0usize;
    let mut closed_max = 0.0f32;
    let mut open_min = f32::INFINITY;
    for sample in samples {
        let Some(brdf) = sample.realtime_brdf else {
            continue;
        };
        let closed = sample.view.theta_degrees > config.critical_angle_degrees
            || sample.light.theta_degrees > config.critical_angle_degrees;
        let max_channel = brdf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if closed {
            closed_count += 1;
            closed_max = closed_max.max(max_channel);
        } else {
            open_count += 1;
            open_min = open_min.min(max_channel);
        }
    }
    if closed_count == 0 {
        return skipped_check(
            "tir",
            false,
            "the grid has no direction above the configured critical angle",
        );
    }
    let closed_ok = closed_max.is_finite() && closed_max <= config.closed_max;
    let open_ok = open_count == 0 || open_min > config.open_min;
    let status = if !closed_ok {
        LayerStackCheckStatus::Fail
    } else if !open_ok {
        LayerStackCheckStatus::Warn
    } else {
        LayerStackCheckStatus::Pass
    };
    let summary = format!(
        "above-critical max response {:.6} (limit {:.6}) over {} pair(s); below-critical min {:.6} over {} pair(s)",
        closed_max, config.closed_max, closed_count, open_min, open_count
    );
    let mut check = make_check("tir", status, true, summary);
    check.measurements.push(measurement(
        "tir_closed_max",
        closed_max as f64,
        Some(config.closed_max as f64),
        "value",
    ));
    if open_count > 0 {
        check.measurements.push(measurement(
            "tir_open_min",
            open_min as f64,
            Some(config.open_min as f64),
            "value",
        ));
    }
    check.details.push(format!(
        "critical angle {:.3} deg; above-critical pairs {}, below-critical pairs {}",
        config.critical_angle_degrees, closed_count, open_count
    ));
    check
}

fn check_pt(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    metrics: Option<PtMetrics>,
    measurements: &LayerStackValidationMeasurements,
    reference_errors: &[String],
    budget_exhausted: bool,
    reference_energy_error: Option<&LayeredPathError>,
) -> LayerStackValidationCheck {
    let mut details = Vec::new();
    push_limited_details(&mut details, reference_errors);
    if let Some(error) = reference_energy_error {
        details.push(format!("reference energy sampling failed: {error}"));
    }
    let mut check = make_check(
        "pt_comparison",
        LayerStackCheckStatus::Pass,
        true,
        String::new(),
    );
    let smooth = all_layers_smooth(stack);
    let Some(metrics) = metrics else {
        let summary = if budget_exhausted || reference_energy_error.is_some_and(is_budget_error) {
            "reference path budget exhausted before a comparison was possible".to_owned()
        } else if !reference_errors.is_empty() {
            format!(
                "reference evaluation failed for {} pair(s)",
                reference_errors.len()
            )
        } else {
            "no comparable directional samples".to_owned()
        };
        check.status = LayerStackCheckStatus::Fail;
        check.summary = summary;
        check.details = details;
        return check;
    };
    check.measurements.push(measurement(
        "relative_rms",
        metrics.rel_rms as f64,
        Some(if smooth {
            options.thresholds.smooth_relative_rms as f64
        } else {
            options.thresholds.rough_relative_rms as f64
        }),
        "ratio",
    ));
    check.measurements.push(measurement(
        "relative_max",
        metrics.rel_max as f64,
        Some(if smooth {
            options.thresholds.smooth_relative_max as f64
        } else {
            options.thresholds.rough_relative_max as f64
        }),
        "ratio",
    ));
    check.measurements.push(measurement(
        "max_abs_error",
        metrics.max_abs as f64,
        None,
        "brdf",
    ));
    check.measurements.push(measurement(
        "reference_se_rms",
        metrics.se_rms as f64,
        None,
        "ratio",
    ));

    let finite_metrics = metrics.rel_rms.is_finite()
        && metrics.rel_max.is_finite()
        && metrics.max_abs.is_finite()
        && metrics.se_rms.is_finite();
    let reference_energy = measurements.reference_energy;
    let realtime_energy = measurements.realtime_energy;
    let energy_ratio = measurements.energy_ratio;
    let reference_se = measurements.reference_energy_se;
    let mut status = LayerStackCheckStatus::Pass;
    let mut summary = format!(
        "rel_rms {:.6}, rel_max {:.6}, max_abs {:.6}, se_rms {:.6} over {} sample(s), {}",
        metrics.rel_rms,
        metrics.rel_max,
        metrics.max_abs,
        metrics.se_rms,
        metrics.samples,
        if smooth { "smooth" } else { "rough" }
    );
    if !reference_errors.is_empty() || reference_energy_error.is_some() {
        status = LayerStackCheckStatus::Fail;
        summary = format!(
            "reference evaluation incomplete ({} pair error(s){})",
            reference_errors.len(),
            if budget_exhausted || reference_energy_error.is_some_and(is_budget_error) {
                ", budget exhausted"
            } else {
                ""
            }
        );
    } else if !finite_metrics {
        status = LayerStackCheckStatus::Fail;
        summary = "non-finite parity metric".to_owned();
    } else if reference_energy.is_none() || realtime_energy.is_none() {
        status = LayerStackCheckStatus::Fail;
        summary = "aggregate energy is unavailable".to_owned();
    } else if smooth {
        let (Some(realtime), Some(reference), Some(ratio)) =
            (realtime_energy, reference_energy, energy_ratio)
        else {
            status = LayerStackCheckStatus::Fail;
            summary = "smooth energy ratio is unavailable".to_owned();
            check.status = status;
            check.summary = summary;
            check.details = details;
            return check;
        };
        let ratio_deviation = ratio
            .iter()
            .map(|value| (value - 1.0).abs())
            .fold(0.0f32, f32::max);
        let ratio_ok = ratio
            .iter()
            .all(|value| (value - 1.0).abs() <= options.thresholds.smooth_energy_ratio_tolerance);
        let metrics_ok = metrics.rel_rms <= options.thresholds.smooth_relative_rms
            && metrics.rel_max <= options.thresholds.smooth_relative_max;
        if !metrics_ok || !ratio_ok {
            status = LayerStackCheckStatus::Fail;
        }
        check.measurements.push(measurement(
            "energy_ratio_max_deviation",
            ratio_deviation as f64,
            Some(options.thresholds.smooth_energy_ratio_tolerance as f64),
            "ratio",
        ));
        details.push(format!(
            "smooth thresholds: rel_rms <= {:.6}, rel_max <= {:.6}, |energy_ratio - 1| <= {:.6}",
            options.thresholds.smooth_relative_rms,
            options.thresholds.smooth_relative_max,
            options.thresholds.smooth_energy_ratio_tolerance
        ));
        details.push(format!(
            "realtime energy [{:.6}, {:.6}, {:.6}], reference energy [{:.6}, {:.6}, {:.6}], ratio [{:.6}, {:.6}, {:.6}]",
            realtime[0], realtime[1], realtime[2], reference[0], reference[1], reference[2], ratio[0], ratio[1], ratio[2]
        ));
    } else {
        let (Some(realtime), Some(reference)) = (realtime_energy, reference_energy) else {
            status = LayerStackCheckStatus::Fail;
            summary = "rough energy comparison is unavailable".to_owned();
            check.status = status;
            check.summary = summary;
            check.details = details;
            return check;
        };
        let se = reference_se.unwrap_or([0.0; 3]);
        let mut bound_ok = true;
        let mut worst_excess = f32::NEG_INFINITY;
        for channel in 0..3 {
            let bound = reference[channel] * options.thresholds.rough_energy_safety_factor
                + se[channel] * options.thresholds.rough_energy_noise_factor
                + options.thresholds.rough_energy_additive;
            worst_excess = worst_excess.max(realtime[channel] - bound);
            if realtime[channel] > bound {
                bound_ok = false;
            }
        }
        if !bound_ok {
            status = LayerStackCheckStatus::Fail;
        } else if metrics.rel_rms > options.thresholds.rough_relative_rms
            || metrics.rel_max > options.thresholds.rough_relative_max
        {
            status = LayerStackCheckStatus::Warn;
        }
        if let Some(ratio) = energy_ratio {
            let ratio_deviation = ratio
                .iter()
                .map(|value| (value - 1.0).abs())
                .fold(0.0f32, f32::max);
            check.measurements.push(measurement(
                "energy_ratio_max_deviation",
                ratio_deviation as f64,
                None,
                "ratio",
            ));
            details.push(format!(
                "energy ratio [{:.6}, {:.6}, {:.6}]",
                ratio[0], ratio[1], ratio[2]
            ));
        }
        details.push(format!(
            "rough energy bound: rt <= rf*{:.3} + se*{:.3} + {:.6}; worst excess {:.6}",
            options.thresholds.rough_energy_safety_factor,
            options.thresholds.rough_energy_noise_factor,
            options.thresholds.rough_energy_additive,
            worst_excess
        ));
        details.push(format!(
            "realtime energy [{:.6}, {:.6}, {:.6}], reference energy [{:.6}, {:.6}, {:.6}], reference se [{:.6}, {:.6}, {:.6}]",
            realtime[0], realtime[1], realtime[2], reference[0], reference[1], reference[2], se[0], se[1], se[2]
        ));
        details.push(format!(
            "rough thresholds: rel_rms <= {:.6}, rel_max <= {:.6} (warn above)",
            options.thresholds.rough_relative_rms, options.thresholds.rough_relative_max
        ));
    }
    check.status = status;
    check.summary = summary;
    check.details = details;
    check
}

fn evaluate_realtime_grid(
    response: &CompiledLayeredResponse,
    provider: &dyn LayeredSurfaceProvider,
    grid: &ValidationDirectionGrid,
    budget: &LobeSampleBudget,
) -> RealtimeGridData {
    let light_count = grid.lights.len();
    let mut pixels = vec![None; grid.views.len() * light_count];
    let mut errors = Vec::new();
    let mut workspace = response.workspace();
    let mut complete = true;
    let mut nonfinite_count = 0usize;
    let mut negative_count = 0usize;
    let mut min_value = f32::INFINITY;
    let mut max_abs = 0.0f32;
    for (view_index, view) in grid.views.iter().enumerate() {
        let view_direction = view.direction();
        let context = shading_context(view_direction);
        if let Err(error) = response.prepare(&mut workspace, provider, &context) {
            errors.push(format!("view {view_index}: {error}"));
            complete = false;
            continue;
        }
        for (light_index, light) in grid.lights.iter().enumerate() {
            let light_direction = light.direction();
            match response.evaluate_direct(
                &mut workspace,
                DirectLightSample {
                    direction: light_direction,
                    illuminance: [1.0; 3],
                    visibility: 1.0,
                },
                budget,
            ) {
                Ok(output) => {
                    let cos_light = light_direction[2].max(1e-6);
                    let brdf = [
                        output.direct[0] / cos_light,
                        output.direct[1] / cos_light,
                        output.direct[2] / cos_light,
                    ];
                    let finite = brdf.iter().all(|value| value.is_finite());
                    let nonnegative = brdf.iter().all(|value| *value >= -1e-6);
                    if !finite {
                        nonfinite_count += 1;
                    }
                    if !nonnegative {
                        negative_count += 1;
                    }
                    for value in brdf {
                        if value.is_finite() {
                            max_abs = max_abs.max(value.abs());
                            min_value = min_value.min(value);
                        }
                    }
                    pixels[view_index * light_count + light_index] = Some(brdf);
                }
                Err(error) => {
                    errors.push(format!("view {view_index} light {light_index}: {error}"));
                    complete = false;
                }
            }
        }
    }
    if pixels.iter().any(Option::is_none) {
        complete = false;
    }
    if !min_value.is_finite() {
        min_value = 0.0;
    }
    RealtimeGridData {
        pixels,
        complete,
        nonfinite_count,
        negative_count,
        min_value,
        max_abs,
        errors,
    }
}

fn evaluate_reference_grid(
    reference_path: &LayeredPath,
    options: &LayerStackValidationOptions,
) -> ReferenceGridData {
    let light_count = options.grid.lights.len();
    let mut pixels = vec![None; options.grid.views.len() * light_count];
    let mut se = vec![None; options.grid.views.len() * light_count];
    let mut errors = Vec::new();
    let mut budget_exhausted = false;
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let batches = options.reference_batches as usize;
    for (view_index, view) in options.grid.views.iter().enumerate() {
        let view_direction = view.direction();
        let wo = Vec3::from_array(view_direction);
        for (light_index, light) in options.grid.lights.iter().enumerate() {
            let light_direction = light.direction();
            let wi = Vec3::from_array(light_direction);
            let index = view_index * light_count + light_index;
            let seed = options
                .seed
                .wrapping_add(((view_index * light_count + light_index) as u64).wrapping_mul(8));
            let mut mean = [0.0f64; 3];
            let mut sum_squares = [0.0f64; 3];
            let mut failed = false;
            for batch in 0..batches {
                let mut rng = Rng::with_stream(seed.wrapping_add(batch as u64), 1);
                match reference_path.evaluate(wo, wi, normal, &mut rng) {
                    Ok(value) => {
                        for channel in 0..3 {
                            let sample = f64::from(value.to_array()[channel]);
                            mean[channel] += sample;
                            sum_squares[channel] += sample * sample;
                        }
                    }
                    Err(error) => {
                        if is_budget_error(&error) {
                            budget_exhausted = true;
                        }
                        errors.push(format!(
                            "view {view_index} light {light_index} batch {batch}: {error}"
                        ));
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                continue;
            }
            let count = batches as f64;
            let mut mean_values = [0.0f32; 3];
            let mut se_values = [0.0f32; 3];
            for channel in 0..3 {
                let average = mean[channel] / count;
                mean_values[channel] = average as f32;
                if batches > 1 {
                    let variance = (sum_squares[channel] / count - average * average).max(0.0)
                        / (count - 1.0)
                        / count;
                    se_values[channel] = variance.sqrt() as f32;
                }
            }
            pixels[index] = Some(mean_values);
            se[index] = Some(se_values);
        }
    }
    ReferenceGridData {
        pixels,
        se,
        errors,
        budget_exhausted,
    }
}

fn sample_reference_energy(
    reference_path: &LayeredPath,
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    view_index: usize,
    view_direction: [f32; 3],
) -> Result<([f32; 3], [f32; 3]), LayeredPathError> {
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let wo = Vec3::from_array(view_direction);
    let batches = options.reference_batches;
    let samples = options.reference_energy_samples;
    let mut batch_means = [0.0f64; 3];
    let mut batch_squares = [0.0f64; 3];
    for batch in 0..batches {
        let seed = options
            .seed
            .wrapping_add(0xC000)
            .wrapping_add((view_index as u64).wrapping_mul(16))
            .wrapping_add(batch as u64);
        let mut rng = Rng::with_stream(seed, 1);
        let mut sum = [0.0f64; 3];
        for _ in 0..samples {
            if let Some(sample) = reference_path.sample(wo, normal, &mut rng)? {
                let weight = sample.weight.to_array();
                for channel in 0..3 {
                    sum[channel] += f64::from(weight[channel]);
                }
            }
        }
        for channel in 0..3 {
            let mean = sum[channel] / f64::from(samples);
            batch_means[channel] += mean;
            batch_squares[channel] += mean * mean;
        }
    }
    let count = f64::from(batches);
    let delta = delta_reflection(stack, options, view_direction);
    let mut mean_values = [0.0f32; 3];
    let mut se_values = [0.0f32; 3];
    for channel in 0..3 {
        let average = (batch_means[channel] / count) as f32;
        let corrected = delta
            .map(|delta| (average - delta[channel]).max(0.0))
            .unwrap_or(average);
        mean_values[channel] = corrected;
        if batches > 1 {
            let variance =
                (batch_squares[channel] / count - (batch_means[channel] / count).powi(2)).max(0.0)
                    / (count - 1.0)
                    / count;
            se_values[channel] = variance.sqrt() as f32;
        }
    }
    Ok((mean_values, se_values))
}

fn compute_view_energies(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    grid: &ValidationDirectionGrid,
    weights: &[f32],
    realtime_pixels: &[Option<[f32; 3]>],
    reference_pixels: &[Option<[f32; 3]>],
    reference_se: &[Option<[f32; 3]>],
) -> Vec<LayerStackViewEnergy> {
    let light_count = grid.lights.len();
    let mut view_energies = Vec::with_capacity(grid.views.len());
    for (view_index, view) in grid.views.iter().enumerate() {
        let mut realtime = [0.0f32; 3];
        let mut reference = [0.0f32; 3];
        let mut se = [0.0f32; 3];
        let mut reference_complete = true;
        for light_index in 0..light_count {
            let index = view_index * light_count + light_index;
            let weight = weights[light_index];
            if let Some(value) = realtime_pixels[index] {
                for channel in 0..3 {
                    realtime[channel] += value[channel] * weight;
                }
            }
            match reference_pixels[index] {
                Some(value) => {
                    for channel in 0..3 {
                        reference[channel] += value[channel] * weight;
                    }
                }
                None => reference_complete = false,
            }
            if let Some(value) = reference_se[index] {
                for channel in 0..3 {
                    se[channel] += value[channel] * weight;
                }
            }
        }
        view_energies.push(LayerStackViewEnergy {
            view_index,
            view: *view,
            realtime_continuous_energy: realtime,
            reference_continuous_energy: reference_complete.then_some(reference),
            reference_se: reference_complete.then_some(se),
            delta_reflection: delta_reflection(stack, options, view.direction()),
        });
    }
    view_energies
}

fn sum_reference_view_energy(
    view_energies: &[LayerStackViewEnergy],
) -> Option<([f32; 3], [f32; 3])> {
    let mut total = [0.0f32; 3];
    let mut se = [0.0f32; 3];
    for view in view_energies {
        let reference = view.reference_continuous_energy?;
        let view_se = view.reference_se.unwrap_or([0.0; 3]);
        for channel in 0..3 {
            total[channel] += reference[channel];
            se[channel] += view_se[channel];
        }
    }
    Some((total, se))
}

fn compute_relative_errors(samples: &[LayerStackDirectionalMeasurement]) -> Option<PtMetrics> {
    let mut rel_sum = 0.0f64;
    let mut rel_max = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut se_sum = 0.0f64;
    let mut count = 0usize;
    for sample in samples {
        let (Some(realtime), Some(reference)) = (sample.realtime_brdf, sample.reference_brdf)
        else {
            continue;
        };
        let reference_se = sample.reference_se.unwrap_or([0.0; 3]);
        for channel in 0..3 {
            let realtime_value = f64::from(realtime[channel]);
            let reference_value = f64::from(reference[channel]);
            if !realtime_value.is_finite() || !reference_value.is_finite() {
                return None;
            }
            let denom = reference_value.abs().max(1e-4);
            let relative = (realtime_value - reference_value) / denom;
            let relative_sq = relative * relative;
            rel_sum += relative_sq;
            rel_max = rel_max.max(relative.abs());
            max_abs = max_abs.max((realtime_value - reference_value).abs());
            let se = f64::from(reference_se[channel]) / denom;
            se_sum += se * se;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let n = count as f64;
    Some(PtMetrics {
        rel_rms: (rel_sum / n).sqrt() as f32,
        rel_max: rel_max as f32,
        max_abs: max_abs as f32,
        se_rms: (se_sum / n).sqrt() as f32,
        samples: count,
    })
}

fn evaluate_probe(
    response: &CompiledLayeredResponse,
    provider: &dyn LayeredSurfaceProvider,
    view: [f32; 3],
    light: [f32; 3],
    budget: &LobeSampleBudget,
) -> Result<[f32; 3], String> {
    let mut workspace = response.workspace();
    let context = shading_context(view);
    response
        .prepare(&mut workspace, provider, &context)
        .map_err(|error| format!("prepare: {error}"))?;
    let output = response
        .evaluate_direct(
            &mut workspace,
            DirectLightSample {
                direction: light,
                illuminance: [1.0; 3],
                visibility: 1.0,
            },
            budget,
        )
        .map_err(|error| format!("evaluate: {error}"))?;
    let cos_light = light[2].max(1e-6);
    Ok([
        output.direct[0] / cos_light,
        output.direct[1] / cos_light,
        output.direct[2] / cos_light,
    ])
}

fn shading_context(view: [f32; 3]) -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view,
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(0.0001),
    }
}

fn direction_from_angles(theta_degrees: f32, phi_degrees: f32) -> [f32; 3] {
    let theta = theta_degrees.to_radians();
    let phi = phi_degrees.to_radians();
    [
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    ]
}

fn light_weights(lights: &[ValidationDirection]) -> Vec<f32> {
    let count = lights.len();
    if count == 0 {
        return Vec::new();
    }
    let widths = theta_widths(lights);
    let dphi = 2.0 * PI / count as f32;
    let mut weights = (0..count)
        .map(|index| {
            let direction = lights[index].direction();
            let cos_light = direction[2];
            let sin_light = direction[0].hypot(direction[1]);
            cos_light * sin_light * widths[index] * dphi
        })
        .collect::<Vec<_>>();
    // Normalize the discrete quadrature to the exact hemisphere integral
    // `int cos(theta) dOmega = PI`. The default validation grid is a diagonal
    // theta/phi rule (like the parity grid), so its raw weight sum is much
    // smaller than PI; normalizing makes each view's weighted BRDF sum a
    // directional-hemispherical reflectance estimate and keeps the white
    // furnace check comparable to one.
    let total = weights.iter().sum::<f32>();
    if total > 0.0 && total.is_finite() {
        let scale = PI / total;
        for weight in &mut weights {
            *weight *= scale;
        }
    }
    weights
}

fn theta_widths(lights: &[ValidationDirection]) -> Vec<f32> {
    let mut unique = lights
        .iter()
        .map(|direction| direction.theta_degrees)
        .collect::<Vec<_>>();
    unique.sort_by(|first, second| {
        first
            .partial_cmp(second)
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    unique.dedup_by(|first, second| (*first - *second).abs() <= 1e-5);
    let mut widths_by_theta = Vec::with_capacity(unique.len());
    for (index, theta) in unique.iter().enumerate() {
        let lower = if index == 0 {
            0.0
        } else {
            0.5 * (unique[index - 1] + theta)
        };
        let upper = if index + 1 == unique.len() {
            90.0
        } else {
            0.5 * (theta + unique[index + 1])
        };
        widths_by_theta.push((upper - lower).max(0.0).to_radians());
    }
    lights
        .iter()
        .map(|direction| {
            let index = unique
                .iter()
                .position(|theta| (*theta - direction.theta_degrees).abs() <= 1e-5)
                .unwrap_or(0);
            widths_by_theta[index]
        })
        .collect()
}

fn quadrature_scale(weights: &[f32]) -> f32 {
    weights.iter().sum::<f32>() / PI
}

fn interface_transmission(cos_incident: f32, eta: f32) -> f32 {
    let cos_incident = cos_incident.clamp(0.0, 1.0);
    if !eta.is_finite() || eta <= 0.0 {
        return 0.0;
    }
    let sin_transmitted_sq = (1.0 - cos_incident * cos_incident) / (eta * eta);
    if sin_transmitted_sq >= 1.0 {
        return 0.0;
    }
    let cos_transmitted = (1.0 - sin_transmitted_sq).sqrt();
    let rs = (cos_incident - eta * cos_transmitted) / (cos_incident + eta * cos_transmitted);
    let rp = (eta * cos_incident - cos_transmitted) / (eta * cos_incident + cos_transmitted);
    (1.0 - 0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
}

fn delta_reflection(
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
    view_direction: [f32; 3],
) -> Option<[f32; 3]> {
    let top = stack.layers().first()?;
    if top.interface_roughness() > 0.0 {
        return None;
    }
    let (_, eta_b) = top.interface();
    let eta = eta_b / options.exterior_ior;
    if !eta.is_finite() || eta <= 0.0 {
        return None;
    }
    let reflection =
        (1.0 - interface_transmission(view_direction[2].max(0.0), eta)).clamp(0.0, 1.0);
    Some([reflection; 3])
}

fn all_layers_smooth(stack: &LayerStack) -> bool {
    stack
        .layers()
        .iter()
        .all(|layer| layer.interface_roughness() <= 0.0)
}

fn white_furnace_applicable(stack: &LayerStack, options: &LayerStackValidationOptions) -> bool {
    let white_lambert = matches!(
        options.reference_substrate,
        Bsdf::Lambert { albedo } if albedo.to_array().iter().all(|channel| *channel >= 1.0 - 1e-4)
    );
    let lossless = stack.layers().iter().all(|layer| {
        let (absorption, thickness) = layer.medium();
        thickness <= 1e-6 || absorption.iter().all(|channel| *channel <= 1e-6)
    });
    // An absorbing exterior medium intentionally removes energy outside the
    // stack, so the scenario stops being a lossless white furnace.
    let exterior_lossless = stack
        .exterior_medium()
        .is_none_or(|exterior| !exterior.has_absorption());
    white_lambert && lossless && exterior_lossless
}

fn beer_applicable(stack: &LayerStack) -> bool {
    stack.layers().iter().any(|layer| {
        let (absorption, thickness) = layer.medium();
        absorption.iter().any(|channel| *channel > 1e-6) && thickness > 1e-6
    })
}

fn is_budget_error(error: &LayeredPathError) -> bool {
    matches!(
        error,
        LayeredPathError::EventBudgetExceeded | LayeredPathError::DrawBudgetExceeded
    )
}

fn skipped_directional_checks(
    reason: &str,
    required: bool,
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
) -> Vec<LayerStackValidationCheck> {
    let mut checks = Vec::new();
    checks.push(skipped_check("realtime_finite", required, reason));
    checks.extend(skipped_directional_checks_after_realtime(
        reason, required, stack, options,
    ));
    checks
}

fn skipped_directional_checks_after_realtime(
    reason: &str,
    required: bool,
    stack: &LayerStack,
    options: &LayerStackValidationOptions,
) -> Vec<LayerStackValidationCheck> {
    let white_required = required && white_furnace_applicable(stack, options);
    let white_reason = if white_furnace_applicable(stack, options) {
        reason
    } else {
        "not a lossless white-Lambert / zero-absorption scenario"
    };
    let beer_required = required && beer_applicable(stack);
    let beer_reason = if beer_applicable(stack) {
        reason
    } else {
        "no absorbing layer with positive thickness"
    };
    let tir_required = required && options.tir.is_some();
    let tir_reason = if options.tir.is_some() {
        reason
    } else {
        "no TIR scenario configured"
    };
    vec![
        skipped_check("white_furnace", white_required, white_reason),
        skipped_check("beer_absorption_trend", beer_required, beer_reason),
        skipped_check("reciprocity", required, reason),
        skipped_check("grazing_stability", required, reason),
        skipped_check("tir", tir_required, tir_reason),
        skipped_check("pt_comparison", required, reason),
    ]
}

fn skipped_check(id: &'static str, required: bool, summary: &str) -> LayerStackValidationCheck {
    make_check(
        id,
        LayerStackCheckStatus::Skipped,
        required,
        summary.to_owned(),
    )
}

fn make_check(
    id: &'static str,
    status: LayerStackCheckStatus,
    required: bool,
    summary: String,
) -> LayerStackValidationCheck {
    LayerStackValidationCheck {
        id,
        status,
        required,
        summary,
        measurements: Vec::new(),
        details: Vec::new(),
    }
}

fn check_measurement_value(check: &LayerStackValidationCheck, name: &str) -> Option<f32> {
    check
        .measurements
        .iter()
        .find(|measurement| measurement.name == name)
        .map(|measurement| measurement.value as f32)
}

fn measurement(
    name: &'static str,
    value: f64,
    threshold: Option<f64>,
    unit: &'static str,
) -> LayerStackValidationMeasurement {
    LayerStackValidationMeasurement {
        name,
        value: finite_f64(value),
        threshold: threshold.map(finite_f64),
        unit,
    }
}

fn issue(code: &'static str, message: String) -> LayerStackValidationIssue {
    LayerStackValidationIssue { code, message }
}

fn issue_code_for_check(id: &str) -> &'static str {
    match id {
        "compile_preview" => "compile_rejected",
        "compile_source_budget" => "source_blocked",
        "compile_budgets" => "compile_budget_exceeded",
        "ior_chain" => "ior_mismatch",
        "realtime_finite" => "realtime_response",
        "white_furnace" => "white_furnace_exceeded",
        "beer_absorption_trend" => "beer_trend_violation",
        "reciprocity" => "reciprocity_violation",
        "grazing_stability" => "grazing_violation",
        "tir" => "tir_violation",
        "pt_comparison" => "pt_mismatch",
        _ => "validation_failed",
    }
}

fn push_limited_details(details: &mut Vec<String>, errors: &[String]) {
    for error in errors.iter().take(8) {
        details.push(error.clone());
    }
    if errors.len() > 8 {
        details.push(format!("... {} more error(s)", errors.len() - 8));
    }
}

fn unit_suffix(unit: &str) -> String {
    if unit.is_empty() {
        String::new()
    } else {
        format!(" {unit}")
    }
}

fn finite_f32(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn finite_f64(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn json_issue(issue: &LayerStackValidationIssue) -> serde_json::Value {
    serde_json::json!({
        "code": issue.code,
        "message": issue.message,
    })
}

fn json_diagnostic(diagnostic: &CompileReportDiagnostic) -> serde_json::Value {
    serde_json::json!({
        "code": format!("{:?}", diagnostic.code),
        "decision": format!("{:?}", diagnostic.decision),
        "reason": diagnostic.reason,
        "nodes": diagnostic.nodes.len(),
    })
}

fn json_source_diagnostic(diagnostic: &LayerStackSourceDiagnostic) -> serde_json::Value {
    serde_json::json!({
        "version": diagnostic.version,
        "stage": format!("{:?}", diagnostic.stage),
        "code": format!("{:?}", diagnostic.code),
        "reason": diagnostic.reason,
        "limit_bytes": diagnostic.limit_bytes,
        "observed_bytes": diagnostic.observed_bytes,
    })
}

fn json_vec3(value: Option<[f32; 3]>) -> serde_json::Value {
    match value {
        Some(value) => serde_json::json!(value.map(finite_f32)),
        None => serde_json::Value::Null,
    }
}

fn json_direction(direction: ValidationDirection) -> serde_json::Value {
    serde_json::json!({
        "theta_degrees": finite_f32(direction.theta_degrees),
        "phi_degrees": finite_f32(direction.phi_degrees),
    })
}

fn json_measurement(measurement: &LayerStackValidationMeasurement) -> serde_json::Value {
    serde_json::json!({
        "name": measurement.name,
        "value": finite_f64(measurement.value),
        "threshold": measurement.threshold.map(finite_f64),
        "unit": measurement.unit,
    })
}

fn json_check(check: &LayerStackValidationCheck) -> serde_json::Value {
    serde_json::json!({
        "id": check.id,
        "status": check.status.as_str(),
        "required": check.required,
        "summary": check.summary,
        "measurements": check.measurements.iter().map(json_measurement).collect::<Vec<_>>(),
        "details": check.details,
    })
}

fn json_measurements(measurements: &LayerStackValidationMeasurements) -> serde_json::Value {
    serde_json::json!({
        "view_count": measurements.view_count,
        "light_count": measurements.light_count,
        "samples": measurements.samples.iter().map(|sample| {
            serde_json::json!({
                "view_index": sample.view_index,
                "light_index": sample.light_index,
                "view": json_direction(sample.view),
                "light": json_direction(sample.light),
                "realtime_brdf": json_vec3(sample.realtime_brdf),
                "reference_brdf": json_vec3(sample.reference_brdf),
                "reference_se": json_vec3(sample.reference_se),
                "finite": sample.finite,
                "nonnegative": sample.nonnegative,
            })
        }).collect::<Vec<_>>(),
        "view_energies": measurements.view_energies.iter().map(|view| {
            serde_json::json!({
                "view_index": view.view_index,
                "view": json_direction(view.view),
                "realtime_continuous_energy": json_vec3(Some(view.realtime_continuous_energy)),
                "reference_continuous_energy": json_vec3(view.reference_continuous_energy),
                "reference_se": json_vec3(view.reference_se),
                "delta_reflection": json_vec3(view.delta_reflection),
            })
        }).collect::<Vec<_>>(),
        "realtime_energy": json_vec3(measurements.realtime_energy),
        "reference_energy": json_vec3(measurements.reference_energy),
        "reference_energy_se": json_vec3(measurements.reference_energy_se),
        "reference_energy_source": measurements.reference_energy_source,
        "energy_ratio": json_vec3(measurements.energy_ratio),
        "relative_rms": measurements.relative_rms.map(|value| finite_f32(value) as f64),
        "relative_max": measurements.relative_max.map(|value| finite_f32(value) as f64),
        "max_abs_error": measurements.max_abs_error.map(|value| finite_f32(value) as f64),
        "reference_se_rms": measurements.reference_se_rms.map(|value| finite_f32(value) as f64),
        "reciprocity_max_asymmetry": measurements.reciprocity_max_asymmetry.map(|value| finite_f32(value) as f64),
        "grazing_max_value": measurements.grazing_max_value.map(|value| finite_f32(value) as f64),
        "tir_closed_max": measurements.tir_closed_max.map(|value| finite_f32(value) as f64),
        "tir_open_min": measurements.tir_open_min.map(|value| finite_f32(value) as f64),
        "beer_original_response": json_vec3(measurements.beer_original_response),
        "beer_doubled_response": json_vec3(measurements.beer_doubled_response),
        "beer_ratio": json_vec3(measurements.beer_ratio),
    })
}

struct RealtimeGridData {
    pixels: Vec<Option<[f32; 3]>>,
    complete: bool,
    nonfinite_count: usize,
    negative_count: usize,
    min_value: f32,
    max_abs: f32,
    errors: Vec<String>,
}

struct ReferenceGridData {
    pixels: Vec<Option<[f32; 3]>>,
    se: Vec<Option<[f32; 3]>>,
    errors: Vec<String>,
    budget_exhausted: bool,
}

#[derive(Clone, Copy)]
struct PtMetrics {
    rel_rms: f32,
    rel_max: f32,
    max_abs: f32,
    se_rms: f32,
    samples: usize,
}
