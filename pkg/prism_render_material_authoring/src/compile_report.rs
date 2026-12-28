//! Deterministic authoring diagnostics for §17.7 optical compilation.
//!
//! This module inspects immutable public compiler outputs. It neither compiles
//! shaders nor simplifies graphs. A successful report admits only the supplied
//! evidence against the named profile; it is not GPU validation or publication.
//! Source node ids remain diagnostic identities. Canonical edges and the IR
//! hash preserve ordered topology independently of those ids.

use std::collections::{BTreeMap, BTreeSet};

use prism_render_material::directional_parameters::DirectionalParameterLayout;
use prism_render_material::{
    ClosureSchemaId, OpticalBudget, OpticalCodegenError, OpticalCost, OpticalError,
    OpticalGraphHash, OpticalNodeId, OpticalOp, OpticalProgram, OPTICAL_IR_VERSION,
};

use crate::{MaterialArtifact, MaterialArtifactError, MaterialRuntimeResponse, SourceLocation};

mod collect;
mod diagnostics;
#[cfg(test)]
mod tests;

pub(crate) use collect::layered_transport_cost;

/// Version of this report's data contract, independent of the optical IR.
///
/// Version 4 adds the layered response structure resources
/// (`LayeredTransportOperations`, `LayeredTransportNodes`,
/// `LayeredTransportScopes`, `LayeredTerminalEvaluations`,
/// `LayeredLeafBranches`) taken from the compiled layered response. Inputs
/// without a layered program charge those resources `Known(0)`.
pub const COMPILE_REPORT_VERSION: u16 = 4;

/// Evidence behind a value. Unknown values never behave like zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompileObservation<T> {
    /// Exact structural count, public ABI size, or supplied source length.
    Known(T),
    /// Compiler cost model, rather than a hardware measurement.
    Estimated(T),
    /// The value cannot be established from the supplied inputs.
    Unknown(CompileUnknown),
}

/// Why evidence is absent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompileUnknown {
    /// This input (for example, an artifact) was not supplied.
    NotProvided,
    /// No GPU or reference measurement was supplied.
    NotMeasured,
    /// Public compiler metadata does not determine this quantity.
    NotDerivable,
    /// Compilation failed before this quantity became available.
    CompilationFailed,
    /// Checked arithmetic could not represent the quantity.
    Overflow,
}

/// Explicit device/pass capabilities; profiles must opt in individually.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CompileCapability {
    /// Existing single Lit/OpenPBR surface program.
    SurfaceFastPath,
    /// Existing non-default response/composition plan.
    ExistingResponsePlan,
    /// Static optical response source can be consumed by the target.
    StaticOpticalProgram,
    /// The target validates and consumes a versioned runtime optical span.
    RuntimeOpticalParameters,
    /// Schema-aware parameter interpolation.
    ParameterBlend,
    /// Area-fraction optical response mixture.
    Mix,
    /// Ordered interface/medium composition.
    OrderedLayer,
    /// Shared geometric coverage semantics.
    Coverage,
    /// Existing Material-VT texture rows can be consumed by the target.
    MaterialVt,
}

/// Quantities with distinct units and evidence. No field denotes frame time
/// unless its name explicitly says so.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CompileResource {
    /// Reachable optical IR nodes.
    OpticalNodes,
    /// Ordered dependency edges in the optical IR.
    OpticalEdges,
    /// Maximum dependency depth reported by OpticalCost.
    OpticalDepth,
    /// IR parameter-word estimate; not the serialized parameter layout.
    OpticalParameterWords,
    /// Parameter-word estimate multiplied by four; not GPU residency.
    OpticalParameterBytesEstimate,
    /// Exact serialized optical parameter span length, including its header.
    /// Excludes the base surface block, allocator alignment and COW copies.
    RuntimeOpticalParameterWords,
    /// Exact span byte length; this is neither residency nor a GPU measurement.
    RuntimeOpticalParameterBytes,
    /// Independently sampled terminal slots in the frozen runtime layout.
    RuntimeOpticalTerminals,
    /// Layer-owned texture rows, excluding the base prefix. This is a resource
    /// count, not a measured or estimated number of shader texture fetches.
    LayerTextureRows,
    /// Bindings reserved by OpticalCost; excludes opaque terminal internals.
    OpticalReservedTextureBindings,
    /// IR instruction cost units; not machine instructions.
    OpticalInstructionCost,
    /// Contexts in the canonical smooth-interface lowering plan. These are
    /// structural counts before backend optimization, not hardware work/timing.
    DirectionalContexts,
    /// Response operations after specializing shared nodes by interface path.
    DirectionalEvaluations,
    /// Terminal BSDF evaluations in that plan; texture sampling stays shared.
    DirectionalTerminalEvaluations,
    /// Evaluation operations of the compiled layered response (terminals,
    /// parameter blends, mixes, coverage and ordered layer interfaces).
    LayeredTransportOperations,
    /// Directional transport nodes of the compiled layered response.
    LayeredTransportNodes,
    /// Interface-path contexts expanded by the compiled layered response.
    LayeredTransportScopes,
    /// Terminal evaluations executed by the compiled layered response.
    LayeredTerminalEvaluations,
    /// Maximum product of rough branch counts along one layered optical path.
    LayeredLeafBranches,
    /// Distinct reachable terminal nodes; not BSDF lobes or active closures.
    TerminalNodes,
    /// Distinct ordered Layer operations in the reachable DAG.
    LayerNodes,
    /// Maximum simultaneously active closures (requires lowering evidence).
    MaximumActiveClosures,
    /// Expanded backend instructions (requires backend compiler evidence).
    ExpandedInstructions,
    /// Texture fetches per evaluation, including terminal internals.
    TextureQueries,
    /// VT page-table queries per evaluation.
    VtQueries,
    /// Published material texture rows, including a baked procedural row.
    TextureRows,
    /// Texture row count times the public GpuMaterialTexture ABI size.
    TextureRowBytes,
    /// Size of the public GpuSurfaceParameters block, excluding heaps.
    SurfaceParameterBytes,
    /// Sum of complete mip payload lengths per authored source binding.
    /// Shared sources are counted per binding, not as unique allocations.
    SourceTextureBytes,
    /// UTF-8 bytes in the supplied optical function body, excluding linker ABI.
    OpticalSourceBytes,
    /// UTF-8 bytes in the independent geometry-coverage body, excluding linker ABI.
    OpticalCoverageSourceBytes,
    /// Lowered temporary values, unavailable from OpticalCost.
    TemporaryValues,
    /// Actual persistent device allocations, including owners and alignment.
    PersistentGpuBytes,
    /// Actual transient device allocations.
    TransientGpuBytes,
    /// GPU timestamp duration in nanoseconds; never CPU wall time.
    GpuTimeNanoseconds,
    /// Hardware register usage.
    Registers,
    /// Hardware spill bytes.
    SpillBytes,
}

/// Caller-owned target policy. There are no guessed backend/device tiers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileReportProfile {
    /// Stable, caller-versioned target/pass identity.
    pub identity: String,
    /// All six OpticalCost limits are rechecked for this target.
    pub optical_budget: OpticalBudget,
    /// Explicitly available semantics for this target/pass.
    pub capabilities: BTreeSet<CompileCapability>,
    /// Exact terminal schema identities supported by this target/pass.
    pub schemas: BTreeSet<ClosureSchemaId>,
    /// Additional finite limits. For IR resources the stricter limit wins.
    /// A constrained unknown quantity makes admission incomplete.
    pub limits: BTreeMap<CompileResource, u64>,
    /// Versioned approximation rules approved for this target/pass.
    pub approved_approximations: BTreeSet<String>,
}

impl CompileReportProfile {
    /// Creates a fail-closed profile with no supported capabilities or schemas.
    #[must_use]
    pub fn new(identity: impl Into<String>, optical_budget: OpticalBudget) -> Self {
        Self {
            identity: identity.into(),
            optical_budget,
            capabilities: BTreeSet::new(),
            schemas: BTreeSet::new(),
            limits: BTreeMap::new(),
            approved_approximations: BTreeSet::new(),
        }
    }
}

/// Qualified authoring identity supplied by the frontend that created the IR.
/// The report does not invent a MaterialX node name from an optical integer id.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileReportSource {
    /// Stable document/asset identity.
    pub document: String,
    /// Containing graph identity.
    pub graph: String,
    /// Author node or stable layer identity.
    pub node: String,
    /// XML position, if the frontend retained it.
    pub location: Option<SourceLocation>,
}

/// A source reference in a diagnostic, including pre-admission failures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileNodeReference {
    /// Original diagnostic id; never used as a semantic hash.
    pub node: OpticalNodeId,
    /// Canonical index if this node belongs to an admitted program.
    pub canonical_index: Option<usize>,
    /// Exact frontend mapping, if supplied.
    pub source: Option<CompileReportSource>,
}

/// One ordered input edge. Layer inputs retain top/bottom/interface/medium.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileReportEdge {
    /// Semantic input slot.
    pub input: &'static str,
    /// Dependency's index in CompileReport::nodes.
    pub node: usize,
}

/// One reachable node in the compiler's dependency-first order.
#[derive(Clone, Debug, PartialEq)]
pub struct CompileReportNode {
    /// Original node and optional authoring location.
    pub source: CompileNodeReference,
    /// Exact admitted operation, including constants and terminal content key.
    pub operation: OpticalOp,
    /// Canonical dependency indices in semantic slot order.
    pub inputs: Vec<CompileReportEdge>,
    /// Terminal or ParameterBlend schema. Composed responses have no schema.
    pub schema: Option<ClosureSchemaId>,
}

/// Approximation evidence supplied by the compiler that actually selected it.
/// An empty list is not proof that a response is physically exact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileApproximation {
    /// Stable versioned rule identity checked against the target profile.
    pub rule: String,
    /// What was approximated and why.
    pub reason: String,
    /// Exact affected optical nodes. Empty means material-wide.
    pub nodes: Vec<OpticalNodeId>,
    /// Caller-supplied reference/measurement evidence; absent means unmeasured.
    /// This text is not interpreted as a numeric acceptance threshold.
    pub error_evidence: Option<String>,
}

/// An author-approved replacement identity, retained for the asset selector.
/// Presence never admits an over-budget original or compiles the replacement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileFallback {
    /// Qualified replacement asset identity and revision.
    pub asset: String,
    /// Explicit author/compiler reason for offering this replacement.
    pub reason: String,
}

/// Immutable compilation evidence; failed compilation is reportable too.
#[derive(Clone, Copy, Debug)]
pub enum CompileReportInput<'a> {
    /// Standalone admitted optical program plus its codegen result.
    /// `Ok(None)` is inspection before codegen, not a publishable program.
    Optical {
        /// Admitted IR.
        program: &'a OpticalProgram,
        /// Exact static source result for this program and resolver snapshot.
        source: Result<Option<&'a str>, &'a OpticalCodegenError>,
    },
    /// Admitted optical program together with the bound directional response
    /// and coverage bodies and the compiled runtime parameter layout.
    ///
    /// This is the inspection input for a preview that ran the production
    /// code generators: the report charges the exact source lengths and
    /// runtime parameter shape that publishing the artifact will carry, and
    /// a code-generation failure is reported as `CodegenRejected`.
    OpticalSources {
        /// Admitted IR.
        program: &'a OpticalProgram,
        /// Bound directional response body result, or `None` when response
        /// generation was not attempted because an earlier stage failed.
        response: Option<Result<Option<&'a str>, &'a OpticalCodegenError>>,
        /// Bound directional coverage body result, or `None` when coverage
        /// generation was not attempted because an earlier stage failed.
        coverage: Option<Result<Option<&'a str>, &'a OpticalCodegenError>>,
        /// Runtime parameter layout result, or `Ok(None)` when layout
        /// compilation was not attempted. `Err` charges unknown runtime
        /// parameter costs and records the exact code generator error.
        layout: Result<Option<&'a DirectionalParameterLayout>, &'a OpticalCodegenError>,
    },
    /// Artifact and the corresponding production compilation result.
    Artifact {
        /// Immutable authoring artifact.
        artifact: &'a MaterialArtifact,
        /// Result from compile_runtime_response[_with_optical_resolver].
        response: Result<&'a MaterialRuntimeResponse, &'a MaterialArtifactError>,
    },
    /// Failure before an OpticalProgram could be admitted.
    Rejected(&'a OpticalError),
}

/// Inputs for the pure compile_report API. No global state or clocks are read.
#[derive(Clone, Debug)]
pub struct CompileReportRequest<'a> {
    /// Compilation result to inspect.
    pub input: CompileReportInput<'a>,
    /// Explicit target/pass policy.
    pub profile: &'a CompileReportProfile,
    /// Frontend mapping; map iteration order cannot affect the report.
    pub sources: BTreeMap<OpticalNodeId, CompileReportSource>,
    /// Only rules actually selected by the producing compiler belong here.
    pub approximations: Vec<CompileApproximation>,
    /// Optional approved alternative; no automatic substitution occurs.
    pub fallback: Option<CompileFallback>,
}

impl<'a> CompileReportRequest<'a> {
    /// Creates a request with no guessed locations, approximations or fallback.
    #[must_use]
    pub fn new(input: CompileReportInput<'a>, profile: &'a CompileReportProfile) -> Self {
        Self {
            input,
            profile,
            sources: BTreeMap::new(),
            approximations: Vec::new(),
            fallback: None,
        }
    }
}

/// Actual compilation path; a single optical terminal is still a static
/// program unless the producing compiler proves and performs a reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompilePath {
    /// Existing default Lit surface program with no optical program.
    SurfaceFastPath,
    /// Existing custom/NPR/Unlit/composite response plan, without optical IR.
    ExistingResponsePlan,
    /// Admitted optical IR, even if codegen or target admission later fails.
    StaticOpticalProgram,
    /// No compiled path could be established.
    Unavailable,
}

/// Result of checking one finite resource limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompileBudgetStatus {
    /// The exact count or declared compiler estimate fits.
    WithinLimit,
    /// The count or estimate exceeds the configured limit.
    Exceeded,
    /// Evidence is missing; this check cannot admit the target.
    Unverified,
}

/// A reproducible target budget decision with its units and evidence intact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileBudgetDecision {
    /// Quantity under test.
    pub resource: CompileResource,
    /// Effective target limit (minimum of overlapping constraints).
    pub limit: u64,
    /// Exact same observation retained in CompileReport::costs.
    pub observation: CompileObservation<u64>,
    /// Outcome, never treating missing evidence as zero.
    pub status: CompileBudgetStatus,
}

/// Stable diagnostic categories for UI/CLI consumers.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CompileReportDiagnosticCode {
    /// Invalid target policy or metadata.
    InvalidMetadata,
    /// IR construction/admission failed.
    OpticalRejected,
    /// Artifact construction/compilation failed.
    ArtifactRejected,
    /// Static source lowering failed.
    CodegenRejected,
    /// Required static source was not supplied.
    MissingOpticalSource,
    /// Artifact, record and normalized response do not describe one snapshot.
    InconsistentArtifact,
    /// Target lacks a required semantic capability.
    MissingCapability,
    /// Target has not declared support for the terminal schema.
    UnsupportedSchema,
    /// A finite count/estimate exceeds its target limit.
    BudgetExceeded,
    /// A finite budget cannot be verified from the available evidence.
    BudgetUnverified,
    /// An actual selected approximation and its reason.
    Approximation,
    /// The target has not approved a selected approximation rule.
    UnapprovedApproximation,
    /// An admitted optical program was proven equivalent to one OpenPBR
    /// Surface and the response uses the existing single-block fast path.
    OpenPbrReductionApplied,
    /// The artifact configures OpenPBR reduction but this program remains
    /// layered/directional; the reason carries the stable reduction rule code.
    OpenPbrReductionRetained,
    /// Automatic reference validation did not authorize publication: the
    /// recorded validation failed, is missing, or is stale for the current
    /// revision. Declared last so the deterministic category order keeps
    /// appending a publish-gate diagnostic after every existing code.
    ValidationNotAuthorized,
}

/// Overall evidence-based decision. This never authorizes publication itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompileDecision {
    /// All declared capabilities, schemas, rules and finite budgets pass.
    Admitted,
    /// No known rejection, but source or constrained cost evidence is missing.
    Incomplete,
    /// At least one explicit compiler/metadata/target rejection.
    Rejected,
}

/// One explanation with exact affected nodes where the public API permits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileReportDiagnostic {
    /// Stable category.
    pub code: CompileReportDiagnosticCode,
    /// Effect on the overall decision; Admitted denotes informational evidence.
    pub decision: CompileDecision,
    /// Specific compiler error, missing capability or approximation reason.
    pub reason: String,
    /// Sources, or empty when the upstream error exposes no node identity.
    pub nodes: Vec<CompileNodeReference>,
}

/// Reproducible, inspectable compile report. Collections have stable order;
/// no timestamps, runtime handles, guessed timings or allocator sizes appear.
#[derive(Clone, Debug, PartialEq)]
pub struct CompileReport {
    /// Report contract version.
    pub version: u16,
    /// IR hash/operation contract version.
    pub optical_ir_version: u16,
    /// Generated canonical surface schema version from the runtime crate.
    pub surface_schema_version: u32,
    /// Material ABI version from the same runtime crate.
    pub material_abi_version: u32,
    /// Exact policy against which this report was evaluated.
    pub profile: CompileReportProfile,
    /// Actual selected compilation path.
    pub path: CompilePath,
    /// Exact existing response plan when an artifact compilation succeeded.
    pub response_plan: Option<prism_render_material::ShadingPlan>,
    /// Canonical IR identity; not a complete shader package/cache identity.
    pub topology_hash: Option<OpticalGraphHash>,
    /// Canonical root index.
    pub root: Option<usize>,
    /// Dependency-first topology, including ordered layers and schema identity.
    pub nodes: Vec<CompileReportNode>,
    /// Sorted unique terminal schema identities.
    pub schemas: BTreeSet<ClosureSchemaId>,
    /// Verbatim public IR cost model, if admission succeeded.
    pub optical_cost: Option<OpticalCost>,
    /// Counts, compiler estimates and explicit unknown/unmeasured quantities.
    pub costs: BTreeMap<CompileResource, CompileObservation<u64>>,
    /// Sorted required semantic capabilities, with unsupported uses diagnosed.
    pub required_capabilities: BTreeSet<CompileCapability>,
    /// Sorted resource decisions; missing constrained evidence stays unverified.
    pub budgets: Vec<CompileBudgetDecision>,
    /// Rule identities and supplied error evidence, sorted independently of input.
    pub approximations: Vec<CompileApproximation>,
    /// Approved replacement identity, if supplied. Original decision is retained.
    pub fallback: Option<CompileFallback>,
    /// Stable diagnostics in category/source/reason order.
    pub diagnostics: Vec<CompileReportDiagnostic>,
    /// Rejection takes precedence over incomplete evidence.
    pub decision: CompileDecision,
}

/// Inspect a compiler result and evaluate the explicit target profile.
///
/// Call this after the production compiler has selected its program and rules.
/// It does not invoke resolvers, alter topology, approve approximations, choose
/// a replacement, or manufacture measurements. For an unsuccessful compile,
/// pass the error via CompileReportInput so its source identity is retained.
#[must_use]
pub fn compile_report(request: CompileReportRequest<'_>) -> CompileReport {
    let mut report = CompileReport {
        version: COMPILE_REPORT_VERSION,
        optical_ir_version: OPTICAL_IR_VERSION,
        surface_schema_version: prism_render_material::SURFACE_SCHEMA_VERSION,
        material_abi_version: prism_render_material::MATERIAL_ABI_VERSION,
        profile: request.profile.clone(),
        path: CompilePath::Unavailable,
        response_plan: None,
        topology_hash: None,
        root: None,
        nodes: Vec::new(),
        schemas: BTreeSet::new(),
        optical_cost: None,
        costs: collect::unknown_costs(),
        required_capabilities: BTreeSet::new(),
        budgets: Vec::new(),
        approximations: request.approximations.clone(),
        fallback: request.fallback.clone(),
        diagnostics: Vec::new(),
        decision: CompileDecision::Admitted,
    };
    collect::collect_input(&mut report, &request);
    diagnostics::evaluate(&mut report, &request);
    report
}

impl MaterialArtifact {
    /// Compile the runtime-bound directional path and report its actual packed
    /// optical span against the target policy. Compiler errors and successful
    /// outputs are preserved; callers enforce `report.decision` before publish.
    /// Residency, texture fetches and GPU duration still need separate evidence.
    #[must_use]
    pub fn compile_runtime_response_with_bound_directional_report(
        &self,
        handle: prism_render_architecture::abi::GenerationalHandle,
        revision: u64,
        resolver: &impl prism_render_material::directional_codegen::DirectionalOpticalResolver,
        profile: &CompileReportProfile,
    ) -> (
        Result<MaterialRuntimeResponse, MaterialArtifactError>,
        CompileReport,
    ) {
        let result = self
            .compile_runtime_response_with_bound_directional_resolver(handle, revision, resolver);
        let report = compile_report(CompileReportRequest::new(
            CompileReportInput::Artifact {
                artifact: self,
                response: result.as_ref(),
            },
            profile,
        ));
        (result, report)
    }

    /// Compile through the existing production resolver entry and return its
    /// original result together with a deterministic target report.
    ///
    /// The compiler error is returned unchanged, including failures before an
    /// optical program or source exists. A report rejection does not rewrite a
    /// successful compiler result: callers must inspect `report.decision` when
    /// enforcing target admission. Unmeasured GPU metrics remain unmeasured.
    ///
    /// This convenience entry has no frontend source map or selected rule
    /// metadata. Call [`compile_report`] with a [`CompileReportRequest`] when
    /// the producing compiler has such evidence to attach.
    #[must_use]
    pub fn compile_runtime_response_with_report<
        R: prism_render_material::OpticalTerminalResolver,
    >(
        &self,
        handle: prism_render_architecture::abi::GenerationalHandle,
        revision: u64,
        resolver: &R,
        profile: &CompileReportProfile,
    ) -> (
        Result<MaterialRuntimeResponse, MaterialArtifactError>,
        CompileReport,
    ) {
        let result =
            self.compile_runtime_response_with_optical_resolver(handle, revision, resolver);
        let report = compile_report(CompileReportRequest::new(
            CompileReportInput::Artifact {
                artifact: self,
                response: result.as_ref(),
            },
            profile,
        ));
        (result, report)
    }
}
