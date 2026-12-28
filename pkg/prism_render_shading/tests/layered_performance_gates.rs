#![allow(missing_docs)]
//! Deterministic, GPU-free gates for layered optical transport: a structural
//! cost regression, a portable CPU sampling + percentile evidence contract, and
//! relative performance budgets that always hold for wide defaults.
//!
//! The evidence artifact is a text record of *raw* per-sample nanoseconds plus
//! the deterministic structural cost of the compiled response. Percentiles are
//! never trusted from the artifact: [`LayeredPerfEvidence::recompute_percentiles`]
//! derives them from the raw samples and [`LayeredPerfEvidence::validate_against`]
//! rejects any record whose derived percentiles or structural cost disagrees with
//! an independently compiled response. A summary-only record is rejected
//! outright, so a capture cannot claim a percentile it never measured.
//!
//! Performance budgets are *relative* and normalized per terminal evaluation,
//! so a slower or noisier machine does not fail the gate. Absolute nanosecond
//! bounds exist only as opt-in env overrides. Structural counts (operations,
//! transport nodes/scopes, terminal evaluations, leaf branches) are exact and
//! clock-free: they are the part of this gate that must never regress.
//!
//! Env overrides (all optional, parsed by [`LayeredPerfLimits::from_env`]):
//!
//! * `PRISM_LAYERED_P50_RATIO_MAX` — ns per terminal evaluation relative to the
//!   smooth single layer baseline (default `8.0`).
//! * `PRISM_LAYERED_P99_P50_RATIO_MAX` — p99 over p50 within one capture
//!   (default `200.0`). This only catches a pathological distribution: a
//!   shared machine can stall a single 64-round sample for milliseconds, so the
//!   bound is deliberately far above the ~15x spread observed under load.
//! * `PRISM_LAYERED_INTEGRATE_OVERHEAD_MAX` — per-sample cost of
//!   `integrate_direct_samples` over `evaluate_direct` (default `4.0`).
//! * `PRISM_LAYERED_<WORKLOAD>_P50_RATIO_MAX`,
//!   `PRISM_LAYERED_<WORKLOAD>_P50_MAX_NS`,
//!   `PRISM_LAYERED_<WORKLOAD>_P99_MAX_NS` — per-workload overrides; the
//!   absolute bounds apply only when set.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    hint::black_box,
    time::Instant,
};

use prism_render_material::{
    directional_codegen::{
        compile_directional_optical_response_body, DirectionalOpticalTerminal,
    },
    directional_parameters::DirectionalParameterBlock,
    directional_transport::{
        linear_layer_stack, DirectionalTransportPlan, TransportOp, MAX_EXPANDED_SCOPES,
        MAX_LEAF_BRANCHES, MAX_STATIC_EXPANDED_NODES,
    },
    response_source::MAX_RESPONSE_BODY_BYTES,
    rough_transport::ROUGH_LOBE_COUNT,
    ClosureSchemaId, GpuSurfaceParameters, OpticalGraphBuilder, OpticalNodeId, OpticalOp,
    OpticalProgram,
};
use prism_render_shading::{
    layered::{
        CompiledLayeredResponse, LayeredEvaluationError, LayeredShadingContext,
        LayeredSurfaceProvider, LayeredTerminal, LayeredTransportCost, LayeredWorkspace,
    },
    response_output::ResponseOutput,
    DirectLightSample, LobeSampleBudget, ShadingFrame, ShadingQuality, SurfaceSample,
};

/// Evidence schema version. A record with any other value is rejected.
const PERF_SCHEMA: &str = "prism-layered-perf-v1";
/// Capture producer. Records from another producer are rejected.
const PERF_PRODUCER: &str = "prism_layered_cpu_direct_sample_v1";
/// Capture scope: a CPU, direct-sample evaluation of a compiled layered
/// response. No GPU timing may ever be folded into this artifact.
const PERF_CAPTURE_SCOPE: &str = "cpu_layered_direct_sample";
/// One shading point per capture: the workload is fully static, so the capture
/// resolution is fixed and deterministic.
const SHADING_POINTS: u32 = 1;
/// A percentile below this many raw samples is not evidence.
const MIN_SAMPLES: usize = 32;
/// Wide default stack ratio; the smooth single layer is the `1.0` baseline.
const DEFAULT_P50_RATIO_MAX: f64 = 8.0;
/// Wide default p99/p50 spread for a short CPU capture. The gate must survive a
/// shared, contended machine: a millisecond scheduler stall inside one round
/// can otherwise dominate the tail of a 64-round capture.
const DEFAULT_P99_P50_RATIO_MAX: f64 = 200.0;
/// Wide default per-sample overhead of the integrating entry point.
const DEFAULT_INTEGRATE_OVERHEAD_MAX: f64 = 4.0;
/// Untimed warmup calls before a capture starts sampling.
const WARMUP_CALLS: usize = 64;
/// Sampled rounds per capture.
const ROUNDS: usize = 64;
/// `evaluate_direct` calls averaged into one sample.
const CALLS_PER_ROUND: usize = 8;
/// Analytic lights integrated by one `integrate_direct_samples` call.
const LIGHT_COUNT: usize = 8;
/// Expansion budget used by production compilation.
const TRANSPORT_BUDGET: usize = 64 * 1024;

/// A representative layered program whose structural cost and CPU cost are
/// gated. Labels are part of the evidence contract and must stay stable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Workload {
    /// Two smooth terminals joined by one layer: the `1.0` baseline stack.
    SmoothSingleLayer,
    /// The same stack with one rough interface, which branches per GGX lobe.
    RoughSingleLayer,
    /// Two nested layers over three terminals: a linear stack of depth two.
    TwoLayerStack,
    /// Three nested layers over four terminals: a linear stack of depth three.
    ThreeLayerStack,
    /// Two independent rough layers mixed by area: the general-DAG static
    /// fallback rather than a runtime layer loop.
    StaticFallbackDag,
}

impl Workload {
    /// Every gated workload, baseline first.
    const ALL: [Self; 5] = [
        Self::SmoothSingleLayer,
        Self::RoughSingleLayer,
        Self::TwoLayerStack,
        Self::ThreeLayerStack,
        Self::StaticFallbackDag,
    ];

    /// Stable kebab-case label used in the artifact and in env override keys.
    const fn label(self) -> &'static str {
        match self {
            Self::SmoothSingleLayer => "smooth-single-layer",
            Self::RoughSingleLayer => "rough-single-layer",
            Self::TwoLayerStack => "two-layer-stack",
            Self::ThreeLayerStack => "three-layer-stack",
            Self::StaticFallbackDag => "static-fallback-dag",
        }
    }

    /// Env key prefix shared by every per-workload override.
    fn env_prefix(self) -> String {
        format!(
            "PRISM_LAYERED_{}",
            self.label().replace('-', "_").to_uppercase()
        )
    }

    /// Resolves a label back to a workload. Unknown labels are rejected.
    fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|item| item.label() == label)
    }

    /// Linear stacks are lowered to a runtime layer loop; the mixed rough DAG
    /// is lowered to a bounded static expansion.
    const fn is_linear(self) -> bool {
        !matches!(self, Self::StaticFallbackDag)
    }

    /// Number of terminal surface closures in the program.
    const fn terminal_count(self) -> usize {
        match self {
            Self::SmoothSingleLayer | Self::RoughSingleLayer => 2,
            Self::TwoLayerStack => 3,
            Self::ThreeLayerStack | Self::StaticFallbackDag => 4,
        }
    }

    /// Number of ordered layer operations in the program.
    const fn layer_count(self) -> usize {
        match self {
            Self::SmoothSingleLayer | Self::RoughSingleLayer => 1,
            Self::TwoLayerStack => 2,
            Self::ThreeLayerStack => 3,
            Self::StaticFallbackDag => 2,
        }
    }

    /// Number of area-fraction mixes in the program.
    const fn mix_count(self) -> usize {
        match self {
            Self::StaticFallbackDag => 1,
            _ => 0,
        }
    }

    /// Structural operations implied by construction: terminals + layers + mixes.
    /// Independent of both the transport plan and the compiled response.
    const fn expected_operations(self) -> usize {
        self.terminal_count() + self.layer_count() + self.mix_count()
    }

    /// Builds the admitted optical program for this workload.
    fn build(self) -> OpticalProgram {
        match self {
            Self::SmoothSingleLayer => {
                let mut builder = OpticalGraphBuilder::new();
                let schema = ClosureSchemaId::new(1);
                let top = builder.surface_with_content_hash(schema, 1).unwrap();
                let bottom = builder.surface_with_content_hash(schema, 2).unwrap();
                let interface = builder.interface(1.0, 1.4).unwrap();
                let medium = builder.medium([0.2, 0.15, 0.1], 0.6).unwrap();
                let root = builder.layer(top, bottom, interface, medium).unwrap();
                builder.finish(root, Default::default()).unwrap()
            }
            Self::RoughSingleLayer => {
                let mut builder = OpticalGraphBuilder::new();
                let schema = ClosureSchemaId::new(1);
                let top = builder.surface_with_content_hash(schema, 1).unwrap();
                let bottom = builder.surface_with_content_hash(schema, 2).unwrap();
                let interface = builder.rough_interface(1.0, 1.4, 0.5).unwrap();
                let medium = builder.medium([0.2, 0.15, 0.1], 0.6).unwrap();
                let root = builder.layer(top, bottom, interface, medium).unwrap();
                builder.finish(root, Default::default()).unwrap()
            }
            Self::TwoLayerStack => {
                let mut builder = OpticalGraphBuilder::new();
                let schema = ClosureSchemaId::new(1);
                let top = builder.surface_with_content_hash(schema, 1).unwrap();
                let middle = builder.surface_with_content_hash(schema, 2).unwrap();
                let bottom = builder.surface_with_content_hash(schema, 3).unwrap();
                let first_interface = builder.interface(1.0, 1.4).unwrap();
                let first_medium = builder.medium([0.2, 0.15, 0.1], 0.4).unwrap();
                let first = builder
                    .layer(middle, bottom, first_interface, first_medium)
                    .unwrap();
                let second_interface = builder.interface(1.4, 1.0).unwrap();
                let second_medium = builder.medium([0.1, 0.2, 0.15], 0.3).unwrap();
                let root = builder
                    .layer(top, first, second_interface, second_medium)
                    .unwrap();
                builder.finish(root, Default::default()).unwrap()
            }
            Self::ThreeLayerStack => {
                let mut builder = OpticalGraphBuilder::new();
                let schema = ClosureSchemaId::new(1);
                let top = builder.surface_with_content_hash(schema, 1).unwrap();
                let middle_a = builder.surface_with_content_hash(schema, 2).unwrap();
                let middle_b = builder.surface_with_content_hash(schema, 3).unwrap();
                let bottom = builder.surface_with_content_hash(schema, 4).unwrap();
                let first_interface = builder.interface(1.0, 1.4).unwrap();
                let first_medium = builder.medium([0.2, 0.15, 0.1], 0.4).unwrap();
                let first = builder
                    .layer(middle_b, bottom, first_interface, first_medium)
                    .unwrap();
                let second_interface = builder.interface(1.4, 1.5).unwrap();
                let second_medium = builder.medium([0.1, 0.2, 0.15], 0.35).unwrap();
                let second = builder
                    .layer(middle_a, first, second_interface, second_medium)
                    .unwrap();
                let third_interface = builder.interface(1.5, 1.0).unwrap();
                let third_medium = builder.medium([0.15, 0.1, 0.2], 0.25).unwrap();
                let root = builder
                    .layer(top, second, third_interface, third_medium)
                    .unwrap();
                builder.finish(root, Default::default()).unwrap()
            }
            Self::StaticFallbackDag => {
                let mut builder = OpticalGraphBuilder::new();
                let schema = ClosureSchemaId::new(1);
                let top_a = builder.surface_with_content_hash(schema, 1).unwrap();
                let bottom_a = builder.surface_with_content_hash(schema, 2).unwrap();
                let top_b = builder.surface_with_content_hash(schema, 3).unwrap();
                let bottom_b = builder.surface_with_content_hash(schema, 4).unwrap();
                let interface_a = builder.rough_interface(1.0, 1.5, 0.45).unwrap();
                let interface_b = builder.rough_interface(1.5, 1.0, 0.65).unwrap();
                let medium_a = builder.medium([0.1, 0.2, 0.3], 0.25).unwrap();
                let medium_b = builder.medium([0.05, 0.1, 0.2], 0.15).unwrap();
                let layer_a = builder
                    .layer(top_a, bottom_a, interface_a, medium_a)
                    .unwrap();
                let layer_b = builder
                    .layer(top_b, bottom_b, interface_b, medium_b)
                    .unwrap();
                let weight = builder.scalar(0.35).unwrap();
                let root = builder.mix(layer_a, layer_b, weight).unwrap();
                builder.finish(root, Default::default()).unwrap()
            }
        }
    }
}

/// The evaluation entry point a capture exercises.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CaptureMode {
    /// One light sample per timed call.
    EvaluateDirect,
    /// One call integrates `per_call` analytic light samples.
    IntegrateSamples { per_call: u32 },
}

impl CaptureMode {
    /// Storage label, without the light count.
    const fn label(self) -> &'static str {
        match self {
            Self::EvaluateDirect => "evaluate_direct",
            Self::IntegrateSamples { .. } => "integrate_direct_samples",
        }
    }

    /// Artifact value: the label, plus the integrated light count when sampled.
    fn serialized(self) -> String {
        match self {
            Self::EvaluateDirect => self.label().to_owned(),
            Self::IntegrateSamples { per_call } => format!("{}/{}", self.label(), per_call),
        }
    }

    /// Resolves an artifact mode value. Unknown modes are rejected.
    fn parse(value: &str) -> Option<Self> {
        match value {
            "evaluate_direct" => Some(Self::EvaluateDirect),
            other => {
                let (label, count) = other.split_once('/')?;
                if label != "integrate_direct_samples" {
                    return None;
                }
                Some(Self::IntegrateSamples {
                    per_call: count.parse().ok()?,
                })
            }
        }
    }

    /// Timed calls per sampled round.
    const fn calls_per_round(self) -> usize {
        match self {
            Self::EvaluateDirect => CALLS_PER_ROUND,
            Self::IntegrateSamples { .. } => 1,
        }
    }

    /// Light samples evaluated by one timed call.
    const fn samples_per_call(self) -> usize {
        match self {
            Self::EvaluateDirect => 1,
            Self::IntegrateSamples { per_call } => per_call as usize,
        }
    }
}

/// Nearest-rank percentiles over the raw per-sample nanoseconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Percentiles {
    p50: u64,
    p95: u64,
    p99: u64,
}

/// Derives nearest-rank percentiles from raw samples, `None` for no samples.
fn percentiles_from_samples(samples: &[u64]) -> Option<Percentiles> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let nearest_rank = |percent: u64| {
        // rank = ceil(n * percent / 100), then index rank - 1.
        let rank = (sorted.len() as u64 * percent + 99) / 100;
        let index = rank.max(1) as usize - 1;
        sorted[index.min(sorted.len() - 1)]
    };
    Some(Percentiles {
        p50: nearest_rank(50),
        p95: nearest_rank(95),
        p99: nearest_rank(99),
    })
}

/// Rejection reasons of the layered performance evidence contract.
#[derive(Clone, Debug, PartialEq)]
enum LayeredPerfError {
    /// A line is not `key,value`.
    Malformed(String),
    /// A required key is absent.
    MissingField(&'static str),
    /// A key is not part of the schema.
    UnknownField(String),
    /// The record stores a summary where raw samples are required.
    SummaryOnly(String),
    /// The schema version does not match this producer.
    SchemaMismatch(String),
    /// The producer is not this CPU capture.
    ProducerMismatch(String),
    /// The capture scope is not a CPU direct-sample capture.
    CaptureScopeMismatch(String),
    /// The workload label is not a gated workload.
    UnknownWorkload(String),
    /// The capture mode is not a gated entry point.
    UnknownMode(String),
    /// The capture resolution disagrees with the fixed single-point capture.
    ResolutionMismatch { found: u32, expected: u32 },
    /// Too few raw samples to state a percentile.
    TooFewSamples { found: usize, minimum: usize },
    /// Stored percentiles disagree with the raw samples.
    PercentileMismatch {
        stored: Percentiles,
        recomputed: Percentiles,
    },
    /// A structural count disagrees with the compiled response.
    CostMismatch {
        field: &'static str,
        stored: u64,
        actual: u64,
    },
    /// The recorded source size disagrees with the recompiled source.
    SourceBytesMismatch { stored: usize, actual: usize },
    /// The generated response body exceeds the executable source budget.
    SourceTooLarge { bytes: usize, budget: usize },
    /// The compiled response exceeded the expansion budget.
    TransportBudgetExceeded { workload: &'static str },
    /// A relative or opt-in absolute budget was exceeded.
    LimitExceeded {
        workload: &'static str,
        metric: &'static str,
        actual: f64,
        limit: f64,
    },
}

/// One portable performance record: raw samples plus deterministic structure.
#[derive(Clone, Debug, PartialEq)]
struct LayeredPerfEvidence {
    workload: Workload,
    mode: CaptureMode,
    shading_points: u32,
    source_bytes: usize,
    cost: LayeredTransportCost,
    samples_ns: Vec<u64>,
    percentiles: Percentiles,
}

impl LayeredPerfEvidence {
    /// Records a capture, deriving percentiles from the raw samples.
    fn from_samples(
        workload: Workload,
        mode: CaptureMode,
        source_bytes: usize,
        cost: LayeredTransportCost,
        samples_ns: Vec<u64>,
    ) -> Self {
        let percentiles = percentiles_from_samples(&samples_ns).expect("captures always sample");
        Self {
            workload,
            mode,
            shading_points: SHADING_POINTS,
            source_bytes,
            cost,
            samples_ns,
            percentiles,
        }
    }

    /// Re-derives percentiles from the raw samples. Never trusts stored values.
    fn recompute_percentiles(&self) -> Option<Percentiles> {
        percentiles_from_samples(&self.samples_ns)
    }

    /// Serializes the record. Only raw samples travel; percentiles are derived
    /// by the consumer, so a capture cannot assert a percentile it did not
    /// measure.
    fn artifact(&self) -> String {
        let mut text = String::new();
        let _ = writeln!(text, "schema,{PERF_SCHEMA}");
        let _ = writeln!(text, "producer,{PERF_PRODUCER}");
        let _ = writeln!(text, "capture_scope,{PERF_CAPTURE_SCOPE}");
        let _ = writeln!(text, "workload,{}", self.workload.label());
        let _ = writeln!(text, "mode,{}", self.mode.serialized());
        let _ = writeln!(text, "shading_points,{}", self.shading_points);
        let _ = writeln!(text, "source_bytes,{}", self.source_bytes);
        let _ = writeln!(text, "operations,{}", self.cost.operations);
        let _ = writeln!(text, "transport_nodes,{}", self.cost.transport_nodes);
        let _ = writeln!(text, "transport_scopes,{}", self.cost.transport_scopes);
        let _ = writeln!(
            text,
            "terminal_evaluations,{}",
            self.cost.terminal_evaluations
        );
        let _ = writeln!(text, "leaf_branches,{}", self.cost.leaf_branches);
        for sample in &self.samples_ns {
            let _ = writeln!(text, "sample_ns,{sample}");
        }
        text
    }

    /// Parses an artifact. Percentiles are re-derived, never read.
    fn parse(text: &str) -> Result<Self, LayeredPerfError> {
        let mut schema: Option<String> = None;
        let mut producer: Option<String> = None;
        let mut capture_scope: Option<String> = None;
        let mut workload: Option<String> = None;
        let mut mode: Option<String> = None;
        let mut shading_points: Option<u32> = None;
        let mut source_bytes: Option<usize> = None;
        let mut operations: Option<usize> = None;
        let mut transport_nodes: Option<usize> = None;
        let mut transport_scopes: Option<usize> = None;
        let mut terminal_evaluations: Option<usize> = None;
        let mut leaf_branches: Option<u64> = None;
        let mut samples_ns = Vec::new();

        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once(',') else {
                return Err(LayeredPerfError::Malformed(format!(
                    "line {} has no comma",
                    index + 1
                )));
            };
            let (key, value) = (key.trim(), value.trim());
            if is_summary_key(key) {
                return Err(LayeredPerfError::SummaryOnly(key.to_owned()));
            }
            match key {
                "schema" => set_once(&mut schema, value, key)?,
                "producer" => set_once(&mut producer, value, key)?,
                "capture_scope" => set_once(&mut capture_scope, value, key)?,
                "workload" => set_once(&mut workload, value, key)?,
                "mode" => set_once(&mut mode, value, key)?,
                "shading_points" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut shading_points, parsed as u32, key)?;
                }
                "source_bytes" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut source_bytes, parsed as usize, key)?;
                }
                "operations" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut operations, parsed as usize, key)?;
                }
                "transport_nodes" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut transport_nodes, parsed as usize, key)?;
                }
                "transport_scopes" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut transport_scopes, parsed as usize, key)?;
                }
                "terminal_evaluations" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut terminal_evaluations, parsed as usize, key)?;
                }
                "leaf_branches" => {
                    let parsed = parse_count(key, value, index)?;
                    assign(&mut leaf_branches, parsed, key)?;
                }
                "sample_ns" => {
                    let parsed = parse_count("sample_ns", value, index)?;
                    samples_ns.push(parsed);
                }
                other => return Err(LayeredPerfError::UnknownField(other.to_owned())),
            }
        }

        let schema = schema.ok_or(LayeredPerfError::MissingField("schema"))?;
        if schema != PERF_SCHEMA {
            return Err(LayeredPerfError::SchemaMismatch(schema));
        }
        let producer = producer.ok_or(LayeredPerfError::MissingField("producer"))?;
        if producer != PERF_PRODUCER {
            return Err(LayeredPerfError::ProducerMismatch(producer));
        }
        let capture_scope =
            capture_scope.ok_or(LayeredPerfError::MissingField("capture_scope"))?;
        if capture_scope != PERF_CAPTURE_SCOPE {
            return Err(LayeredPerfError::CaptureScopeMismatch(capture_scope));
        }
        let workload_label = workload.ok_or(LayeredPerfError::MissingField("workload"))?;
        let workload = Workload::from_label(&workload_label)
            .ok_or(LayeredPerfError::UnknownWorkload(workload_label))?;
        let mode_label = mode.ok_or(LayeredPerfError::MissingField("mode"))?;
        let mode =
            CaptureMode::parse(&mode_label).ok_or(LayeredPerfError::UnknownMode(mode_label))?;
        let shading_points = shading_points.ok_or(LayeredPerfError::MissingField("shading_points"))?;
        if shading_points != SHADING_POINTS {
            return Err(LayeredPerfError::ResolutionMismatch {
                found: shading_points,
                expected: SHADING_POINTS,
            });
        }
        let cost = LayeredTransportCost {
            operations: operations.ok_or(LayeredPerfError::MissingField("operations"))?,
            transport_nodes: transport_nodes
                .ok_or(LayeredPerfError::MissingField("transport_nodes"))?,
            transport_scopes: transport_scopes
                .ok_or(LayeredPerfError::MissingField("transport_scopes"))?,
            terminal_evaluations: terminal_evaluations
                .ok_or(LayeredPerfError::MissingField("terminal_evaluations"))?,
            leaf_branches: leaf_branches
                .ok_or(LayeredPerfError::MissingField("leaf_branches"))?,
        };
        let source_bytes = source_bytes.ok_or(LayeredPerfError::MissingField("source_bytes"))?;
        // A record without raw samples carries no evidence at all.
        if samples_ns.len() < MIN_SAMPLES {
            return Err(LayeredPerfError::TooFewSamples {
                found: samples_ns.len(),
                minimum: MIN_SAMPLES,
            });
        }
        Ok(Self::from_samples(
            workload,
            mode,
            source_bytes,
            cost,
            samples_ns,
        ))
    }

    /// Cross-checks a parsed record against an independently compiled response.
    fn validate_against(
        &self,
        compiled: &CompiledLayeredResponse,
        source_bytes: usize,
    ) -> Result<(), LayeredPerfError> {
        if self.shading_points != SHADING_POINTS {
            return Err(LayeredPerfError::ResolutionMismatch {
                found: self.shading_points,
                expected: SHADING_POINTS,
            });
        }
        if self.samples_ns.len() < MIN_SAMPLES {
            return Err(LayeredPerfError::TooFewSamples {
                found: self.samples_ns.len(),
                minimum: MIN_SAMPLES,
            });
        }
        let recomputed = self
            .recompute_percentiles()
            .ok_or(LayeredPerfError::TooFewSamples {
                found: self.samples_ns.len(),
                minimum: MIN_SAMPLES,
            })?;
        if recomputed != self.percentiles {
            return Err(LayeredPerfError::PercentileMismatch {
                stored: self.percentiles,
                recomputed,
            });
        }
        if source_bytes > MAX_RESPONSE_BODY_BYTES {
            return Err(LayeredPerfError::SourceTooLarge {
                bytes: source_bytes,
                budget: MAX_RESPONSE_BODY_BYTES,
            });
        }
        if self.source_bytes != source_bytes {
            return Err(LayeredPerfError::SourceBytesMismatch {
                stored: self.source_bytes,
                actual: source_bytes,
            });
        }
        let actual = compiled.transport_cost();
        for (field, stored, expected) in [
            ("operations", self.cost.operations, actual.operations),
            (
                "transport_nodes",
                self.cost.transport_nodes,
                actual.transport_nodes,
            ),
            (
                "transport_scopes",
                self.cost.transport_scopes,
                actual.transport_scopes,
            ),
            (
                "terminal_evaluations",
                self.cost.terminal_evaluations,
                actual.terminal_evaluations,
            ),
        ] {
            if stored != expected {
                return Err(LayeredPerfError::CostMismatch {
                    field,
                    stored: stored as u64,
                    actual: expected as u64,
                });
            }
        }
        if self.cost.leaf_branches != actual.leaf_branches {
            return Err(LayeredPerfError::CostMismatch {
                field: "leaf_branches",
                stored: self.cost.leaf_branches,
                actual: actual.leaf_branches,
            });
        }
        Ok(())
    }
}

/// True for keys that would let a record claim a percentile it never measured.
fn is_summary_key(key: &str) -> bool {
    matches!(
        key,
        "p50" | "p95" | "p99" | "p50_ns" | "p95_ns" | "p99_ns" | "mean" | "mean_ns"
            | "median" | "median_ns" | "percentiles" | "summary" | "throughput"
    )
}

/// Assigns a singleton key once; a repeat is a malformed record.
fn set_once(
    slot: &mut Option<String>,
    value: &str,
    key: &str,
) -> Result<(), LayeredPerfError> {
    if slot.replace(value.to_owned()).is_some() {
        return Err(LayeredPerfError::Malformed(format!("{key} is repeated")));
    }
    Ok(())
}

/// Parses one decimal count, tagging a failure with the offending line.
fn parse_count(key: &str, value: &str, line: usize) -> Result<u64, LayeredPerfError> {
    value.parse::<u64>().map_err(|_| {
        LayeredPerfError::Malformed(format!("line {} has a non-numeric {key}", line + 1))
    })
}

/// Assigns a parsed count once; a repeat is a malformed record.
fn assign<T>(slot: &mut Option<T>, value: T, key: &str) -> Result<(), LayeredPerfError> {
    if slot.replace(value).is_some() {
        return Err(LayeredPerfError::Malformed(format!("{key} is repeated")));
    }
    Ok(())
}

/// Performance budgets for one gate run.
#[derive(Clone, Debug, PartialEq)]
struct LayeredPerfLimits {
    p50_ratio_max: f64,
    p99_p50_ratio_max: f64,
    integrate_overhead_max: f64,
    workload_p50_ratio_max: BTreeMap<String, f64>,
    workload_p50_max_ns: BTreeMap<String, f64>,
    workload_p99_max_ns: BTreeMap<String, f64>,
}

impl LayeredPerfLimits {
    /// Wide defaults: relative, per-terminal normalized, and always satisfiable.
    fn defaults() -> Self {
        Self {
            p50_ratio_max: DEFAULT_P50_RATIO_MAX,
            p99_p50_ratio_max: DEFAULT_P99_P50_RATIO_MAX,
            integrate_overhead_max: DEFAULT_INTEGRATE_OVERHEAD_MAX,
            workload_p50_ratio_max: BTreeMap::new(),
            workload_p50_max_ns: BTreeMap::new(),
            workload_p99_max_ns: BTreeMap::new(),
        }
    }

    /// Parses overrides from a lookup. Absent keys keep their defaults; a value
    /// that is not a finite non-negative number is rejected rather than ignored.
    fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, LayeredPerfError> {
        let mut limits = Self::defaults();
        let number = |key: &str, value: &str| -> Result<f64, LayeredPerfError> {
            let parsed = value.trim().parse::<f64>().map_err(|_| {
                LayeredPerfError::Malformed(format!("{key}={value} is not a number"))
            })?;
            if !parsed.is_finite() || parsed < 0.0 {
                return Err(LayeredPerfError::Malformed(format!(
                    "{key}={value} is not finite and non-negative"
                )));
            }
            Ok(parsed)
        };
        for (key, slot) in [
            ("PRISM_LAYERED_P50_RATIO_MAX", &mut limits.p50_ratio_max),
            (
                "PRISM_LAYERED_P99_P50_RATIO_MAX",
                &mut limits.p99_p50_ratio_max,
            ),
            (
                "PRISM_LAYERED_INTEGRATE_OVERHEAD_MAX",
                &mut limits.integrate_overhead_max,
            ),
        ] {
            if let Some(value) = get(key) {
                *slot = number(key, &value)?;
            }
        }
        for workload in Workload::ALL {
            let label = workload.label();
            let prefix = workload.env_prefix();
            for (suffix, table) in [
                ("_P50_RATIO_MAX", &mut limits.workload_p50_ratio_max),
                ("_P50_MAX_NS", &mut limits.workload_p50_max_ns),
                ("_P99_MAX_NS", &mut limits.workload_p99_max_ns),
            ] {
                let key = format!("{prefix}{suffix}");
                if let Some(value) = get(&key) {
                    table.insert(label.to_owned(), number(&key, &value)?);
                }
            }
        }
        Ok(limits)
    }

    /// Parses overrides from the process environment.
    fn from_env() -> Result<Self, LayeredPerfError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Relative stack ratio for one workload.
    fn p50_ratio_limit(&self, workload: &str) -> f64 {
        self.workload_p50_ratio_max
            .get(workload)
            .copied()
            .unwrap_or(self.p50_ratio_max)
    }

    /// Opt-in absolute p50 bound; `None` unless the env explicitly sets one.
    fn p50_max_ns(&self, workload: &str) -> Option<f64> {
        self.workload_p50_max_ns.get(workload).copied()
    }

    /// Opt-in absolute p99 bound; `None` unless the env explicitly sets one.
    fn p99_max_ns(&self, workload: &str) -> Option<f64> {
        self.workload_p99_max_ns.get(workload).copied()
    }
}

/// One gated workload in the printed report.
#[derive(Clone, Debug)]
struct GateRow {
    workload: &'static str,
    mode: &'static str,
    p50: u64,
    p95: u64,
    p99: u64,
    terminal_evaluations: usize,
    ns_per_terminal: f64,
    stack_ratio: f64,
    integrate_overhead: Option<f64>,
}

impl GateRow {
    /// Single-line report row, stable enough to paste into a review.
    fn line(&self) -> String {
        let overhead = self
            .integrate_overhead
            .map(|value| format!(" integrate_overhead={value:.2}x"))
            .unwrap_or_default();
        format!(
            "{} {} p50={}ns p95={}ns p99={}ns terminal_evals={} ns_per_terminal={:.1} stack_ratio={:.2}x{}",
            self.workload,
            self.mode,
            self.p50,
            self.p95,
            self.p99,
            self.terminal_evaluations,
            self.ns_per_terminal,
            self.stack_ratio,
            overhead,
        )
    }
}

/// Measured gate report.
#[derive(Clone, Debug)]
struct GateReport {
    rows: Vec<GateRow>,
}

/// Applies the relative and opt-in absolute budgets to a capture set.
fn evaluate_gate(
    captures: &[LayeredPerfEvidence],
    limits: &LayeredPerfLimits,
) -> Result<GateReport, LayeredPerfError> {
    for evidence in captures {
        if evidence.samples_ns.len() < MIN_SAMPLES {
            return Err(LayeredPerfError::TooFewSamples {
                found: evidence.samples_ns.len(),
                minimum: MIN_SAMPLES,
            });
        }
        let recomputed = evidence.recompute_percentiles().ok_or(
            LayeredPerfError::TooFewSamples {
                found: 0,
                minimum: MIN_SAMPLES,
            },
        )?;
        if recomputed != evidence.percentiles {
            return Err(LayeredPerfError::PercentileMismatch {
                stored: evidence.percentiles,
                recomputed,
            });
        }
    }

    let baseline = captures
        .iter()
        .find(|evidence| {
            evidence.workload == Workload::SmoothSingleLayer
                && evidence.mode == CaptureMode::EvaluateDirect
        })
        .ok_or(LayeredPerfError::MissingField("baseline"))?;
    let baseline_ns = ns_per_terminal(baseline);
    if baseline_ns <= 0.0 {
        return Err(LayeredPerfError::Malformed(
            "the smooth single layer baseline must be positive".to_owned(),
        ));
    }

    let mut rows = Vec::with_capacity(captures.len());
    for evidence in captures {
        let ns_per_terminal = ns_per_terminal(evidence);
        let stack_ratio = ns_per_terminal / baseline_ns;
        let p50_ratio_limit = limits.p50_ratio_limit(evidence.workload.label());
        if stack_ratio > p50_ratio_limit {
            return Err(LayeredPerfError::LimitExceeded {
                workload: evidence.workload.label(),
                metric: "p50_ratio",
                actual: stack_ratio,
                limit: p50_ratio_limit,
            });
        }
        let spread =
            evidence.percentiles.p99 as f64 / evidence.percentiles.p50.max(1) as f64;
        if spread > limits.p99_p50_ratio_max {
            return Err(LayeredPerfError::LimitExceeded {
                workload: evidence.workload.label(),
                metric: "p99_p50_ratio",
                actual: spread,
                limit: limits.p99_p50_ratio_max,
            });
        }
        if let Some(limit) = limits.p50_max_ns(evidence.workload.label()) {
            if evidence.percentiles.p50 as f64 > limit {
                return Err(LayeredPerfError::LimitExceeded {
                    workload: evidence.workload.label(),
                    metric: "p50_ns",
                    actual: evidence.percentiles.p50 as f64,
                    limit,
                });
            }
        }
        if let Some(limit) = limits.p99_max_ns(evidence.workload.label()) {
            if evidence.percentiles.p99 as f64 > limit {
                return Err(LayeredPerfError::LimitExceeded {
                    workload: evidence.workload.label(),
                    metric: "p99_ns",
                    actual: evidence.percentiles.p99 as f64,
                    limit,
                });
            }
        }
        rows.push(GateRow {
            workload: evidence.workload.label(),
            mode: evidence.mode.label(),
            p50: evidence.percentiles.p50,
            p95: evidence.percentiles.p95,
            p99: evidence.percentiles.p99,
            terminal_evaluations: evidence.cost.terminal_evaluations,
            ns_per_terminal,
            stack_ratio,
            integrate_overhead: None,
        });
    }

    // The integrating entry point may not be dramatically worse per light
    // sample than the single-sample entry point on the same stack.
    for (index, evidence) in captures.iter().enumerate() {
        if !matches!(evidence.mode, CaptureMode::IntegrateSamples { .. }) {
            continue;
        }
        let Some(reference) = captures.iter().find(|other| {
            other.workload == evidence.workload && other.mode == CaptureMode::EvaluateDirect
        }) else {
            return Err(LayeredPerfError::MissingField("integrate reference capture"));
        };
        let overhead =
            evidence.percentiles.p50 as f64 / reference.percentiles.p50.max(1) as f64;
        if overhead > limits.integrate_overhead_max {
            return Err(LayeredPerfError::LimitExceeded {
                workload: evidence.workload.label(),
                metric: "integrate_overhead",
                actual: overhead,
                limit: limits.integrate_overhead_max,
            });
        }
        rows[index].integrate_overhead = Some(overhead);
    }

    Ok(GateReport { rows })
}

/// Nanoseconds per terminal evaluation of one capture.
fn ns_per_terminal(evidence: &LayeredPerfEvidence) -> f64 {
    evidence.percentiles.p50 as f64 / evidence.cost.terminal_evaluations.max(1) as f64
}

/// Light sample `index` on a deterministic, non-degenerate hemisphere.
fn light_at(index: usize) -> DirectLightSample {
    let step = (index % LIGHT_COUNT) as f32;
    let elevation = 0.25 + 0.6 * (step / (LIGHT_COUNT as f32 - 1.0));
    let azimuth = (index as f32) * 0.37;
    let radial = (1.0 - elevation * elevation).max(0.0).sqrt();
    DirectLightSample {
        direction: [radial * azimuth.cos(), radial * azimuth.sin(), elevation],
        illuminance: [1.0; 3],
        visibility: 1.0,
    }
}

/// One deterministic shading context shared by every capture.
fn context() -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(1.0e-4),
    }
}

/// A static terminal payload: no runtime parameter blocks are sampled.
fn surface_terminal() -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_color: [0.5, 0.4, 0.3],
            base_weight: 1.0,
            specular_weight: 0.25,
            perceptual_roughness: 0.3,
            ..Default::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

/// Resolves every terminal to the same static payload; no blends are authored.
struct Terminals;

impl LayeredSurfaceProvider for Terminals {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        _: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        Some(surface_terminal())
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

/// Independent structural counts derived from the admitted program's node list,
/// without consulting the transport plan or the compiled response.
fn independent_operations(program: &OpticalProgram) -> (usize, usize, usize) {
    let mut terminals = 0;
    let mut layers = 0;
    let mut operations = 0;
    for node in program.nodes() {
        match node.op {
            OpticalOp::SurfaceClosure { .. } => {
                terminals += 1;
                operations += 1;
            }
            OpticalOp::Layer { .. } => {
                layers += 1;
                operations += 1;
            }
            OpticalOp::Mix { .. } | OpticalOp::Coverage { .. } | OpticalOp::ParameterBlend { .. } => {
                operations += 1;
            }
            OpticalOp::ScalarConstant { .. }
            | OpticalOp::ColorConstant { .. }
            | OpticalOp::NormalConstant { .. }
            | OpticalOp::CoverageConstant { .. }
            | OpticalOp::Interface { .. }
            | OpticalOp::Medium { .. } => {}
        }
    }
    (terminals, layers, operations)
}

/// Emits the executable response body for `program`, or panics with the codegen
/// error. Used to bound the generated source by `MAX_RESPONSE_BODY_BYTES`.
fn response_body(program: &OpticalProgram) -> String {
    let terminal = DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.7; 3])
        .expect("static terminal payload is valid");
    compile_directional_optical_response_body(program, &move |_, _| Some(terminal))
        .expect("a gated workload must fit the executable source budget")
}

/// Evaluates one timed call of the requested capture mode.
fn run(
    compiled: &CompiledLayeredResponse,
    workspace: &mut LayeredWorkspace,
    mode: CaptureMode,
    index: usize,
    budget: &LobeSampleBudget,
) -> ResponseOutput {
    match mode {
        CaptureMode::EvaluateDirect => compiled
            .evaluate_direct(&mut *workspace, light_at(index), budget)
            .expect("direct layered evaluation"),
        CaptureMode::IntegrateSamples { per_call } => {
            assert_eq!(
                per_call as usize, LIGHT_COUNT,
                "the integrator batch size is part of the capture contract"
            );
            let batch: [DirectLightSample; LIGHT_COUNT] =
                core::array::from_fn(|offset| light_at(index + offset));
            compiled
                .integrate_direct_samples(&mut *workspace, batch, LIGHT_COUNT, budget)
                .expect("integrated layered evaluation")
        }
    }
}

/// Compiles one workload, validates the evidence against it, and samples it.
fn capture(workload: Workload, mode: CaptureMode) -> LayeredPerfEvidence {
    let program = workload.build();
    let compiled = CompiledLayeredResponse::compile(program.clone())
        .map_err(|_| LayeredPerfError::TransportBudgetExceeded {
            workload: workload.label(),
        })
        .expect("a gated workload is admitted by the transport budget");
    let source_bytes = response_body(&program).len();
    let cost = compiled.transport_cost();

    let mut workspace = compiled.workspace();
    compiled
        .prepare(&mut workspace, &Terminals, &context())
        .expect("a static terminal provider prepares every gated workload");
    let budget = ShadingQuality::High.budget();

    for index in 0..WARMUP_CALLS {
        black_box(run(&compiled, &mut workspace, mode, index, &budget));
    }

    let mut samples_ns = Vec::with_capacity(ROUNDS);
    let mut cursor = 0;
    for _ in 0..ROUNDS {
        let started = Instant::now();
        for _ in 0..mode.calls_per_round() {
            black_box(run(&compiled, &mut workspace, mode, cursor, &budget));
            cursor += 1;
        }
        let elapsed = started.elapsed().as_nanos() as u64;
        let calls = (mode.calls_per_round() * mode.samples_per_call()) as u64;
        samples_ns.push((elapsed / calls).max(1));
    }

    let evidence = LayeredPerfEvidence::from_samples(workload, mode, source_bytes, cost, samples_ns);
    evidence
        .validate_against(&compiled, source_bytes)
        .expect("a freshly measured capture satisfies its own contract");
    evidence
}

#[test]
fn percentiles_are_nearest_rank_and_raw_samples_round_trip() {
    assert_eq!(percentiles_from_samples(&[]), None);
    assert_eq!(
        percentiles_from_samples(&[10]),
        Some(Percentiles {
            p50: 10,
            p95: 10,
            p99: 10
        })
    );
    assert_eq!(
        percentiles_from_samples(&[4, 1, 3, 2]),
        Some(Percentiles {
            p50: 2,
            p95: 4,
            p99: 4
        })
    );
    let hundred: Vec<u64> = (1..=100).collect();
    assert_eq!(
        percentiles_from_samples(&hundred),
        Some(Percentiles {
            p50: 50,
            p95: 95,
            p99: 99
        })
    );

    let samples: Vec<u64> = (0..MIN_SAMPLES as u64).map(|value| 40 + value).collect();
    let cost = LayeredTransportCost {
        operations: 3,
        transport_nodes: 3,
        transport_scopes: 2,
        terminal_evaluations: 2,
        leaf_branches: 1,
    };
    let evidence = LayeredPerfEvidence::from_samples(
        Workload::SmoothSingleLayer,
        CaptureMode::EvaluateDirect,
        128,
        cost,
        samples,
    );
    let artifact = evidence.artifact();
    assert_eq!(LayeredPerfEvidence::parse(&artifact).unwrap(), evidence);

    // A record that stores a percentile instead of raw samples is rejected.
    for key in ["p50_ns", "p95", "mean_ns", "summary"] {
        let summary = format!("{artifact}{key},1200\n");
        assert_eq!(
            LayeredPerfEvidence::parse(&summary).unwrap_err(),
            LayeredPerfError::SummaryOnly(key.to_owned())
        );
    }
    // A record with an unknown key is rejected rather than ignored.
    assert_eq!(
        LayeredPerfEvidence::parse(&format!("{artifact}throughput_megapoints,42\n")).unwrap_err(),
        LayeredPerfError::UnknownField("throughput_megapoints".to_owned())
    );
    // A record with a repeated singleton key is malformed.
    assert_eq!(
        LayeredPerfEvidence::parse(&format!("{artifact}operations,3\n"))
            .unwrap_err(),
        LayeredPerfError::Malformed("operations is repeated".to_owned())
    );
    // A truncated record is missing a required field.
    let truncated = artifact
        .lines()
        .filter(|line| !line.starts_with("leaf_branches,"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        LayeredPerfEvidence::parse(&truncated).unwrap_err(),
        LayeredPerfError::MissingField("leaf_branches")
    );
    // Metadata mismatches are explicit, never silently accepted.
    assert_eq!(
        LayeredPerfEvidence::parse(&artifact.replacen(PERF_SCHEMA, "prism-layered-perf-v2", 1))
            .unwrap_err(),
        LayeredPerfError::SchemaMismatch("prism-layered-perf-v2".to_owned())
    );
    assert_eq!(
        LayeredPerfEvidence::parse(&artifact.replacen(PERF_PRODUCER, "someone_else", 1))
            .unwrap_err(),
        LayeredPerfError::ProducerMismatch("someone_else".to_owned())
    );
    assert_eq!(
        LayeredPerfEvidence::parse(&artifact.replacen(PERF_CAPTURE_SCOPE, "gpu_frame", 1))
            .unwrap_err(),
        LayeredPerfError::CaptureScopeMismatch("gpu_frame".to_owned())
    );
    assert_eq!(
        LayeredPerfEvidence::parse(&artifact.replacen(
            "smooth-single-layer",
            "mystery-stack",
            1
        ))
        .unwrap_err(),
        LayeredPerfError::UnknownWorkload("mystery-stack".to_owned())
    );
    assert_eq!(
        LayeredPerfEvidence::parse(&artifact.replacen("evaluate_direct", "ray_trace", 1))
            .unwrap_err(),
        LayeredPerfError::UnknownMode("ray_trace".to_owned())
    );
    assert!(matches!(
        LayeredPerfEvidence::parse(&format!("{artifact}sample_ns,not-a-number\n")).unwrap_err(),
        LayeredPerfError::Malformed(_)
    ));
    assert!(matches!(
        LayeredPerfEvidence::parse("schema\n").unwrap_err(),
        LayeredPerfError::Malformed(_)
    ));

    // Percentiles are derived, so a forged summary cannot survive validation.
    let mut forged = evidence.clone();
    forged.percentiles.p50 = 1;
    assert!(matches!(
        forged
            .validate_against(
                &CompiledLayeredResponse::compile(Workload::SmoothSingleLayer.build()).unwrap(),
                128
            )
            .unwrap_err(),
        LayeredPerfError::PercentileMismatch { .. }
    ));
}

#[test]
fn layered_transport_cost_equals_independent_plan_and_recompiles_identically() {
    for workload in Workload::ALL {
        let program = workload.build();
        let (terminals, layers, operations) = independent_operations(&program);
        assert_eq!(
            terminals,
            workload.terminal_count(),
            "{} terminal count",
            workload.label()
        );
        assert_eq!(
            layers,
            workload.layer_count(),
            "{} layer count",
            workload.label()
        );
        assert_eq!(
            operations,
            workload.expected_operations(),
            "{} operation count",
            workload.label()
        );

        let plan = DirectionalTransportPlan::compile(&program, TRANSPORT_BUDGET)
            .expect("a gated workload compiles its transport plan");
        let compiled = CompiledLayeredResponse::compile(program.clone())
            .expect("a gated workload is admitted by the transport budget");
        let cost = compiled.transport_cost();

        assert_eq!(compiled.program().root(), program.root());
        assert_eq!(
            cost.operations,
            workload.expected_operations(),
            "{} operations",
            workload.label()
        );
        assert_eq!(
            cost.transport_nodes,
            plan.nodes.len(),
            "{} transport nodes",
            workload.label()
        );
        assert_eq!(
            cost.transport_scopes,
            plan.scopes.len(),
            "{} transport scopes",
            workload.label()
        );
        let plan_terminals = plan
            .nodes
            .iter()
            .filter(|node| matches!(node.op, TransportOp::Terminal))
            .count();
        assert_eq!(
            cost.terminal_evaluations,
            plan_terminals,
            "{} terminal evaluations",
            workload.label()
        );
        assert!(cost.terminal_evaluations > 0);
        assert!(cost.terminal_evaluations <= cost.transport_nodes);

        // The leaf branch count is the maximum product of branch counts along
        // one path. Recomputed here from the scope parents, independently of
        // the compiled response's own bookkeeping.
        let mut path_branches = vec![1u64; plan.scopes.len()];
        for (index, scope) in plan.scopes.iter().enumerate().skip(1) {
            path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
        }
        assert_eq!(
            cost.leaf_branches,
            path_branches.iter().copied().max().unwrap_or(1),
            "{} leaf branches",
            workload.label()
        );
        assert!(cost.leaf_branches <= MAX_LEAF_BRANCHES);

        // Linear stacks lower to a runtime loop: one scope per smooth layer, and
        // the full GGX lobe count per rough interface. The mixed rough DAG uses
        // the bounded general-DAG fallback instead.
        if workload.is_linear() {
            assert!(
                linear_layer_stack(&program).is_some(),
                "{} must stay a linear layer stack",
                workload.label()
            );
            let rough_layers = match workload {
                Workload::RoughSingleLayer => 1,
                _ => 0,
            };
            let smooth_layers = workload.layer_count() - rough_layers;
            assert_eq!(
                cost.transport_scopes,
                1 + smooth_layers + rough_layers * ROUGH_LOBE_COUNT,
                "{} linear scopes",
                workload.label()
            );
            // Every terminal above the substrate is evaluated once; the
            // substrate terminal once per branch of the innermost interface.
            let substrate_branches = if rough_layers > 0 {
                ROUGH_LOBE_COUNT
            } else {
                1
            };
            assert_eq!(
                cost.terminal_evaluations,
                workload.terminal_count() - 1 + substrate_branches,
                "{} linear terminal evaluations",
                workload.label()
            );
        } else {
            assert!(
                linear_layer_stack(&program).is_none(),
                "{} must use the general-DAG fallback",
                workload.label()
            );
            assert!(cost.transport_nodes <= MAX_STATIC_EXPANDED_NODES);
            assert!(cost.transport_scopes <= MAX_EXPANDED_SCOPES);
        }
        match workload {
            Workload::SmoothSingleLayer | Workload::TwoLayerStack | Workload::ThreeLayerStack => {
                assert_eq!(
                    cost.leaf_branches,
                    1,
                    "{} smooth stack must not branch",
                    workload.label()
                );
            }
            Workload::RoughSingleLayer => {
                assert_eq!(
                    cost.leaf_branches, ROUGH_LOBE_COUNT as u64,
                    "one rough interface expands one branch per GGX lobe"
                );
            }
            Workload::StaticFallbackDag => {
                assert!(
                    cost.leaf_branches > 1,
                    "rough branches must expand the static path"
                );
            }
        }

        // Structural cost is clock-free: recompiling is bit-identical, and an
        // exhausted expansion budget is refused before any evaluation work.
        let again = CompiledLayeredResponse::compile(program.clone())
            .expect("recompiling the same program succeeds");
        assert_eq!(
            again.transport_cost(),
            cost,
            "{} recompile cost",
            workload.label()
        );
        assert_eq!(again.program().hash(), program.hash());
        assert!(matches!(
            CompiledLayeredResponse::compile_with_transport_budget(program.clone(), 0),
            Err(LayeredEvaluationError::TransportBudgetExceeded)
        ));
        let exact = CompiledLayeredResponse::compile_with_transport_budget(
            program.clone(),
            TRANSPORT_BUDGET,
        )
        .expect("the exact budget admits the workload");
        assert_eq!(exact.transport_cost(), cost);

        // The generated executable source stays inside its own budget and is
        // deterministic across emissions.
        let source = response_body(&program);
        assert_eq!(source, response_body(&program), "{} source", workload.label());
        assert!(!source.is_empty());
        assert!(source.len() <= MAX_RESPONSE_BODY_BYTES);
        assert!(cost.operations <= program.nodes().len());
    }
}

#[test]
fn layered_performance_gate_defaults_pass_and_reject_tight_limits() {
    let captures: Vec<LayeredPerfEvidence> = Workload::ALL
        .into_iter()
        .flat_map(|workload| {
            [
                CaptureMode::EvaluateDirect,
                CaptureMode::IntegrateSamples {
                    per_call: LIGHT_COUNT as u32,
                },
            ]
            .into_iter()
            .map(move |mode| capture(workload, mode))
        })
        .collect();
    assert_eq!(captures.len(), Workload::ALL.len() * 2);

    // Every capture validates against its own independent recompilation.
    for evidence in &captures {
        let compiled = CompiledLayeredResponse::compile(evidence.workload.build())
            .expect("recompiling the captured workload succeeds");
        evidence
            .validate_against(&compiled, evidence.source_bytes)
            .expect("a captured record validates against its recompiled response");
    }

    let limits = LayeredPerfLimits::from_env().expect("the layered perf env overrides parse");
    let report = evaluate_gate(&captures, &limits)
        .expect("the wide relative defaults pass on every supported machine");
    for row in &report.rows {
        eprintln!("[layered-perf] {}", row.line());
        assert!(row.p50 > 0);
        assert!(row.p95 >= row.p50);
        assert!(row.p99 >= row.p95);
        assert!(row.ns_per_terminal > 0.0);
    }
    let baseline = report
        .rows
        .iter()
        .find(|row| row.workload == "smooth-single-layer" && row.mode == "evaluate_direct")
        .expect("the baseline stack is always captured");
    assert_eq!(baseline.stack_ratio, 1.0);

    // A tight relative ratio fails with an explicit, workload-labelled error.
    let mut tight = LayeredPerfLimits::defaults();
    tight.p50_ratio_max = 0.05;
    assert!(matches!(
        evaluate_gate(&captures, &tight).unwrap_err(),
        LayeredPerfError::LimitExceeded {
            metric: "p50_ratio",
            ..
        }
    ));

    // A spread bound tighter than one capture's own p99/p50 is rejected.
    let mut spread = LayeredPerfLimits::defaults();
    spread.p99_p50_ratio_max = 0.0;
    assert!(matches!(
        evaluate_gate(&captures, &spread).unwrap_err(),
        LayeredPerfError::LimitExceeded {
            metric: "p99_p50_ratio",
            ..
        }
    ));

    // Absolute nanosecond bounds apply only when the env supplies them.
    let mut absolute = LayeredPerfLimits::defaults();
    absolute
        .workload_p50_max_ns
        .insert("smooth-single-layer".to_owned(), 0.5);
    assert!(matches!(
        evaluate_gate(&captures, &absolute).unwrap_err(),
        LayeredPerfError::LimitExceeded {
            metric: "p50_ns",
            workload: "smooth-single-layer",
            ..
        }
    ));
    let mut generous = LayeredPerfLimits::defaults();
    generous
        .workload_p50_max_ns
        .insert("smooth-single-layer".to_owned(), 1.0e9);
    generous
        .workload_p99_max_ns
        .insert("rough-single-layer".to_owned(), 1.0e9);
    evaluate_gate(&captures, &generous).expect("opt-in absolute bounds pass when generous");

    // Env parsing: per-workload overrides win over the global default, and an
    // unparsable value is refused rather than silently ignored.
    let mut overrides = BTreeMap::new();
    overrides.insert(
        "PRISM_LAYERED_SMOOTH_SINGLE_LAYER_P50_RATIO_MAX".to_owned(),
        "0.05".to_owned(),
    );
    let limits =
        LayeredPerfLimits::from_lookup(|key| overrides.get(key).cloned()).expect("overrides parse");
    assert_eq!(limits.p50_ratio_max, DEFAULT_P50_RATIO_MAX);
    assert_eq!(limits.p50_ratio_limit("smooth-single-layer"), 0.05);
    assert_eq!(limits.p50_ratio_limit("rough-single-layer"), DEFAULT_P50_RATIO_MAX);
    assert!(matches!(
        evaluate_gate(&captures, &limits).unwrap_err(),
        LayeredPerfError::LimitExceeded {
            workload: "smooth-single-layer",
            metric: "p50_ratio",
            ..
        }
    ));

    overrides.clear();
    overrides.insert("PRISM_LAYERED_P50_RATIO_MAX".to_owned(), "wide".to_owned());
    assert!(matches!(
        LayeredPerfLimits::from_lookup(|key| overrides.get(key).cloned()).unwrap_err(),
        LayeredPerfError::Malformed(_)
    ));
    overrides.clear();
    overrides.insert("PRISM_LAYERED_P99_P50_RATIO_MAX".to_owned(), "-1".to_owned());
    assert!(matches!(
        LayeredPerfLimits::from_lookup(|key| overrides.get(key).cloned()).unwrap_err(),
        LayeredPerfError::Malformed(_)
    ));

    // Too few raw samples is not evidence, whatever the stored summary says.
    let mut thin = captures[0].clone();
    thin.samples_ns.truncate(MIN_SAMPLES - 1);
    assert!(matches!(
        evaluate_gate(&[thin], &LayeredPerfLimits::defaults()).unwrap_err(),
        LayeredPerfError::TooFewSamples { .. }
    ));

    // A record that disagrees with the compiled response is rejected field by
    // field, and an over-budget source is refused explicitly.
    let workload = Workload::SmoothSingleLayer;
    let compiled = CompiledLayeredResponse::compile(workload.build()).unwrap();
    let source_bytes = response_body(&workload.build()).len();
    let mut mismatched = captures[0].clone();
    mismatched.cost.operations += 1;
    assert_eq!(
        mismatched
            .validate_against(&compiled, source_bytes)
            .unwrap_err(),
        LayeredPerfError::CostMismatch {
            field: "operations",
            stored: mismatched.cost.operations as u64,
            actual: compiled.transport_cost().operations as u64,
        }
    );
    let mut mismatched = captures[0].clone();
    mismatched.cost.leaf_branches += 1;
    assert!(matches!(
        mismatched
            .validate_against(&compiled, source_bytes)
            .unwrap_err(),
        LayeredPerfError::CostMismatch {
            field: "leaf_branches",
            ..
        }
    ));
    let mut mismatched = captures[0].clone();
    mismatched.source_bytes += 1;
    assert_eq!(
        mismatched
            .validate_against(&compiled, source_bytes)
            .unwrap_err(),
        LayeredPerfError::SourceBytesMismatch {
            stored: mismatched.source_bytes,
            actual: source_bytes,
        }
    );
    assert_eq!(
        captures[0]
            .validate_against(&compiled, MAX_RESPONSE_BODY_BYTES + 1)
            .unwrap_err(),
        LayeredPerfError::SourceTooLarge {
            bytes: MAX_RESPONSE_BODY_BYTES + 1,
            budget: MAX_RESPONSE_BODY_BYTES,
        }
    );
}
