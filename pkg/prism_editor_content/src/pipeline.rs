//! Bounded asynchronous transport for the real asset-build CLI JSONL protocol.
//! Editor actions use `Pipeline::submit_checked`; `submit_unvalidated` is a
//! diagnostic escape hatch, never an editor authorization boundary.
//! Checked results must be polled with `PipelineJob::poll_checked`. Cancellation
//! stops the direct child but cannot roll back an already published revision.

use crate::{
    validation::{ValidatedCatalog, ValidationOperation},
    AssetId, ContentCatalog, ContentSnapshotToken, ContentTaskId, TaskError, TaskKind, TaskState,
    TaskStore,
};
use alloc::{
    boxed::Box,
    collections::{BTreeMap, BTreeSet},
    format,
    string::{String, ToString},
    sync::Arc,
    vec,
    vec::Vec,
};
use core::{
    fmt,
    sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    task::Poll,
    time::Duration,
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::Mutex,
    thread::{self, JoinHandle},
    time::Instant,
};

/// Per-service concurrency and per-invocation allocation/output budgets.
#[derive(Clone, Copy, Debug)]
pub struct PipelineLimits {
    /// Running and completed-but-unconsumed handles.
    pub max_in_flight: usize,
    /// Combined executable/root/argv UTF-8 bytes.
    pub max_request_bytes: usize,
    /// Bytes per logical/native path.
    pub max_path_bytes: usize,
    /// Combined stdout and stderr bytes, including line separators.
    pub max_output_bytes: usize,
    /// Maximum one JSONL line, excluding LF.
    pub max_line_bytes: usize,
    /// Maximum total parsed JSON event bytes.
    pub max_event_bytes: usize,
    /// Maximum JSONL envelopes, including all DAG events and command lifecycle.
    pub max_events: usize,
    /// Maximum node identities, and independently combined result array records.
    pub max_entries: usize,
    /// Maximum source file size admitted before starting import/build.
    pub max_source_bytes: u64,
    /// Whole invocation deadline, including worker scheduling and parsing.
    pub timeout: Duration,
}
impl Default for PipelineLimits {
    fn default() -> Self {
        Self {
            max_in_flight: 2,
            max_request_bytes: 32 * 1024,
            max_path_bytes: 4096,
            max_output_bytes: 4 * 1024 * 1024,
            max_line_bytes: 2 * 1024 * 1024,
            max_event_bytes: 3 * 1024 * 1024,
            max_events: 65_536,
            max_entries: 16_384,
            max_source_bytes: 64 * 1024 * 1024,
            timeout: Duration::from_secs(60),
        }
    }
}
/// One primary PNG identity. The CLI reserves `asset - 1` for its source artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PipelineAsset {
    /// Host-assigned primary image identity, greater than zero.
    pub asset: AssetId,
    /// Exact slash-separated project-relative catalog path.
    pub logical_path: String,
}
/// Fixed supported operations. No caller-supplied argv, shell, or environment.
#[derive(Clone, Debug)]
pub enum PipelineRequest {
    /// Decode and publish a source PNG.
    Import {
        /// Source/catalog identity.
        source: PipelineAsset,
        /// Absolute revision-store directory.
        store: PathBuf,
        /// Compare fresh executions before publication.
        verify_determinism: bool,
    },
    /// Explicit build spelling of the PNG publication slice.
    Build {
        /// Source/catalog identity.
        source: PipelineAsset,
        /// Absolute revision-store directory.
        store: PathBuf,
        /// Compare fresh executions before publication.
        verify_determinism: bool,
    },
    /// Cook the current single-PNG revision into a runtime package.
    Package {
        /// Primary identity; the derived source mapping follows CLI semantics.
        source: PipelineAsset,
        /// Absolute revision-store directory.
        store: PathBuf,
        /// Absolute package output directory.
        output: PathBuf,
    },
    /// Validate existing package bytes against the current store revision.
    Validate {
        /// Primary identity used when cooking this package.
        source: PipelineAsset,
        /// Absolute revision-store directory.
        store: PathBuf,
        /// Absolute package directory.
        package: PathBuf,
    },
    /// Read the current committed revision and artifact descriptors.
    Inspect {
        /// Absolute revision-store directory.
        store: PathBuf,
    },
}
impl PipelineRequest {
    /// Exact CLI command name.
    #[must_use]
    pub const fn command(&self) -> &'static str {
        match self {
            Self::Import { .. } => "import",
            Self::Build { .. } => "build",
            Self::Package { .. } => "package",
            Self::Validate { .. } => "validate",
            Self::Inspect { .. } => "inspect",
        }
    }
    fn verify_determinism(&self) -> bool {
        matches!(
            self,
            Self::Import {
                verify_determinism: true,
                ..
            } | Self::Build {
                verify_determinism: true,
                ..
            }
        )
    }
    fn source(&self) -> Option<&PipelineAsset> {
        match self {
            Self::Import { source, .. }
            | Self::Build { source, .. }
            | Self::Package { source, .. }
            | Self::Validate { source, .. } => Some(source),
            Self::Inspect { .. } => None,
        }
    }
    fn store(&self) -> &Path {
        match self {
            Self::Import { store, .. }
            | Self::Build { store, .. }
            | Self::Package { store, .. }
            | Self::Validate { store, .. }
            | Self::Inspect { store } => store,
        }
    }
}
/// Failures contain no successful partial result. CLI side effects may exist.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PipelineError {
    /// Invalid limits, native path, logical path, or request size.
    InvalidRequest(String),
    /// All bounded handles are occupied.
    Busy,
    /// This implementation needs Unix nonblocking process output sockets.
    UnsupportedPlatform,
    /// Checked submission requires a Cook authorization.
    WrongOperation,
    /// Requested identity/path differs from the authorized catalog.
    UnauthorizedAsset,
    /// Catalog changed while the process was running.
    StaleCatalog,
    /// A checked handle must use checked polling.
    CheckedPollRequired,
    /// Cancellation observed; publication is not rolled back.
    Cancelled,
    /// Invocation deadline exceeded.
    TimedOut,
    /// Named request/output/event/entry/source budget exceeded.
    Budget(&'static str),
    /// Invalid/truncated/out-of-order CLI JSONL or result.
    Protocol(String),
    /// OS/thread/process failure with operation/path context.
    Io(String),
    /// CLI explicitly failed or exited unsuccessfully.
    CommandFailed {
        /// Process status (None if killed by signal).
        exit_code: Option<i32>,
        /// CLI structured error code, if emitted.
        code: Option<String>,
        /// Exact CLI diagnostic text, bounded by event limits.
        message: Option<String>,
        /// Exact bounded stderr bytes.
        stderr: Vec<u8>,
    },
    /// Supervisor panicked or a consumed handle was polled again.
    WorkerStopped,
    /// Direct-child termination/reaping failed.
    Cleanup {
        /// Original failure.
        cause: Box<PipelineError>,
        /// Cleanup OS diagnostic.
        message: String,
    },
}
impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "asset pipeline: {self:?}")
    }
}
impl core::error::Error for PipelineError {}

macro_rules! result_type {
    ($name:ident, $doc:literal, {$($field:ident: $ty:ty),* $(,)?}) => {
        #[doc = $doc]
        #[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
        #[serde(deny_unknown_fields)]
        pub struct $name { $(#[doc = concat!("CLI protocol field `", stringify!($field), "`.")] pub $field: $ty,)* }
    };
}
result_type!(ArtifactResult, "Published artifact descriptor; decimal u128 identities remain exact.", {asset_id: String, artifact_key: String, kind: String, schema: u32, bytes: u64, content_hash: String, dependencies: Vec<String>});
result_type!(PublishResult, "Successful PNG import/build publication.", {revision: u64, build_manifest_hash: String, source_artifact_key: String, image_artifact_key: String, image_asset_id: String, image_content_hash: String, image_width: u32, image_height: u32, image_mip_levels: usize, cache_hits: usize, determinism_verified_jobs: Option<usize>, artifacts: Vec<ArtifactResult>});
result_type!(InspectResult, "Current store snapshot, including the empty-store case.", {current_revision: Option<u64>, build_manifest_hash: Option<String>, asset_count: usize, artifacts: Vec<ArtifactResult>});
result_type!(QualityResult, "Real CLI package validation counters.", {checked_assets: usize, checked_artifacts: usize, checked_blobs: usize, checked_bytes: u64, checked_dependency_edges: usize});
result_type!(ContainerResult, "Cooked container descriptor.", {name: String, bytes: usize, content_hash: String, entries: usize});
result_type!(FileResult, "Package file descriptor relative to `output_directory`.", {path: String, bytes: usize, content_hash: String});
result_type!(PackageResult, "Cook/validate result from the real CLI.", {revision: u64, output_directory: String, build_manifest_hash: String, runtime_manifest_hash: String, runtime_manifest_bytes: usize, container_count: usize, containers: Vec<ContainerResult>, files: Vec<FileResult>, quality: QualityResult, signature: SignatureStatus});

macro_rules! protocol_enum {
    ($name:ident, $doc:literal, $case:literal, {$($variant:ident),+ $(,)?}) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
        #[serde(rename_all = $case)]
        pub enum $name { $(#[doc = stringify!($variant)] $variant,)+ }
    };
}
protocol_enum!(NodeOutcome, "Coordinator outcome, not a publication claim.", "snake_case", {Accepted, Failed, Abandoned, NotRun});
protocol_enum!(CacheDisposition, "Cache evidence reported by the executor.", "snake_case", {NotChecked, Unverified, Hit, Miss, InvalidBlob, Bypass});
protocol_enum!(DeterminismStatus, "Actual double-execution comparison evidence.", "snake_case", {NotRequested, NotCompleted, Verified});
protocol_enum!(BuildOutcome, "Build terminal status; uncertain commits require reconciliation.", "snake_case", {Published, Failed, CommitUncertain});
protocol_enum!(NodePhase, "Executor phase, using the CLI's case-sensitive debug spelling.", "PascalCase", {Admission, Key, Validation, Cache, InputAdmission, InputRead, Execute, Determinism, Acceptance, CasPublication, CoordinatorCache, Explanation, Publication});
protocol_enum!(FailureKind, "Machine-readable executor failure classification.", "snake_case", {Resources, Graph, Hash, Ddc, Cas, Publish, CommitUncertain, MissingSpec, UnknownSpec, UnknownDirtyJob, DuplicateAsset, DescriptorMismatch, InvalidOutput, NonDeterministic, Explanation});
result_type!(CommitUncertainty, "Exact candidate transaction identity for reconciliation, not proof of publication.", {transaction_id: String, revision: u64, manifest_hash: String, publication_hash: Option<String>});
result_type!(BuildFailure, "Bounded diagnostic emitted by the CLI, not an inferred cancellation.", {phase: NodePhase, kind: FailureKind, message: String, commit_uncertainty: Option<CommitUncertainty>});
result_type!(PreparedOutput, "Prepared bytes may exist even when acceptance/publication fails.", {content_hash: String, bytes: u64});
result_type!(CacheBypass, "Reasons cache reuse was bypassed.", {dirty: bool, determinism: bool, non_cacheable: bool});
result_type!(NodeCompletion, "Real terminal node evidence; dispatch does not imply a processor call.", {job_id: String, asset_id: String, artifact_key: Option<String>, prepared_output: Option<PreparedOutput>, outcome: NodeOutcome, cache: CacheDisposition, cache_bypass: Option<CacheBypass>, processor_calls: u64, determinism: DeterminismStatus, phase: NodePhase, failure: Option<BuildFailure>});

/// Typed payloads of the CLI's coordinator-ordered DAG observations.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(
    tag = "event",
    content = "result",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ExecutionEventKind {
    /// Proposed revision, not evidence of a committed revision.
    BuildStarted { revision: u64 },
    /// Number of nodes that must eventually have terminal reports.
    GraphPrepared { node_count: usize },
    /// Scheduler readiness, not worker start time.
    NodeReady { job_id: String },
    /// Dispatch includes cache validation; a processor may never run.
    NodeDispatched {
        job_id: String,
        artifact_key: String,
    },
    /// Accepted, failed, abandoned, or not-run report.
    NodeCompleted(NodeCompletion),
    /// Durable revision publication acknowledged by the executor.
    PublicationCommitted {
        revision: u64,
        build_manifest_hash: String,
    },
    /// Build terminal, preceding the distinct command terminal.
    BuildCompleted {
        outcome: BuildOutcome,
        failure: Option<BuildFailure>,
    },
}
/// One validated observation, retaining both independent protocol sequences.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionEvent {
    /// Contiguous sequence across the entire CLI invocation.
    pub sequence: usize,
    /// Contiguous sequence within this observed build, starting at zero.
    pub execution_sequence: u64,
    /// Exact structured evidence, never a synthetic percentage.
    pub kind: ExecutionEventKind,
}
/// Validated prefix of an invocation, retained even on failure or cancellation.
/// Storage is bounded by invocation event, byte, and node-entry budgets. Taking
/// a snapshot clones that prefix; hosts should retain only snapshots they need.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PipelineProgress {
    /// A genuine command start was received.
    pub command_started: bool,
    /// CLI terminal exit code, not an assertion that the OS exit has matched.
    pub command_exit_code: Option<i32>,
    /// Ordered, typed DAG observations received so far.
    pub events: Vec<ExecutionEvent>,
}
type SharedProgress = Arc<Mutex<PipelineProgress>>;
fn progress_snapshot(progress: &SharedProgress) -> PipelineProgress {
    progress.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
/// Signature verification status actually reported by the CLI.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SignatureStatus {
    /// No signature.
    Unsigned,
    /// Signature written in this operation.
    Signed,
    /// Signature exists but was not verified.
    PresentUnverified,
    /// Verified with an explicit public key.
    VerifiedPublicKey,
    /// Verified with a trust policy.
    VerifiedTrustPolicy,
}
/// Successful command-specific result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PipelineOutput {
    /// Import result.
    Import(PublishResult),
    /// Build result.
    Build(PublishResult),
    /// Cooked runtime package.
    Package(PackageResult),
    /// Validated runtime package.
    Validate(PackageResult),
    /// Store inspection.
    Inspect(InspectResult),
}
/// Complete output, available only after terminal JSONL and matching process exit.
#[derive(Debug)]
pub struct PipelineCompletion {
    /// Strongly typed CLI result.
    pub output: PipelineOutput,
    /// Exact stderr diagnostics; never substituted for structured success.
    pub stderr: Vec<u8>,
    /// Actual JSONL envelopes consumed, including DAG observations.
    pub event_count: usize,
    /// Validated build evidence, also available while running through the job.
    pub progress: PipelineProgress,
    snapshot: Option<ContentSnapshotToken>,
}
impl PipelineCompletion {
    /// Recheck immediately before host publication, including after checked poll.
    /// This fences editor acceptance, not CLI store writes already performed.
    pub fn ensure_current(&self, catalog: &ContentCatalog) -> Result<(), PipelineError> {
        match &self.snapshot {
            Some(token) if catalog.matches_snapshot(token) => Ok(()),
            Some(_) => Err(PipelineError::StaleCatalog),
            None => Err(PipelineError::CheckedPollRequired),
        }
    }
}

/// Cloneable service. Configure its trusted executable and project root once.
#[derive(Clone, Debug)]
pub struct Pipeline {
    executable: PathBuf,
    root: PathBuf,
    limits: PipelineLimits,
    active: Arc<AtomicUsize>,
}
impl Pipeline {
    /// Validate configuration without spawning or reading the filesystem.
    pub fn new(
        executable: PathBuf,
        project_root: PathBuf,
        limits: PipelineLimits,
    ) -> Result<Self, PipelineError> {
        if [
            limits.max_in_flight,
            limits.max_request_bytes,
            limits.max_path_bytes,
            limits.max_output_bytes,
            limits.max_line_bytes,
            limits.max_event_bytes,
            limits.max_events,
            limits.max_entries,
        ]
        .contains(&0)
            || limits.max_source_bytes == 0
            || limits.timeout.is_zero()
            || Instant::now().checked_add(limits.timeout).is_none()
        {
            return Err(PipelineError::InvalidRequest(
                "nonzero representable limits required".into(),
            ));
        }
        native(&executable, limits.max_path_bytes)?;
        native(&project_root, limits.max_path_bytes)?;
        if executable
            .as_os_str()
            .len()
            .saturating_add(project_root.as_os_str().len())
            > limits.max_request_bytes
        {
            return Err(PipelineError::Budget("request"));
        }
        Ok(Self {
            executable,
            root: project_root,
            limits,
            active: Arc::new(AtomicUsize::new(0)),
        })
    }
    /// Editor entry: bind an exact identity/path to the checked Cook catalog.
    /// No alternate native source or opaque mapping file is accepted.
    pub fn submit_checked(
        &self,
        checked: &ValidatedCatalog<'_>,
        request: PipelineRequest,
    ) -> Result<PipelineJob, PipelineError> {
        if checked.operation() != ValidationOperation::Cook {
            return Err(PipelineError::WrongOperation);
        }
        if let Some(source) = request.source()
            && checked
                .catalog()
                .get(source.asset)
                .is_none_or(|a| a.path != source.logical_path)
        {
            return Err(PipelineError::UnauthorizedAsset);
        }
        self.submit(request, Some(checked.catalog().snapshot_token()))
    }
    /// Unvalidated diagnostic transport. UI mutation actions must use checked submission.
    pub fn submit_unvalidated(
        &self,
        request: PipelineRequest,
    ) -> Result<PipelineJob, PipelineError> {
        self.submit(request, None)
    }
    fn submit(
        &self,
        request: PipelineRequest,
        snapshot: Option<ContentSnapshotToken>,
    ) -> Result<PipelineJob, PipelineError> {
        let args = arguments(&request, &self.root, self.limits)?;
        let total = args
            .iter()
            .try_fold(
                self.executable
                    .as_os_str()
                    .len()
                    .saturating_add(self.root.as_os_str().len()),
                |n, a| n.checked_add(a.len()),
            )
            .ok_or(PipelineError::Budget("request"))?;
        if total > self.limits.max_request_bytes {
            return Err(PipelineError::Budget("request"));
        }
        let deadline = Instant::now()
            .checked_add(self.limits.timeout)
            .ok_or_else(|| PipelineError::InvalidRequest("deadline overflow".into()))?;
        self.active
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.limits.max_in_flight).then_some(n + 1)
            })
            .map_err(|_| PipelineError::Busy)?;
        let permit = Permit(self.active.clone());
        let cancelled = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));
        let pid = Arc::new(AtomicU32::new(0));
        let evidence = Arc::new(Mutex::new(PipelineProgress::default()));
        let worker_evidence = evidence.clone();
        let (cancel, progress, process) = (cancelled.clone(), started.clone(), pid.clone());
        let (exe, root, limits) = (self.executable.clone(), self.root.clone(), self.limits);
        let worker_snapshot = snapshot.clone();
        let worker_request = request.clone();
        let worker = thread::Builder::new()
            .name("prism-asset-pipeline".into())
            .spawn(move || {
                run(
                    &exe,
                    &root,
                    &args,
                    &worker_request,
                    limits,
                    deadline,
                    &cancel,
                    &progress,
                    &process,
                    worker_evidence,
                )
                .map(|mut done| {
                    done.snapshot = worker_snapshot;
                    done
                })
            })
            .map_err(|e| PipelineError::Io(format!("start supervisor: {e}")))?;
        Ok(PipelineJob {
            worker: Some(worker),
            cancelled,
            started,
            pid,
            snapshot,
            request,
            evidence,
            _permit: permit,
        })
    }
}
struct Permit(Arc<AtomicUsize>);
impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
/// One asynchronous invocation. Drop cancels and joins its direct-child supervisor.
pub struct PipelineJob {
    worker: Option<JoinHandle<Result<PipelineCompletion, PipelineError>>>,
    cancelled: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    pid: Arc<AtomicU32>,
    snapshot: Option<ContentSnapshotToken>,
    request: PipelineRequest,
    evidence: SharedProgress,
    _permit: Permit,
}
impl PipelineJob {
    /// Request cooperative cancellation followed by direct-child kill/wait.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    /// Direct child PID once spawned, retained after reaping for diagnostics.
    #[must_use]
    pub fn process_id(&self) -> Option<u32> {
        match self.pid.load(Ordering::Acquire) {
            0 => None,
            n => Some(n),
        }
    }
    /// True after a genuine `command_started` event; no invented percentage.
    #[must_use]
    pub fn has_started(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }
    /// Snapshot genuine observations, including the last validated prefix after
    /// cancellation, protocol/transport failure, or consuming a terminal poll.
    /// This does not authorize editor publication or imply OS process success.
    #[must_use]
    pub fn progress(&self) -> PipelineProgress {
        progress_snapshot(&self.evidence)
    }
    /// Diagnostic-only poll. Checked jobs require `poll_checked`.
    pub fn poll(&mut self) -> Poll<Result<PipelineCompletion, PipelineError>> {
        if self.snapshot.is_some() {
            return Poll::Ready(Err(PipelineError::CheckedPollRequired));
        }
        self.take_ready()
    }
    /// Reject an obsolete exact snapshot and cancel its still-running child.
    /// Recheck completion before later host publication with `ensure_current`.
    pub fn poll_checked(
        &mut self,
        catalog: &ContentCatalog,
    ) -> Poll<Result<PipelineCompletion, PipelineError>> {
        if !self
            .snapshot
            .as_ref()
            .is_some_and(|token| catalog.matches_snapshot(token))
        {
            self.cancel();
            return Poll::Ready(Err(PipelineError::StaleCatalog));
        }
        self.take_ready()
    }
    fn take_ready(&mut self) -> Poll<Result<PipelineCompletion, PipelineError>> {
        match self.worker.as_ref() {
            Some(worker) if !worker.is_finished() => return Poll::Pending,
            None => return Poll::Ready(Err(PipelineError::WorkerStopped)),
            _ => {}
        }
        Poll::Ready(
            self.worker
                .take()
                .expect("worker checked")
                .join()
                .unwrap_or(Err(PipelineError::WorkerStopped)),
        )
    }
    /// Publish import/build or single-asset package lifecycle into `TaskStore`.
    /// Validate/inspect have no matching task kind and are rejected. Call once per
    /// frame; completed poll consumes the handle and task transition.
    pub fn poll_task_checked(
        &mut self,
        catalog: &ContentCatalog,
        tasks: &mut TaskStore,
        id: ContentTaskId,
    ) -> Result<Poll<Result<PipelineCompletion, PipelineError>>, TaskError> {
        let task = tasks.get(id).ok_or(TaskError::UnknownTask(id))?;
        let matches = match (&self.request, &task.kind) {
            (
                PipelineRequest::Import { source, .. } | PipelineRequest::Build { source, .. },
                TaskKind::Import { asset },
            ) => source.asset == *asset,
            (PipelineRequest::Package { source, .. }, TaskKind::Export { assets }) => {
                assets.as_slice() == [source.asset]
            }
            _ => false,
        };
        if !matches || !matches!(task.state, TaskState::Queued | TaskState::Running) {
            return Err(TaskError::InvalidState(id));
        }
        if task.state == TaskState::Queued {
            tasks.start(id)?;
        }
        let result = self.poll_checked(catalog);
        if let Poll::Ready(done) = &result {
            match done {
                Ok(_) => {
                    tasks.succeed(id)?;
                }
                Err(PipelineError::Cancelled) => {
                    tasks.cancel(id)?;
                }
                Err(error) => {
                    tasks.fail(id, error.to_string())?;
                }
            }
        }
        Ok(result)
    }
}
impl Drop for PipelineJob {
    fn drop(&mut self) {
        self.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
fn native(path: &Path, limit: usize) -> Result<&str, PipelineError> {
    let value = path
        .to_str()
        .ok_or_else(|| PipelineError::InvalidRequest("non-UTF8 native path".into()))?;
    if !path.is_absolute() || value.contains(['\0', '\\']) || value.len() > limit {
        return Err(PipelineError::InvalidRequest(format!(
            "invalid absolute native path: {path:?}"
        )));
    }
    Ok(value)
}
fn logical(path: &str, limit: usize) -> Result<(), PipelineError> {
    if path.len() > limit
        || path.contains(['\0', '\\', ':'])
        || path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == "..")
    {
        return Err(PipelineError::InvalidRequest(format!(
            "invalid exact logical path: {path:?}"
        )));
    }
    Ok(())
}
fn arguments(
    request: &PipelineRequest,
    root: &Path,
    limits: PipelineLimits,
) -> Result<Vec<String>, PipelineError> {
    let mut args = vec![
        "--json".into(),
        request.command().into(),
        "--store".into(),
        native(request.store(), limits.max_path_bytes)?.into(),
    ];
    if let Some(source) = request.source() {
        logical(&source.logical_path, limits.max_path_bytes)?;
        if source.asset.raw() == 0 {
            return Err(PipelineError::InvalidRequest(
                "asset-id zero cannot reserve source artifact".into(),
            ));
        }
        args.extend([
            "--asset-id".into(),
            source.asset.raw().to_string(),
            "--logical-path".into(),
            source.logical_path.clone(),
        ]);
    }
    match request {
        PipelineRequest::Import {
            source,
            verify_determinism,
            ..
        }
        | PipelineRequest::Build {
            source,
            verify_determinism,
            ..
        } => {
            let path = root.join(&source.logical_path);
            args.extend([
                "--source".into(),
                native(&path, limits.max_path_bytes)?.into(),
            ]);
            if *verify_determinism {
                args.push("--verify-determinism".into());
            }
        }
        PipelineRequest::Package { output, .. } => args.extend([
            "--output".into(),
            native(output, limits.max_path_bytes)?.into(),
        ]),
        PipelineRequest::Validate { package, .. } => args.extend([
            "--package".into(),
            native(package, limits.max_path_bytes)?.into(),
        ]),
        PipelineRequest::Inspect { .. } => {}
    }
    Ok(args)
}

fn checkpoint(cancel: &AtomicBool, deadline: Instant) -> Result<(), PipelineError> {
    if cancel.load(Ordering::Acquire) {
        return Err(PipelineError::Cancelled);
    }
    if Instant::now() >= deadline {
        return Err(PipelineError::TimedOut);
    }
    Ok(())
}
fn source_preflight(
    root: &Path,
    request: &PipelineRequest,
    limits: PipelineLimits,
) -> Result<(), PipelineError> {
    if let PipelineRequest::Import { source, .. } | PipelineRequest::Build { source, .. } = request
    {
        let mut path = root.to_path_buf();
        for component in source.logical_path.split('/') {
            path.push(component);
            let metadata = std::fs::symlink_metadata(&path)
                .map_err(|e| PipelineError::Io(format!("source metadata {path:?}: {e}")))?;
            if metadata.file_type().is_symlink() {
                return Err(PipelineError::InvalidRequest(format!(
                    "source symlink rejected: {path:?}"
                )));
            }
        }
        let metadata = std::fs::metadata(&path)
            .map_err(|e| PipelineError::Io(format!("source metadata {path:?}: {e}")))?;
        if !metadata.is_file() {
            return Err(PipelineError::InvalidRequest(format!(
                "source is not a regular file: {path:?}"
            )));
        }
        if metadata.len() > limits.max_source_bytes {
            return Err(PipelineError::Budget("source bytes"));
        }
    }
    Ok(())
}
struct ChildGuard(Option<Child>);
impl ChildGuard {
    fn stop(&mut self) -> io::Result<()> {
        let Some(child) = self.0.as_mut() else {
            return Ok(());
        };
        match child.try_wait()? {
            Some(_) => {}
            None => {
                if let Err(kill_error) = child.kill()
                    && child.try_wait()?.is_none()
                {
                    return Err(kill_error);
                }
            }
        }
        child.wait()?;
        self.0 = None;
        Ok(())
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[cfg(unix)]
fn run(
    executable: &Path,
    root: &Path,
    args: &[String],
    request: &PipelineRequest,
    limits: PipelineLimits,
    deadline: Instant,
    cancel: &AtomicBool,
    started: &AtomicBool,
    pid: &AtomicU32,
    evidence: SharedProgress,
) -> Result<PipelineCompletion, PipelineError> {
    use std::os::{fd::OwnedFd, unix::net::UnixStream};
    checkpoint(cancel, deadline)?;
    source_preflight(root, request, limits)?;
    checkpoint(cancel, deadline)?;
    let pair = || UnixStream::pair().map_err(|e| PipelineError::Io(format!("output socket: {e}")));
    let (mut stdout, child_stdout) = pair()?;
    let (mut stderr, child_stderr) = pair()?;
    stdout
        .set_nonblocking(true)
        .and_then(|()| stderr.set_nonblocking(true))
        .map_err(|e| PipelineError::Io(format!("nonblocking output: {e}")))?;
    let child = Command::new(executable)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(OwnedFd::from(child_stdout)))
        .stderr(Stdio::from(OwnedFd::from(child_stderr)))
        .spawn()
        .map_err(|e| PipelineError::Io(format!("spawn {executable:?}: {e}")))?;
    pid.store(child.id(), Ordering::Release);
    let mut child = ChildGuard(Some(child));
    let result = (|| {
        let mut parser = Protocol::new(request, evidence);
        let mut diagnostics = Vec::new();
        let mut line = Vec::new();
        let mut output_bytes = 0usize;
        let (mut out_eof, mut err_eof) = (false, false);
        let mut status = None;
        let mut buffer = [0u8; 4096];
        loop {
            checkpoint(cancel, deadline)?;
            // One bounded read per stream per iteration prevents a flood from
            // starving cancellation, stderr draining, or process status checks.
            for channel in 0..2 {
                let (stream, eof) = if channel == 0 {
                    (&mut stdout, &mut out_eof)
                } else {
                    (&mut stderr, &mut err_eof)
                };
                if *eof {
                    continue;
                }
                match stream.read(&mut buffer) {
                    Ok(0) => *eof = true,
                    Ok(count) => {
                        output_bytes = output_bytes
                            .checked_add(count)
                            .ok_or(PipelineError::Budget("output bytes"))?;
                        if output_bytes > limits.max_output_bytes {
                            return Err(PipelineError::Budget("output bytes"));
                        }
                        if channel == 1 {
                            diagnostics.extend_from_slice(&buffer[..count]);
                        } else {
                            for &byte in &buffer[..count] {
                                if byte == b'\n' {
                                    parser.accept(&line, limits, started)?;
                                    line.clear();
                                } else {
                                    if line.len() >= limits.max_line_bytes {
                                        return Err(PipelineError::Budget("line bytes"));
                                    }
                                    line.push(byte);
                                }
                            }
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(e) => return Err(PipelineError::Io(format!("read process output: {e}"))),
                }
            }
            if status.is_none() {
                status = child
                    .0
                    .as_mut()
                    .expect("child retained")
                    .try_wait()
                    .map_err(|e| PipelineError::Io(format!("wait child: {e}")))?;
            }
            if let Some(status) = status
                && out_eof
                && err_eof
            {
                if !line.is_empty() {
                    return Err(PipelineError::Protocol(
                        "truncated JSONL line (missing LF)".into(),
                    ));
                }
                checkpoint(cancel, deadline)?;
                return parser.finish(status, diagnostics, request, limits);
            }
            thread::sleep(Duration::from_millis(2));
        }
    })();
    let cleanup = child.stop();
    match cleanup {
        Ok(()) => result,
        Err(error) => Err(PipelineError::Cleanup {
            cause: Box::new(
                result
                    .err()
                    .unwrap_or_else(|| PipelineError::Io("cleanup after success".into())),
            ),
            message: error.to_string(),
        }),
    }
}
#[cfg(not(unix))]
fn run(
    _executable: &Path,
    _root: &Path,
    _args: &[String],
    _request: &PipelineRequest,
    _limits: PipelineLimits,
    _deadline: Instant,
    _cancel: &AtomicBool,
    _started: &AtomicBool,
    _pid: &AtomicU32,
    _evidence: SharedProgress,
) -> Result<PipelineCompletion, PipelineError> {
    Err(PipelineError::UnsupportedPlatform)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema_version: u32,
    sequence: usize,
    event: String,
    command: String,
    result: Value,
    error: Value,
    exit_code: Value,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CliError {
    code: String,
    message: String,
}
#[derive(Default)]
struct NodeState {
    ready: bool,
    dispatched: Option<String>,
    completion: Option<NodeCompletion>,
}
struct BuildState {
    revision: u64,
    node_count: Option<usize>,
    nodes: BTreeMap<String, NodeState>,
    assets: BTreeSet<String>,
    publication: Option<String>,
    completed: Option<BuildOutcome>,
}
fn protocol(message: &str) -> PipelineError {
    PipelineError::Protocol(message.into())
}
impl BuildFailure {
    fn valid(&self, revision: u64) -> bool {
        match (&self.kind, &self.commit_uncertainty) {
            (FailureKind::CommitUncertain, Some(identity)) => {
                self.phase == NodePhase::Publication
                    && identity.revision == revision
                    && identity.transaction_id.len() == 32
                    && identity
                        .transaction_id
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    && hex(&identity.manifest_hash)
                    && identity.publication_hash.as_ref().is_none_or(|h| hex(h))
            }
            (FailureKind::CommitUncertain, None) | (_, Some(_)) => false,
            (_, None) => true,
        }
    }
}
impl BuildState {
    fn all_completed(&self) -> bool {
        self.node_count == Some(self.nodes.len())
            && self.nodes.values().all(|n| n.completion.is_some())
    }
    fn all_accepted(&self) -> bool {
        self.all_completed()
            && self.nodes.values().all(|n| {
                n.completion
                    .as_ref()
                    .is_some_and(|c| c.outcome == NodeOutcome::Accepted)
            })
    }
    fn accept(
        &mut self,
        event: &ExecutionEventKind,
        limits: PipelineLimits,
        verify_determinism: bool,
    ) -> Result<(), PipelineError> {
        if self.completed.is_some() {
            return Err(protocol("execution event after build terminal"));
        }
        match event {
            ExecutionEventKind::GraphPrepared { node_count } => {
                if self.node_count.is_some() {
                    return Err(protocol("duplicate graph_prepared"));
                }
                if *node_count > limits.max_entries {
                    return Err(PipelineError::Budget("build nodes"));
                }
                self.node_count = Some(*node_count);
            }
            ExecutionEventKind::NodeReady { job_id }
            | ExecutionEventKind::NodeDispatched { job_id, .. } => {
                let node = self.node(job_id)?;
                match event {
                    ExecutionEventKind::NodeReady { .. }
                        if !node.ready && node.completion.is_none() =>
                    {
                        node.ready = true;
                    }
                    ExecutionEventKind::NodeDispatched { artifact_key, .. }
                        if node.ready
                            && node.dispatched.is_none()
                            && node.completion.is_none()
                            && hex(artifact_key) =>
                    {
                        node.dispatched = Some(artifact_key.clone());
                    }
                    _ => return Err(protocol("duplicate or out-of-order readiness/dispatch")),
                }
            }
            ExecutionEventKind::NodeCompleted(report) => {
                let expected_calls = if verify_determinism { 2 } else { 1 };
                if !decimal(&report.asset_id)
                    || report.artifact_key.as_ref().is_some_and(|k| !hex(k))
                    || report
                        .prepared_output
                        .as_ref()
                        .is_some_and(|p| !hex(&p.content_hash))
                    || (report.outcome == NodeOutcome::Failed) != report.failure.is_some()
                    || (report.cache == CacheDisposition::Bypass) != report.cache_bypass.is_some()
                    || report.cache_bypass.as_ref().is_some_and(|b| {
                        !(b.dirty || b.determinism || b.non_cacheable)
                            || b.determinism != verify_determinism
                    })
                    || report.processor_calls > expected_calls
                    || (report.cache == CacheDisposition::Hit && report.processor_calls != 0)
                    || (report.determinism == DeterminismStatus::Verified
                        && report.processor_calls != 2)
                    || (report.outcome == NodeOutcome::NotRun && report.processor_calls != 0)
                    || (!verify_determinism
                        && report.determinism != DeterminismStatus::NotRequested)
                    // Before cache admission even a verification request has
                    // default evidence. Afterwards it must bypass reuse.
                    || (verify_determinism
                        && report.cache != CacheDisposition::NotChecked
                        && (report.cache != CacheDisposition::Bypass
                            || report.determinism == DeterminismStatus::NotRequested))
                    || (report.outcome == NodeOutcome::Accepted
                        && report.processor_calls
                            != if report.cache == CacheDisposition::Hit {
                                0
                            } else {
                                expected_calls
                            })
                    || report
                        .failure
                        .as_ref()
                        .is_some_and(|f| {
                            f.phase != report.phase
                                || !f.valid(self.revision)
                                || f.kind == FailureKind::CommitUncertain
                        })
                    || self.assets.contains(&report.asset_id)
                {
                    return Err(protocol("inconsistent node completion evidence"));
                }
                let node = self.node(&report.job_id)?;
                if node.completion.is_some()
                    || node
                        .dispatched
                        .as_ref()
                        .is_some_and(|key| report.artifact_key.as_ref() != Some(key))
                    || (matches!(
                        report.outcome,
                        NodeOutcome::Accepted | NodeOutcome::Abandoned
                    ) && node.dispatched.is_none())
                    || (report.outcome == NodeOutcome::NotRun && node.dispatched.is_some())
                    || (report.outcome == NodeOutcome::Accepted
                        && (report.prepared_output.is_none()
                            || report.artifact_key.is_none()
                            || matches!(
                                report.cache,
                                CacheDisposition::NotChecked | CacheDisposition::Unverified
                            )
                            || report.determinism == DeterminismStatus::NotCompleted))
                {
                    return Err(protocol("duplicate or out-of-order node completion"));
                }
                node.completion = Some(report.clone());
                self.assets.insert(report.asset_id.clone());
            }
            ExecutionEventKind::PublicationCommitted {
                revision,
                build_manifest_hash,
            } => {
                if self.publication.is_some()
                    || *revision != self.revision
                    || !hex(build_manifest_hash)
                    || !self.all_accepted()
                {
                    return Err(protocol(
                        "publication before accepted graph or mismatched revision/hash",
                    ));
                }
                self.publication = Some(build_manifest_hash.clone());
            }
            ExecutionEventKind::BuildCompleted { outcome, failure } => {
                if (self.node_count.is_some() && !self.all_completed())
                    || ((*outcome == BuildOutcome::Published) != self.publication.is_some())
                    || ((*outcome != BuildOutcome::Published) != failure.is_some())
                    || ((*outcome == BuildOutcome::CommitUncertain)
                        != failure
                            .as_ref()
                            .is_some_and(|f| f.kind == FailureKind::CommitUncertain))
                    || failure.as_ref().is_some_and(|f| !f.valid(self.revision))
                    || (*outcome == BuildOutcome::CommitUncertain && !self.all_accepted())
                {
                    return Err(protocol(
                        "inconsistent build terminal or missing node reports",
                    ));
                }
                self.completed = Some(*outcome);
            }
            ExecutionEventKind::BuildStarted { .. } => {
                return Err(protocol("duplicate build_started"))
            }
        }
        Ok(())
    }
    fn node(&mut self, job: &str) -> Result<&mut NodeState, PipelineError> {
        let count = self
            .node_count
            .ok_or_else(|| protocol("node event before graph_prepared"))?;
        if self.publication.is_some()
            || !decimal(job)
            || (!self.nodes.contains_key(job) && self.nodes.len() >= count)
        {
            return Err(protocol(
                "invalid/excess node identity or node event after publication",
            ));
        }
        Ok(self.nodes.entry(job.into()).or_default())
    }
    fn validate_result(
        &self,
        output: &PipelineOutput,
        request: &PipelineRequest,
    ) -> Result<(), PipelineError> {
        let (PipelineOutput::Import(result) | PipelineOutput::Build(result)) = output else {
            return Err(protocol(
                "execution evidence attached to a non-build result",
            ));
        };
        let verify = request.verify_determinism();
        let hits = self
            .nodes
            .values()
            .filter(|n| {
                n.completion
                    .as_ref()
                    .is_some_and(|r| r.cache == CacheDisposition::Hit)
            })
            .count();
        let artifacts: BTreeMap<_, _> = result
            .artifacts
            .iter()
            .map(|a| (a.asset_id.as_str(), a))
            .collect();
        if self.completed != Some(BuildOutcome::Published)
            || result.revision != self.revision
            || self.publication.as_ref() != Some(&result.build_manifest_hash)
            || result.artifacts.len() != self.nodes.len()
            || result.cache_hits != hits
            || result.determinism_verified_jobs != verify.then_some(self.nodes.len())
            || self.nodes.values().any(|n| {
                let Some(report) = &n.completion else {
                    return true;
                };
                (verify && report.determinism != DeterminismStatus::Verified)
                    || !artifacts.get(report.asset_id.as_str()).is_some_and(|a| {
                        report.artifact_key.as_ref() == Some(&a.artifact_key)
                            && report.prepared_output.as_ref().is_some_and(|p| {
                                p.content_hash == a.content_hash && p.bytes == a.bytes
                            })
                    })
            })
        {
            return Err(protocol(
                "command result differs from build/publication evidence",
            ));
        }
        Ok(())
    }
}
struct Protocol {
    command: &'static str,
    verify_determinism: bool,
    events: usize,
    bytes: usize,
    terminal: Option<(Value, Option<CliError>, i32)>,
    build: Option<BuildState>,
    progress: SharedProgress,
}
impl Protocol {
    fn new(request: &PipelineRequest, progress: SharedProgress) -> Self {
        Self {
            command: request.command(),
            verify_determinism: request.verify_determinism(),
            events: 0,
            bytes: 0,
            terminal: None,
            build: None,
            progress,
        }
    }
    fn accept(
        &mut self,
        bytes: &[u8],
        limits: PipelineLimits,
        started: &AtomicBool,
    ) -> Result<(), PipelineError> {
        if bytes.len() > limits.max_line_bytes {
            return Err(PipelineError::Budget("line bytes"));
        }
        if self.events >= limits.max_events {
            return Err(PipelineError::Budget("event count"));
        }
        self.bytes = self
            .bytes
            .checked_add(bytes.len())
            .ok_or(PipelineError::Budget("event bytes"))?;
        if self.bytes > limits.max_event_bytes {
            return Err(PipelineError::Budget("event bytes"));
        }
        let event: Envelope = serde_json::from_slice(bytes)
            .map_err(|e| PipelineError::Protocol(format!("event {}: {e}", self.events)))?;
        if event.schema_version != 1
            || event.sequence != self.events
            || event.command != self.command
            || self.terminal.is_some()
        {
            return Err(PipelineError::Protocol(
                "schema/command/sequence or duplicate terminal mismatch".into(),
            ));
        }
        if self.events == 0 && event.event != "command_started" {
            return Err(protocol("first event must be command_started"));
        }
        match event.event.as_str() {
            "command_started"
                if self.events == 0
                    && event.result.is_null()
                    && event.error.is_null()
                    && event.exit_code.is_null() =>
            {
                self.progress
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .command_started = true;
                started.store(true, Ordering::Release);
            }
            "command_succeeded"
                if event.result.is_object()
                    && event.error.is_null()
                    && event.exit_code.as_i64() == Some(0) =>
            {
                if matches!(self.command, "import" | "build")
                    && self
                        .build
                        .as_ref()
                        .is_none_or(|b| b.completed != Some(BuildOutcome::Published))
                {
                    return Err(protocol(
                        "successful build command without a published build terminal",
                    ));
                }
                self.terminal = Some((event.result, None, 0));
                self.progress
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .command_exit_code = Some(0);
            }
            "command_failed"
                if event.result.is_null() && matches!(event.exit_code.as_i64(), Some(1 | 2)) =>
            {
                if self.build.as_ref().is_some_and(|b| b.completed.is_none()) {
                    return Err(protocol("command terminal before build_completed"));
                }
                let error: CliError = serde_json::from_value(event.error)
                    .map_err(|e| PipelineError::Protocol(format!("CLI error: {e}")))?;
                if error.code.is_empty() || error.message.is_empty() {
                    return Err(PipelineError::Protocol("empty CLI error".into()));
                }
                self.terminal = Some((
                    Value::Null,
                    Some(error),
                    event.exit_code.as_i64().expect("checked exit") as i32,
                ));
                self.progress
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .command_exit_code =
                    Some(event.exit_code.as_i64().expect("checked exit") as i32);
            }
            name if !name.starts_with("command_")
                && matches!(self.command, "import" | "build")
                && event.error.is_null()
                && event.exit_code.is_null() =>
            {
                self.accept_execution(event.sequence, name, event.result, limits)?;
            }
            _ => return Err(protocol("unexpected lifecycle event or payload")),
        }
        self.events += 1;
        Ok(())
    }
    fn accept_execution(
        &mut self,
        sequence: usize,
        name: &str,
        mut payload: Value,
        limits: PipelineLimits,
    ) -> Result<(), PipelineError> {
        let execution_sequence = payload
            .as_object_mut()
            .and_then(|p| p.remove("execution_sequence"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| protocol("missing/invalid execution_sequence"))?;
        if u64::try_from(self.events - 1).ok() != Some(execution_sequence) {
            return Err(protocol("out-of-order execution_sequence"));
        }
        let kind: ExecutionEventKind =
            decode(serde_json::json!({"event": name, "result": payload}))?;
        match (&mut self.build, &kind) {
            (None, ExecutionEventKind::BuildStarted { revision }) => {
                self.build = Some(BuildState {
                    revision: *revision,
                    node_count: None,
                    nodes: BTreeMap::new(),
                    assets: BTreeSet::new(),
                    publication: None,
                    completed: None,
                });
            }
            (Some(build), _) => build.accept(&kind, limits, self.verify_determinism)?,
            _ => return Err(protocol("execution event before build_started")),
        }
        self.progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .push(ExecutionEvent {
                sequence,
                execution_sequence,
                kind,
            });
        Ok(())
    }
    fn finish(
        self,
        status: ExitStatus,
        stderr: Vec<u8>,
        request: &PipelineRequest,
        limits: PipelineLimits,
    ) -> Result<PipelineCompletion, PipelineError> {
        let Some((value, error, code)) = self.terminal else {
            if !status.success() {
                return Err(PipelineError::CommandFailed {
                    exit_code: status.code(),
                    code: None,
                    message: None,
                    stderr,
                });
            }
            return Err(PipelineError::Protocol("missing terminal event".into()));
        };
        if status.code() != Some(code) {
            return Err(PipelineError::Protocol(format!(
                "terminal exit {code} differs from OS exit {:?}",
                status.code()
            )));
        }
        if let Some(error) = error {
            return Err(PipelineError::CommandFailed {
                exit_code: status.code(),
                code: Some(error.code),
                message: Some(error.message),
                stderr,
            });
        }
        count_entries(&value, limits.max_entries)?;
        let output = decode_output(value, request)?;
        if let Some(build) = &self.build {
            build.validate_result(&output, request)?;
        }
        Ok(PipelineCompletion {
            output,
            stderr,
            event_count: self.events,
            progress: progress_snapshot(&self.progress),
            snapshot: None,
        })
    }
}
fn count_entries(value: &Value, limit: usize) -> Result<(), PipelineError> {
    fn visit(value: &Value, count: &mut usize, limit: usize) -> Result<(), PipelineError> {
        match value {
            Value::Array(values) => {
                *count = count
                    .checked_add(values.len())
                    .ok_or(PipelineError::Budget("result entries"))?;
                if *count > limit {
                    return Err(PipelineError::Budget("result entries"));
                }
                for value in values {
                    visit(value, count, limit)?;
                }
            }
            Value::Object(values) => {
                for value in values.values() {
                    visit(value, count, limit)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut count = 0;
    visit(value, &mut count, limit)
}
fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, PipelineError> {
    serde_json::from_value(value).map_err(|e| PipelineError::Protocol(format!("typed result: {e}")))
}
fn hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn decimal(value: &str) -> bool {
    value.parse::<u128>().is_ok_and(|n| n.to_string() == value)
}
fn artifacts_valid(artifacts: &[ArtifactResult]) -> bool {
    let mut ids = alloc::collections::BTreeSet::new();
    artifacts.iter().all(|a| {
        decimal(&a.asset_id)
            && ids.insert(&a.asset_id)
            && !a.kind.is_empty()
            && hex(&a.artifact_key)
            && hex(&a.content_hash)
            && a.dependencies.iter().all(|d| hex(d))
    })
}
fn decode_output(value: Value, request: &PipelineRequest) -> Result<PipelineOutput, PipelineError> {
    let invalid =
        || PipelineError::Protocol("inconsistent result identity, counts, paths or hashes".into());
    match request {
        PipelineRequest::Import { source, .. } | PipelineRequest::Build { source, .. } => {
            let result: PublishResult = decode(value)?;
            if result.image_asset_id != source.asset.raw().to_string()
                || result.image_width == 0
                || result.image_height == 0
                || result.image_mip_levels == 0
                || ![
                    &result.build_manifest_hash,
                    &result.source_artifact_key,
                    &result.image_artifact_key,
                    &result.image_content_hash,
                ]
                .into_iter()
                .all(|s| hex(s))
                || !artifacts_valid(&result.artifacts)
                || !result.artifacts.iter().any(|a| {
                    a.asset_id == result.image_asset_id
                        && a.artifact_key == result.image_artifact_key
                        && a.content_hash == result.image_content_hash
                })
            {
                return Err(invalid());
            }
            Ok(if matches!(request, PipelineRequest::Import { .. }) {
                PipelineOutput::Import(result)
            } else {
                PipelineOutput::Build(result)
            })
        }
        PipelineRequest::Package { output, .. }
        | PipelineRequest::Validate {
            package: output, ..
        } => {
            let result: PackageResult = decode(value)?;
            if ![&result.build_manifest_hash, &result.runtime_manifest_hash]
                .into_iter()
                .all(|s| hex(s))
                || result.container_count != result.containers.len()
                || Path::new(&result.output_directory) != output
                || result.containers.iter().any(|c| !hex(&c.content_hash))
                || result
                    .files
                    .iter()
                    .any(|f| !hex(&f.content_hash) || logical(&f.path, usize::MAX).is_err())
            {
                return Err(invalid());
            }
            Ok(if matches!(request, PipelineRequest::Package { .. }) {
                PipelineOutput::Package(result)
            } else {
                PipelineOutput::Validate(result)
            })
        }
        PipelineRequest::Inspect { .. } => {
            let result: InspectResult = decode(value)?;
            if result.asset_count != result.artifacts.len()
                || !artifacts_valid(&result.artifacts)
                || result.current_revision.is_some() != result.build_manifest_hash.is_some()
                || result.build_manifest_hash.as_ref().is_some_and(|h| !hex(h))
            {
                return Err(invalid());
            }
            Ok(PipelineOutput::Inspect(result))
        }
    }
}

#[cfg(all(test, unix))]
mod protocol_tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::process::ExitStatusExt;

    fn request() -> PipelineRequest {
        PipelineRequest::Build {
            source: PipelineAsset {
                asset: AssetId::from_raw(7),
                logical_path: "image.png".into(),
            },
            store: PathBuf::from("/store"),
            verify_determinism: false,
        }
    }
    fn envelope(name: &str, result: Value) -> Value {
        json!({"schema_version":1,"sequence":0,"event":name,"command":"build",
            "result":result,"error":null,"exit_code":null})
    }
    fn renumber(events: &mut [Value]) {
        for (i, e) in events.iter_mut().enumerate() {
            e["sequence"] = json!(i);
            if !e["event"].as_str().unwrap().starts_with("command_") {
                e["result"]["execution_sequence"] = json!(i - 1);
            }
        }
    }
    fn success() -> Vec<Value> {
        let key = "a".repeat(64);
        let hash = "b".repeat(64);
        let manifest = "c".repeat(64);
        let result = json!({"revision":0,"build_manifest_hash":manifest,
            "source_artifact_key":key,"image_artifact_key":key,"image_asset_id":"7",
            "image_content_hash":hash,"image_width":1,"image_height":1,"image_mip_levels":1,
            "cache_hits":0,"determinism_verified_jobs":null,"artifacts":[{
                "asset_id":"7","artifact_key":key,"kind":"image","schema":1,"bytes":4,
                "content_hash":hash,"dependencies":[]}]});
        let mut events = vec![
            envelope("command_started", Value::Null),
            envelope("build_started", json!({"revision":0})),
            envelope("graph_prepared", json!({"node_count":1})),
            envelope("node_ready", json!({"job_id":"1"})),
            envelope("node_dispatched", json!({"job_id":"1","artifact_key":key})),
            envelope(
                "node_completed",
                json!({"job_id":"1","asset_id":"7","artifact_key":key,
                "prepared_output":{"content_hash":hash,"bytes":4},"outcome":"accepted",
                "cache":"miss","cache_bypass":null,"processor_calls":1,
                "determinism":"not_requested","phase":"CoordinatorCache","failure":null}),
            ),
            envelope(
                "publication_committed",
                json!({"revision":0,"build_manifest_hash":manifest}),
            ),
            envelope(
                "build_completed",
                json!({"outcome":"published","failure":null}),
            ),
            envelope("command_succeeded", result),
        ];
        events.last_mut().unwrap()["exit_code"] = json!(0);
        renumber(&mut events);
        events
    }
    fn parse(events: &[Value], limits: PipelineLimits) -> Result<Protocol, PipelineError> {
        parse_for(events, limits, &request())
    }
    fn parse_for(
        events: &[Value],
        limits: PipelineLimits,
        request: &PipelineRequest,
    ) -> Result<Protocol, PipelineError> {
        let mut p = Protocol::new(request, Arc::new(Mutex::new(PipelineProgress::default())));
        for e in events {
            p.accept(
                &serde_json::to_vec(e).unwrap(),
                limits,
                &AtomicBool::new(false),
            )?;
        }
        Ok(p)
    }
    fn finish(events: &[Value], exit: i32) -> Result<PipelineCompletion, PipelineError> {
        parse(events, PipelineLimits::default())?.finish(
            ExitStatus::from_raw(exit << 8),
            b"diagnostic".to_vec(),
            &request(),
            PipelineLimits::default(),
        )
    }
    fn failed_terminal(e: &mut Value) {
        e["event"] = json!("command_failed");
        e["result"] = Value::Null;
        e["error"] = json!({"code":"build_error","message":"primary failure"});
        e["exit_code"] = json!(1);
    }
    fn uncertainty() -> Value {
        json!({"transaction_id":"d".repeat(32),"revision":0,
            "manifest_hash":"c".repeat(64),"publication_hash":null})
    }
    fn failure(kind: &str) -> Value {
        let mut failure = json!({"phase":"Publication","kind":kind,"message":"publication failed"});
        if kind == "commit_uncertain" {
            failure["commit_uncertainty"] = uncertainty();
        }
        failure
    }
    fn uncertain() -> Vec<Value> {
        let mut events = success();
        events.remove(6);
        events[6]["result"] =
            json!({"outcome":"commit_uncertain","failure":failure("commit_uncertain")});
        failed_terminal(events.last_mut().unwrap());
        renumber(&mut events);
        events
    }

    #[test]
    fn accepts_cold_warm_and_verified_evidence_without_invented_progress() {
        for mode in 0..3 {
            let mut e = success();
            let mut req = request();
            if mode == 1 {
                e[5]["result"]["cache"] = json!("hit");
                e[5]["result"]["processor_calls"] = json!(0);
                e[8]["result"]["cache_hits"] = json!(1);
            } else if mode == 2 {
                e[5]["result"]["cache"] = json!("bypass");
                e[5]["result"]["cache_bypass"] =
                    json!({"dirty":false,"determinism":true,"non_cacheable":false});
                e[5]["result"]["processor_calls"] = json!(2);
                e[5]["result"]["determinism"] = json!("verified");
                e[8]["result"]["determinism_verified_jobs"] = json!(1);
                if let PipelineRequest::Build {
                    verify_determinism, ..
                } = &mut req
                {
                    *verify_determinism = true;
                }
            }
            let done = parse_for(&e, PipelineLimits::default(), &req)
                .unwrap()
                .finish(
                    ExitStatus::from_raw(0),
                    vec![],
                    &req,
                    PipelineLimits::default(),
                )
                .unwrap();
            assert_eq!(done.event_count, 9);
            assert_eq!(done.progress.events.len(), 7);
            assert_eq!(done.progress.events[4].execution_sequence, 4);
            let ExecutionEventKind::NodeCompleted(report) = &done.progress.events[4].kind else {
                panic!("node report")
            };
            assert_eq!(report.processor_calls, [1, 0, 2][mode]);
        }
    }

    #[test]
    fn accepted_cache_evidence_requires_actual_calls_and_request_bound_bypass() {
        let dirty = json!({"dirty":true,"determinism":false,"non_cacheable":false});
        let non_cacheable = json!({"dirty":false,"determinism":false,"non_cacheable":true});
        let verified = json!({"dirty":false,"determinism":true,"non_cacheable":false});
        let empty = json!({"dirty":false,"determinism":false,"non_cacheable":false});
        for (cache, calls, determinism, bypass, verify, valid) in [
            ("miss", 0, "not_requested", Value::Null, false, false),
            ("miss", 2, "not_requested", Value::Null, false, false),
            ("miss", u64::MAX, "not_requested", Value::Null, false, false),
            (
                "invalid_blob",
                0,
                "not_requested",
                Value::Null,
                false,
                false,
            ),
            ("invalid_blob", 1, "not_requested", Value::Null, false, true),
            ("bypass", 1, "not_requested", empty, false, false),
            ("bypass", 0, "not_requested", dirty.clone(), false, false),
            ("bypass", 1, "not_requested", dirty.clone(), false, true),
            ("bypass", 1, "not_requested", non_cacheable, false, true),
            ("bypass", 2, "verified", verified.clone(), false, false),
            ("bypass", 1, "not_requested", verified.clone(), false, false),
            ("miss", 2, "verified", Value::Null, false, false),
            ("miss", 2, "verified", Value::Null, true, false),
            ("invalid_blob", 2, "verified", Value::Null, true, false),
            ("hit", 0, "not_requested", Value::Null, true, false),
            ("bypass", 2, "verified", dirty, true, false),
            ("bypass", 1, "verified", verified.clone(), true, false),
            ("bypass", 2, "not_completed", verified.clone(), true, false),
            ("bypass", 2, "verified", verified, true, true),
        ] {
            for import in [false, true] {
                let mut req = request();
                if let PipelineRequest::Build {
                    verify_determinism, ..
                } = &mut req
                {
                    *verify_determinism = verify;
                }
                if import {
                    let PipelineRequest::Build { source, store, .. } = req else {
                        unreachable!()
                    };
                    req = PipelineRequest::Import {
                        source,
                        store,
                        verify_determinism: verify,
                    };
                }
                let mut events = success();
                for event in &mut events {
                    event["command"] = json!(req.command());
                }
                events[5]["result"]["cache"] = json!(cache);
                events[5]["result"]["processor_calls"] = json!(calls);
                events[5]["result"]["determinism"] = json!(determinism);
                events[5]["result"]["cache_bypass"] = bypass.clone();
                events[8]["result"]["determinism_verified_jobs"] =
                    if verify { json!(1) } else { Value::Null };
                let limits = PipelineLimits::default();
                let mut parser = parse_for(&events[..5], limits, &req).unwrap();
                let before = progress_snapshot(&parser.progress);
                let accepted = parser.accept(
                    &serde_json::to_vec(&events[5]).unwrap(),
                    limits,
                    &AtomicBool::new(false),
                );
                assert_eq!(
                    accepted.is_ok(),
                    valid,
                    "{cache}/{calls}/{determinism}/{verify}"
                );
                if !valid {
                    assert!(matches!(accepted, Err(PipelineError::Protocol(_))));
                    assert_eq!(progress_snapshot(&parser.progress), before);
                } else {
                    parse_for(&events, limits, &req)
                        .unwrap()
                        .finish(ExitStatus::from_raw(0), vec![], &req, limits)
                        .unwrap();
                }
            }
        }
    }

    #[test]
    fn verification_failure_preserves_zero_call_and_unadmitted_node_evidence() {
        let mut req = request();
        if let PipelineRequest::Build {
            verify_determinism, ..
        } = &mut req
        {
            *verify_determinism = true;
        }
        for (cache, bypass, determinism) in [
            ("not_checked", Value::Null, "not_requested"),
            (
                "bypass",
                json!({"dirty":false,"determinism":true,"non_cacheable":false}),
                "not_completed",
            ),
        ] {
            for not_run in [false, true] {
                let mut events = success();
                events.remove(6);
                events[5]["result"]["outcome"] = json!(if not_run { "not_run" } else { "failed" });
                events[5]["result"]["prepared_output"] = Value::Null;
                events[5]["result"]["cache"] = json!(cache);
                events[5]["result"]["cache_bypass"] = bypass.clone();
                events[5]["result"]["processor_calls"] = json!(0);
                events[5]["result"]["determinism"] = json!(determinism);
                events[5]["result"]["phase"] = json!("Validation");
                let mut error = failure("graph");
                error["phase"] = json!("Validation");
                events[5]["result"]["failure"] = if not_run { Value::Null } else { error.clone() };
                events[6]["result"] = json!({"outcome":"failed","failure":error});
                failed_terminal(events.last_mut().unwrap());
                events.remove(4); // Preparation can fail before the wave dispatches.
                renumber(&mut events);
                let parser = parse_for(&events, PipelineLimits::default(), &req).unwrap();
                assert_eq!(progress_snapshot(&parser.progress).events.len(), 5);
                assert!(matches!(
                    parser.finish(
                        ExitStatus::from_raw(1 << 8),
                        vec![],
                        &req,
                        PipelineLimits::default()
                    ),
                    Err(PipelineError::CommandFailed { .. })
                ));
            }
        }
    }

    #[test]
    fn rejects_unknown_envelopes_payloads_and_classifications() {
        for (index, pointer, value) in [
            (0, "/extra", json!(true)),
            (1, "/result/extra", json!(true)),
            (2, "/event", json!("graph_unknown")),
            (5, "/result/extra", json!(true)),
            (5, "/result/cache", json!("maybe_hit")),
            (5, "/result/phase", json!("Unknown")),
            (5, "/result/prepared_output/extra", json!(true)),
            (5, "/result/determinism", json!("probably_verified")),
            (
                5,
                "/result/cache_bypass",
                json!({"dirty":false,"determinism":true,"non_cacheable":false,"extra":true}),
            ),
            (7, "/result/outcome", json!("probably_published")),
            (
                7,
                "/result/failure",
                json!({"phase":"Publication","kind":"unknown_failure","message":"error"}),
            ),
        ] {
            let mut e = success();
            let (parent, field) = pointer.rsplit_once('/').unwrap();
            e[index]
                .pointer_mut(parent)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert(field.into(), value);
            assert!(
                matches!(
                    parse(&e, PipelineLimits::default()),
                    Err(PipelineError::Protocol(_))
                ),
                "{pointer}"
            );
        }
    }

    #[test]
    fn rejects_sequence_identity_and_duplicate_events() {
        for index in 0..9 {
            let mut e = success();
            e[index]["sequence"] = json!(99);
            assert!(parse(&e, PipelineLimits::default()).is_err());
            let mut e = success();
            e[index]["command"] = json!("inspect");
            assert!(parse(&e, PipelineLimits::default()).is_err());
            let mut e = success();
            let duplicate = e[index].clone();
            e.insert(index + 1, duplicate);
            renumber(&mut e);
            assert!(
                parse(&e, PipelineLimits::default()).is_err(),
                "duplicate {index}"
            );
        }
        for index in 1..8 {
            let mut e = success();
            e[index]["result"]["execution_sequence"] = json!(99);
            assert!(parse(&e, PipelineLimits::default()).is_err());
        }
    }

    #[test]
    fn rejects_missing_prerequisites_and_inconsistent_node_reports() {
        for index in 0..8 {
            let mut e = success();
            e.remove(index);
            // A missing start is rejected before an internal sequence is examined.
            if index == 0 {
                e[0]["sequence"] = json!(0);
            } else {
                renumber(&mut e);
            }
            assert!(
                parse(&e, PipelineLimits::default()).is_err(),
                "missing {index}"
            );
        }
        for (field, value) in [
            ("job_id", json!("01")),
            ("artifact_key", json!("d".repeat(64))),
            ("asset_id", json!("340282366920938463463374607431768211456")),
            ("outcome", json!("failed")),
            ("prepared_output", Value::Null),
            ("cache", json!("bypass")),
            ("determinism", json!("verified")),
        ] {
            let mut e = success();
            e[5]["result"][field] = value;
            assert!(parse(&e, PipelineLimits::default()).is_err(), "{field}");
        }
        let mut e = success();
        e[6]["result"]["revision"] = json!(1);
        assert!(parse(&e, PipelineLimits::default()).is_err());
    }

    #[test]
    fn exact_event_byte_line_and_node_budgets_are_enforced() {
        let events = success();
        let bytes: usize = events
            .iter()
            .map(|e| serde_json::to_vec(e).unwrap().len())
            .sum();
        let line = events
            .iter()
            .map(|e| serde_json::to_vec(e).unwrap().len())
            .max()
            .unwrap();
        let exact = PipelineLimits {
            max_events: events.len(),
            max_event_bytes: bytes,
            max_line_bytes: line,
            ..PipelineLimits::default()
        };
        assert!(parse(&events, exact).is_ok());
        for (limits, expected) in [
            (
                PipelineLimits {
                    max_events: events.len() - 1,
                    ..exact
                },
                "event count",
            ),
            (
                PipelineLimits {
                    max_event_bytes: bytes - 1,
                    ..exact
                },
                "event bytes",
            ),
            (
                PipelineLimits {
                    max_line_bytes: line - 1,
                    ..exact
                },
                "line bytes",
            ),
        ] {
            assert!(
                matches!(parse(&events, limits), Err(PipelineError::Budget(b)) if b == expected)
            );
        }
        let mut e = success();
        e[2]["result"]["node_count"] = json!(usize::MAX);
        assert!(matches!(
            parse(&e, exact),
            Err(PipelineError::Budget("build nodes"))
        ));
        assert!(matches!(
            parse(&events, exact).unwrap().finish(
                ExitStatus::from_raw(0),
                vec![],
                &request(),
                PipelineLimits {
                    max_entries: 1,
                    ..exact
                }
            ),
            Ok(_)
        ));
        let mut e = success();
        e[8]["result"]["artifacts"][0]["dependencies"] = json!(["d".repeat(64)]);
        assert!(matches!(
            parse(&e, PipelineLimits::default()).unwrap().finish(
                ExitStatus::from_raw(0),
                vec![],
                &request(),
                PipelineLimits {
                    max_entries: 1,
                    ..PipelineLimits::default()
                }
            ),
            Err(PipelineError::Budget("result entries"))
        ));
    }

    #[test]
    fn rejects_terminal_result_or_os_exit_disagreement_and_missing_terminal() {
        for (pointer, value) in [
            ("/revision", json!(1)),
            ("/build_manifest_hash", json!("d".repeat(64))),
            ("/artifacts/0/bytes", json!(5)),
            ("/cache_hits", json!(1)),
            ("/determinism_verified_jobs", json!(1)),
            ("/artifacts/0/content_hash", json!("d".repeat(64))),
        ] {
            let mut e = success();
            *e[8]["result"].pointer_mut(pointer).unwrap() = value;
            assert!(
                matches!(finish(&e, 0), Err(PipelineError::Protocol(_))),
                "{pointer}"
            );
        }
        assert!(matches!(
            finish(&success(), 1),
            Err(PipelineError::Protocol(_))
        ));
        let mut e = success();
        e.pop();
        assert!(matches!(finish(&e, 0), Err(PipelineError::Protocol(_))));
        assert!(matches!(
            finish(&e, 1),
            Err(PipelineError::CommandFailed { code: None, .. })
        ));
        let mut e = success();
        e[8]["result"]["extra"] = json!(true);
        assert!(matches!(finish(&e, 0), Err(PipelineError::Protocol(_))));
    }

    #[test]
    fn failure_and_uncertain_never_become_success_but_postpublication_command_failure_is_valid() {
        for outcome in ["failed", "commit_uncertain"] {
            let mut e = success();
            e.remove(6);
            e[6]["result"] = json!({"outcome":outcome,"failure":failure(if outcome == "failed" { "publish" } else { "commit_uncertain" })});
            renumber(&mut e);
            assert!(matches!(finish(&e, 0), Err(PipelineError::Protocol(_))));
            failed_terminal(e.last_mut().unwrap());
            assert!(matches!(
                finish(&e, 1),
                Err(PipelineError::CommandFailed { code: Some(_), .. })
            ));
        }
        let mut e = success();
        failed_terminal(e.last_mut().unwrap());
        assert!(matches!(
            finish(&e, 1),
            Err(PipelineError::CommandFailed { .. })
        ));
        let p = parse(&e, PipelineLimits::default()).unwrap();
        assert!(matches!(
            progress_snapshot(&p.progress).events[5].kind,
            ExecutionEventKind::PublicationCommitted { .. }
        ));
        for (outcome, kind) in [
            ("failed", "commit_uncertain"),
            ("commit_uncertain", "publish"),
        ] {
            let mut e = success();
            e.remove(6);
            e[6]["result"] = json!({"outcome":outcome,"failure":failure(kind)});
            failed_terminal(e.last_mut().unwrap());
            renumber(&mut e);
            assert!(matches!(
                parse(&e, PipelineLimits::default()),
                Err(PipelineError::Protocol(_))
            ));
        }
    }

    #[test]
    fn commit_uncertainty_requires_ready_accepted_graph_and_publication_phase() {
        let mut invalid = Vec::new();
        let mut no_graph = uncertain();
        no_graph.drain(2..6);
        invalid.push(no_graph);
        let mut incomplete = uncertain();
        incomplete.remove(5);
        invalid.push(incomplete);
        for outcome in ["failed", "abandoned", "not_run"] {
            let mut events = uncertain();
            events[5]["result"]["outcome"] = json!(outcome);
            if outcome == "failed" {
                let mut error = failure("graph");
                error["phase"] = json!("CoordinatorCache");
                events[5]["result"]["failure"] = error;
            } else if outcome == "not_run" {
                events[5]["result"]["artifact_key"] = Value::Null;
                events[5]["result"]["prepared_output"] = Value::Null;
                events[5]["result"]["cache"] = json!("not_checked");
                events[5]["result"]["processor_calls"] = json!(0);
                events.remove(4);
            }
            invalid.push(events);
        }
        for phase in [
            "Admission",
            "Key",
            "Validation",
            "Cache",
            "InputAdmission",
            "InputRead",
            "Execute",
            "Determinism",
            "Acceptance",
            "CasPublication",
            "CoordinatorCache",
            "Explanation",
        ] {
            let mut events = uncertain();
            events[6]["result"]["failure"]["phase"] = json!(phase);
            invalid.push(events);
        }
        for mut events in invalid {
            renumber(&mut events);
            let terminal = events.len() - 2;
            let mut parser = parse(&events[..terminal], PipelineLimits::default()).unwrap();
            let before = progress_snapshot(&parser.progress);
            assert!(matches!(
                parser.accept(
                    &serde_json::to_vec(&events[terminal]).unwrap(),
                    PipelineLimits::default(),
                    &AtomicBool::new(false),
                ),
                Err(PipelineError::Protocol(_))
            ));
            assert_eq!(progress_snapshot(&parser.progress), before);
            assert_eq!(parser.build.as_ref().unwrap().completed, None);
        }
    }

    #[test]
    fn commit_uncertainty_identity_is_strict_and_retained_on_failure() {
        for publication in [Value::Null, json!("e".repeat(64))] {
            let mut events = uncertain();
            events[1]["result"]["revision"] = json!(u64::MAX);
            events[6]["result"]["failure"]["commit_uncertainty"]["revision"] = json!(u64::MAX);
            events[6]["result"]["failure"]["commit_uncertainty"]["publication_hash"] =
                publication.clone();
            let parser = parse(&events, PipelineLimits::default()).unwrap();
            let progress = parser.progress.clone();
            let before = progress_snapshot(&progress);
            let ExecutionEventKind::BuildCompleted {
                outcome: BuildOutcome::CommitUncertain,
                failure: Some(error),
            } = &before.events.last().unwrap().kind
            else {
                panic!("uncertain terminal")
            };
            assert_eq!(
                error.commit_uncertainty,
                Some(CommitUncertainty {
                    transaction_id: "d".repeat(32),
                    revision: u64::MAX,
                    manifest_hash: "c".repeat(64),
                    publication_hash: publication.as_str().map(ToString::to_string),
                })
            );
            assert!(!before
                .events
                .iter()
                .any(|e| matches!(e.kind, ExecutionEventKind::PublicationCommitted { .. })));
            assert!(matches!(
                parser.finish(
                    ExitStatus::from_raw(1 << 8),
                    vec![],
                    &request(),
                    PipelineLimits::default()
                ),
                Err(PipelineError::CommandFailed { .. })
            ));
            assert_eq!(progress_snapshot(&progress), before);
        }
        // Optional fields may be absent on the wire; identity itself may not.
        let mut events = uncertain();
        events[6]["result"]["failure"]["commit_uncertainty"]
            .as_object_mut()
            .unwrap()
            .remove("publication_hash");
        assert!(parse(&events, PipelineLimits::default()).is_ok());
        for (field, value) in [
            ("transaction_id", json!("d".repeat(31))),
            ("transaction_id", json!("d".repeat(33))),
            ("transaction_id", json!("D".repeat(32))),
            ("transaction_id", json!("g".repeat(32))),
            ("transaction_id", Value::Null),
            ("revision", json!(1)),
            ("revision", json!("0")),
            ("revision", json!(-1)),
            ("revision", json!(0.5)),
            ("manifest_hash", json!("c".repeat(63))),
            ("manifest_hash", json!("C".repeat(64))),
            ("manifest_hash", Value::Null),
            ("publication_hash", json!("e".repeat(65))),
            ("publication_hash", json!("E".repeat(64))),
            ("publication_hash", json!(true)),
            ("extra", json!(true)),
        ] {
            let mut events = uncertain();
            events[6]["result"]["failure"]["commit_uncertainty"][field] = value;
            assert!(
                matches!(
                    parse(&events, PipelineLimits::default()),
                    Err(PipelineError::Protocol(_))
                ),
                "{field}"
            );
        }
        for field in ["transaction_id", "revision", "manifest_hash"] {
            let mut events = uncertain();
            events[6]["result"]["failure"]["commit_uncertainty"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert!(
                parse(&events, PipelineLimits::default()).is_err(),
                "missing {field}"
            );
        }
        for absent in [false, true] {
            let mut events = uncertain();
            let error = events[6]["result"]["failure"].as_object_mut().unwrap();
            if absent {
                error.remove("commit_uncertainty");
            } else {
                error.insert("commit_uncertainty".into(), Value::Null);
            }
            assert!(parse(&events, PipelineLimits::default()).is_err());
        }
    }

    #[test]
    fn ordinary_failures_cannot_carry_uncertainty_and_nodes_cannot_claim_it() {
        for kind in [
            "resources",
            "graph",
            "hash",
            "ddc",
            "cas",
            "publish",
            "missing_spec",
            "unknown_spec",
            "unknown_dirty_job",
            "duplicate_asset",
            "descriptor_mismatch",
            "invalid_output",
            "non_deterministic",
            "explanation",
        ] {
            let mut events = uncertain();
            events[6]["result"]["outcome"] = json!("failed");
            events[6]["result"]["failure"]["kind"] = json!(kind);
            assert!(parse(&events, PipelineLimits::default()).is_err(), "{kind}");
        }
        for kind in ["graph", "commit_uncertain"] {
            let mut events = uncertain();
            let mut error = failure(kind);
            error["commit_uncertainty"] = uncertainty();
            events[5]["result"]["outcome"] = json!("failed");
            events[5]["result"]["phase"] = json!("Publication");
            events[5]["result"]["failure"] = error;
            assert!(
                parse(&events[..6], PipelineLimits::default()).is_err(),
                "node {kind}"
            );
        }
    }

    #[test]
    fn admission_failure_reports_not_run_without_readiness_or_dispatch() {
        let mut e = success();
        e.drain(3..5);
        e.remove(4);
        e[3]["result"]["outcome"] = json!("not_run");
        e[3]["result"]["artifact_key"] = Value::Null;
        e[3]["result"]["prepared_output"] = Value::Null;
        e[3]["result"]["cache"] = json!("not_checked");
        e[3]["result"]["processor_calls"] = json!(0);
        e[3]["result"]["phase"] = json!("Admission");
        e[4]["result"] = json!({"outcome":"failed","failure":failure("resources")});
        failed_terminal(e.last_mut().unwrap());
        renumber(&mut e);
        assert!(matches!(
            finish(&e, 1),
            Err(PipelineError::CommandFailed { .. })
        ));
        // Failure before executor admission remains the old two-event command failure.
        let mut early = vec![e[0].clone(), e.last().unwrap().clone()];
        renumber(&mut early);
        assert!(matches!(
            finish(&early, 1),
            Err(PipelineError::CommandFailed { .. })
        ));
    }
}
