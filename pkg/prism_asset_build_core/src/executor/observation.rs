//! Coordinator-ordered observation of the same execution used by ordinary builds.
//!
//! `GraphReady` establishes the terminal-report set, not successful resource
//! admission. `Accepted` means coordinator acceptance, not revision publication.
//! Events describe scheduler decisions, never wall-clock worker start/finish order.

use super::{
    discard_panic_payload, ArtifactSpec, BuildExecution, BuildExecutionError, DeterminismDifference,
};
use crate::dirty::{BuildInputSnapshot, DirtySet};
use crate::graph::BuildError;
use crate::job::JobId;
use crate::resources::{BuildResources, ResourceError};
use crate::transaction::PublishError;
use crate::types::{
    ArtifactDescriptor, ArtifactKey, AssetId, BuildRevision, ContentHash, TransactionId,
};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// All execution controls, with the same defaults as serial `execute`.
#[derive(Clone, Copy, Debug)]
pub struct BuildObservationOptions<'a> {
    pub max_concurrency: usize,
    pub resources: BuildResources,
    pub verify_determinism: bool,
    pub dirty: Option<&'a DirtySet>,
    /// When provided, computed semantic invalidation takes precedence over `dirty`,
    /// exactly as in the explained executor entry points.
    pub inputs: Option<&'a BuildInputSnapshot>,
}

impl Default for BuildObservationOptions<'_> {
    fn default() -> Self {
        Self {
            max_concurrency: 1,
            resources: BuildResources::UNLIMITED,
            verify_determinism: false,
            dirty: None,
            inputs: None,
        }
    }
}

/// Called synchronously on the coordinating thread, outside publication locks.
/// Errors and unwinding panics disable the sink but cannot reject a build.
/// Like processor panics, aborting panics cannot be isolated. Observers must not
/// mutate build inputs, reenter the build, or acquire locks held by their caller.
pub trait BuildObserver {
    fn on_event(&mut self, event: &BuildEvent) -> Result<(), String>;
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildEvent {
    /// Contiguous, zero-based sequence for this observed build.
    pub sequence: u64,
    pub kind: BuildEventKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BuildEventKind {
    BuildStarted {
        revision: BuildRevision,
    },
    /// Valid topology, specs and explicit dirty IDs. Subsequent admission or
    /// publication failures still produce one terminal report per listed node.
    GraphReady {
        nodes: Vec<(JobId, AssetId)>,
    },
    NodeReady {
        job: JobId,
    },
    /// Handed to the worker wave, including its cache validation. This does not
    /// imply the processor callback ran (verified cache hits never call it).
    NodeDispatched {
        job: JobId,
        key: ArtifactKey,
    },
    NodeFinished {
        job: JobId,
        report: NodeReport,
    },
    PublicationCommitted {
        revision: BuildRevision,
        manifest_hash: ContentHash,
    },
    BuildFinished {
        outcome: BuildOutcome,
        failure: Option<NodeFailure>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildOutcome {
    Published,
    Failed,
    /// Reconcile durable state before retrying; this is not a rollback claim.
    CommitUncertain,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheBypass {
    pub dirty: bool,
    pub determinism: bool,
    pub non_cacheable: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CacheDisposition {
    #[default]
    NotChecked,
    /// An index entry exists but its contract/bytes have not passed verification.
    Unverified,
    Hit,
    /// No index entry. A missing/corrupt indexed blob is instead `InvalidBlob`.
    Miss,
    InvalidBlob,
    Bypass(CacheBypass),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DeterminismStatus {
    #[default]
    NotRequested,
    /// Requested, but two successful outputs have not passed exact comparison.
    NotCompleted,
    Verified,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NodePhase {
    #[default]
    Admission,
    Key,
    Validation,
    Cache,
    InputAdmission,
    InputRead,
    Execute,
    Determinism,
    Acceptance,
    CasPublication,
    CoordinatorCache,
    Explanation,
    Publication,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NodeEvidence {
    pub cache: CacheDisposition,
    /// Actual calls to the buffered/streaming/planned processor entry point.
    /// Input admission/read failures count zero; a callback panic counts one.
    pub processor_calls: u64,
    pub determinism: DeterminismStatus,
    pub phase: NodePhase,
}

/// Cloneable diagnostic classification. The original, unmodified typed primary
/// error remains in `ObservedBuild::result`. Graph errors retain ProcessorError
/// itself, so cancellation is never inferred from a diagnostic string.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeFailureKind {
    Resources(ResourceError),
    Graph(BuildError),
    Hash,
    Ddc,
    Cas,
    Publish,
    CommitUncertain,
    MissingSpec(JobId),
    UnknownSpec(JobId),
    UnknownDirtyJob(JobId),
    DuplicateAsset(AssetId),
    DescriptorMismatch(JobId),
    InvalidOutput(JobId, &'static str),
    NonDeterministic(DeterminismDifference),
    Explanation,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommitUncertainty {
    pub transaction_id: TransactionId,
    pub revision: BuildRevision,
    pub manifest_hash: ContentHash,
    pub publication_hash: Option<ContentHash>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeFailure {
    pub phase: NodePhase,
    pub kind: NodeFailureKind,
    pub message: String,
    /// Exact identity needed for reconciliation, never parsed from diagnostics.
    pub commit_uncertainty: Option<CommitUncertainty>,
}

impl NodeFailure {
    pub(super) fn from_error(error: &BuildExecutionError, phase: NodePhase) -> Self {
        use BuildExecutionError as E;
        let kind = match error {
            E::Resources(e) => NodeFailureKind::Resources(*e),
            E::Graph(e) => NodeFailureKind::Graph(e.clone()),
            E::Hash(_) => NodeFailureKind::Hash,
            E::Ddc(_) => NodeFailureKind::Ddc,
            E::Cas(_) => NodeFailureKind::Cas,
            E::Publish(PublishError::UnknownCommit { .. }) => NodeFailureKind::CommitUncertain,
            E::Publish(_) => NodeFailureKind::Publish,
            E::MissingSpec(id) => NodeFailureKind::MissingSpec(*id),
            E::UnknownSpec(id) => NodeFailureKind::UnknownSpec(*id),
            E::UnknownDirtyJob(id) => NodeFailureKind::UnknownDirtyJob(*id),
            E::DuplicateAsset(id) => NodeFailureKind::DuplicateAsset(*id),
            E::DescriptorMismatch(id) => NodeFailureKind::DescriptorMismatch(*id),
            E::InvalidOutput(id, why) => NodeFailureKind::InvalidOutput(*id, why),
            E::NonDeterministic(e) => NodeFailureKind::NonDeterministic(e.clone()),
            E::Explanation(_) => NodeFailureKind::Explanation,
        };
        Self {
            phase,
            kind,
            message: error.to_string(),
            commit_uncertainty: match error {
                E::Publish(PublishError::UnknownCommit {
                    transaction_id,
                    revision,
                    manifest_hash,
                    publication_hash,
                    ..
                }) => Some(CommitUncertainty {
                    transaction_id: *transaction_id,
                    revision: *revision,
                    manifest_hash: *manifest_hash,
                    publication_hash: *publication_hash,
                }),
                _ => None,
            },
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeOutcome {
    /// DDC effects and dependency release accepted by the coordinator.
    Accepted,
    Failed(NodeFailure),
    /// Dispatched, but an earlier canonical failure prevented acceptance. Its
    /// CAS output may already exist; no later DDC mutation is performed.
    Abandoned,
    NotRun,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeReport {
    pub asset: AssetId,
    pub key: Option<ArtifactKey>,
    /// Present for prepared output, including an abandoned successful peer.
    pub descriptor: Option<ArtifactDescriptor>,
    pub evidence: NodeEvidence,
    pub outcome: NodeOutcome,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObserverError {
    Returned(String),
    Panicked(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObserverFailure {
    pub sequence: u64,
    pub error: ObserverError,
}

#[derive(Debug)]
pub struct ObservedBuild {
    pub result: Result<BuildExecution, BuildExecutionError>,
    /// Complete after GraphReady, even when the event sink failed. No terminal
    /// delivery is promised to a sink disabled by an earlier error/panic.
    pub nodes: BTreeMap<JobId, NodeReport>,
    pub observer_failure: Option<ObserverFailure>,
}

struct PendingNode {
    asset: AssetId,
    key: Option<ArtifactKey>,
    evidence: NodeEvidence,
    dispatched: bool,
}

pub(super) struct Observation<'a> {
    enabled: bool,
    observer: Option<&'a mut dyn BuildObserver>,
    sequence: u64,
    pending: BTreeMap<JobId, PendingNode>,
    nodes: BTreeMap<JobId, NodeReport>,
    failure: Option<ObserverFailure>,
    active: Option<(JobId, NodePhase)>,
    phase: NodePhase,
}

impl<'a> Observation<'a> {
    pub(super) fn new(observer: Option<&'a mut dyn BuildObserver>) -> Self {
        Self {
            enabled: observer.is_some(),
            observer,
            sequence: 0,
            pending: BTreeMap::new(),
            nodes: BTreeMap::new(),
            failure: None,
            active: None,
            phase: NodePhase::Admission,
        }
    }

    pub(super) fn emit(&mut self, kind: BuildEventKind) {
        if !self.enabled {
            return;
        }
        let sequence = self.sequence;
        self.sequence += 1;
        if let Some(observer) = self.observer.as_mut() {
            let event = BuildEvent { sequence, kind };
            let error = match catch_unwind(AssertUnwindSafe(|| observer.on_event(&event))) {
                Ok(Ok(())) => return,
                Ok(Err(error)) => ObserverError::Returned(error),
                Err(payload) => {
                    let message = panic_message(payload.as_ref());
                    discard_panic_payload(payload);
                    ObserverError::Panicked(message)
                }
            };
            self.failure = Some(ObserverFailure { sequence, error });
            self.observer = None;
        }
    }

    pub(super) fn graph_ready(&mut self, order: &[JobId], specs: &BTreeMap<JobId, ArtifactSpec>) {
        if !self.enabled {
            return;
        }
        let nodes = order.iter().map(|&id| (id, specs[&id].asset)).collect();
        for &id in order {
            self.pending.insert(
                id,
                PendingNode {
                    asset: specs[&id].asset,
                    key: None,
                    evidence: NodeEvidence::default(),
                    dispatched: false,
                },
            );
        }
        self.emit(BuildEventKind::GraphReady { nodes });
    }

    pub(super) fn activate(&mut self, id: JobId, phase: NodePhase) {
        if self.enabled {
            self.phase = phase;
            self.active = Some((id, phase));
            if let Some(node) = self.pending.get_mut(&id) {
                node.evidence.phase = phase;
            }
        }
    }

    pub(super) fn phase(&mut self, phase: NodePhase) {
        self.phase = phase;
    }

    pub(super) fn clear_active(&mut self) {
        self.active = None;
    }

    pub(super) fn set_key(&mut self, id: JobId, key: ArtifactKey) {
        if let Some(node) = self.pending.get_mut(&id) {
            node.key = Some(key);
        }
    }

    pub(super) fn dispatched(&mut self, id: JobId, key: ArtifactKey) {
        if let Some(node) = self.pending.get_mut(&id) {
            node.dispatched = true;
        }
        self.emit(BuildEventKind::NodeDispatched { job: id, key });
    }

    pub(super) fn evidence(&mut self, id: JobId, evidence: NodeEvidence) {
        if let Some(node) = self.pending.get_mut(&id) {
            node.evidence = evidence;
        }
    }

    pub(super) fn terminal(
        &mut self,
        id: JobId,
        outcome: impl FnOnce() -> NodeOutcome,
        descriptor: Option<&ArtifactDescriptor>,
    ) {
        // Construct diagnostic strings/clones only when a report is needed.
        // Check pending rather than sink liveness: reports must survive sink failure.
        if let Some(node) = self.pending.remove(&id) {
            let report = NodeReport {
                asset: node.asset,
                key: node.key,
                descriptor: descriptor.cloned(),
                evidence: node.evidence,
                outcome: outcome(),
            };
            self.nodes.insert(id, report.clone());
            self.emit(BuildEventKind::NodeFinished { job: id, report });
        }
        self.clear_active();
    }

    /// Run after the execution engine has returned and released its publication
    /// locks/leases. This never performs build, DDC or transaction side effects.
    pub(super) fn finish(
        mut self,
        result: Result<BuildExecution, BuildExecutionError>,
    ) -> ObservedBuild {
        if let (Err(error), Some((id, phase))) = (&result, self.active) {
            self.terminal(
                id,
                || NodeOutcome::Failed(NodeFailure::from_error(error, phase)),
                None,
            );
        }
        let remaining: Vec<_> = self.pending.keys().copied().collect();
        for id in remaining {
            let outcome = if self.pending[&id].dispatched {
                NodeOutcome::Abandoned
            } else {
                NodeOutcome::NotRun
            };
            self.terminal(id, || outcome, None);
        }
        let (outcome, failure) = match &result {
            Ok(execution) => {
                self.emit(BuildEventKind::PublicationCommitted {
                    revision: execution.published.manifest.revision,
                    manifest_hash: execution.published.manifest_hash,
                });
                (BuildOutcome::Published, None)
            }
            Err(error) => {
                let outcome = if matches!(
                    error,
                    BuildExecutionError::Publish(PublishError::UnknownCommit { .. })
                ) {
                    BuildOutcome::CommitUncertain
                } else {
                    BuildOutcome::Failed
                };
                (outcome, Some(NodeFailure::from_error(error, self.phase)))
            }
        };
        self.emit(BuildEventKind::BuildFinished { outcome, failure });
        ObservedBuild {
            result,
            nodes: self.nodes,
            observer_failure: self.failure,
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else {
        "observer panicked with a non-string payload".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unobserved_terminal_does_not_construct_failure_diagnostics() {
        let mut observation = Observation::new(None);
        let error = BuildExecutionError::Resources(ResourceError::ZeroCpuBudget);
        let mut constructions = 0;
        observation.terminal(
            JobId(1),
            || {
                constructions += 1;
                NodeOutcome::Failed(NodeFailure::from_error(&error, NodePhase::Admission))
            },
            None,
        );
        assert_eq!(constructions, 0);
        assert!(observation.pending.is_empty());
        assert!(observation.nodes.is_empty());
    }
}
