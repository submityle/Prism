//! Summaries of real executor callbacks. Never infer processor execution from
//! dispatch, nor revision publication from a prepared/accepted node descriptor.

use crate::output::Output;
use prism_asset_build_core::executor::observation::{
    BuildEvent, BuildEventKind, BuildObserver, BuildOutcome, CacheDisposition, DeterminismStatus,
    NodeFailure, NodeOutcome,
};
use serde_json::{json, Value};
use std::io::Write;

fn failure(error: &NodeFailure) -> Value {
    // Diagnostics are not machine keys and never include unbounded plugin text.
    let message: String = error.message.chars().take(4096).collect();
    let mut result = json!({"phase": format!("{:?}", error.phase), "kind": failure_kind(error), "message": message});
    if let Some(identity) = &error.commit_uncertainty {
        result["commit_uncertainty"] = json!({
            "transaction_id": identity.transaction_id.to_hex(),
            "revision": identity.revision.0,
            "manifest_hash": identity.manifest_hash.to_hex(),
            "publication_hash": identity.publication_hash.map(|hash| hash.to_hex()),
        });
    }
    result
}

fn failure_kind(error: &NodeFailure) -> &'static str {
    use prism_asset_build_core::executor::observation::NodeFailureKind as K;
    match &error.kind {
        K::Resources(_) => "resources",
        K::Graph(_) => "graph",
        K::Hash => "hash",
        K::Ddc => "ddc",
        K::Cas => "cas",
        K::Publish => "publish",
        K::CommitUncertain => "commit_uncertain",
        K::MissingSpec(_) => "missing_spec",
        K::UnknownSpec(_) => "unknown_spec",
        K::UnknownDirtyJob(_) => "unknown_dirty_job",
        K::DuplicateAsset(_) => "duplicate_asset",
        K::DescriptorMismatch(_) => "descriptor_mismatch",
        K::InvalidOutput(_, _) => "invalid_output",
        K::NonDeterministic(_) => "non_deterministic",
        K::Explanation => "explanation",
    }
}

impl<W: Write> BuildObserver for Output<W> {
    fn on_event(&mut self, event: &BuildEvent) -> Result<(), String> {
        let (name, mut result) = match &event.kind {
            BuildEventKind::BuildStarted { revision } => {
                ("build_started", json!({"revision": revision.0}))
            }
            BuildEventKind::GraphReady { nodes } => {
                ("graph_prepared", json!({"node_count": nodes.len()}))
            }
            BuildEventKind::NodeReady { job } => {
                ("node_ready", json!({"job_id": job.0.to_string()}))
            }
            BuildEventKind::NodeDispatched { job, key } => (
                "node_dispatched",
                json!({
                    "job_id": job.0.to_string(), "artifact_key": key.to_hex(),
                }),
            ),
            BuildEventKind::NodeFinished { job, report } => {
                let (outcome, error) = match &report.outcome {
                    NodeOutcome::Accepted => ("accepted", Value::Null),
                    NodeOutcome::Failed(error) => ("failed", failure(error)),
                    NodeOutcome::Abandoned => ("abandoned", Value::Null),
                    NodeOutcome::NotRun => ("not_run", Value::Null),
                };
                let cache = match report.evidence.cache {
                    CacheDisposition::NotChecked => "not_checked",
                    CacheDisposition::Unverified => "unverified",
                    CacheDisposition::Hit => "hit",
                    CacheDisposition::Miss => "miss",
                    CacheDisposition::InvalidBlob => "invalid_blob",
                    CacheDisposition::Bypass(_) => "bypass",
                };
                let bypass = match report.evidence.cache {
                    CacheDisposition::Bypass(flags) => json!({"dirty": flags.dirty,
                        "determinism": flags.determinism, "non_cacheable": flags.non_cacheable}),
                    _ => Value::Null,
                };
                let determinism = match report.evidence.determinism {
                    DeterminismStatus::NotRequested => "not_requested",
                    DeterminismStatus::NotCompleted => "not_completed",
                    DeterminismStatus::Verified => "verified",
                };
                (
                    "node_completed",
                    json!({
                        "job_id": job.0.to_string(), "asset_id": report.asset.0.to_string(),
                        "artifact_key": report.key.map(|key| key.to_hex()),
                        "prepared_output": report.descriptor.as_ref().map(|descriptor| json!({
                            "content_hash": descriptor.content_hash.to_hex(), "bytes": descriptor.byte_len,
                        })),
                        "outcome": outcome, "cache": cache, "cache_bypass": bypass,
                        "processor_calls": report.evidence.processor_calls, "determinism": determinism,
                        "phase": format!("{:?}", report.evidence.phase), "failure": error,
                    }),
                )
            }
            BuildEventKind::PublicationCommitted {
                revision,
                manifest_hash,
            } => (
                "publication_committed",
                json!({"revision": revision.0, "build_manifest_hash": manifest_hash.to_hex()}),
            ),
            BuildEventKind::BuildFinished {
                outcome,
                failure: error,
            } => (
                "build_completed",
                json!({
                    "outcome": match outcome { BuildOutcome::Published => "published",
                        BuildOutcome::Failed => "failed", BuildOutcome::CommitUncertain => "commit_uncertain" },
                    "failure": error.as_ref().map(failure),
                }),
            ),
        };
        result["execution_sequence"] = json!(event.sequence);
        self.execution_event(name, &result);
        // Sink failures remain secondary. Even after stdout disconnects, continue
        // journaling callbacks and preserve the original executor result.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_asset_build_core::{
        BuildRevision, CommitUncertainty, ContentHash, NodeFailureKind, NodePhase, TransactionId,
    };

    #[test]
    fn uncertain_failure_serializes_exact_identity_with_or_without_package() {
        for publication_hash in [None, Some(ContentHash::digest(b"publication"))] {
            let identity = CommitUncertainty {
                transaction_id: TransactionId([0xab; 16]),
                revision: BuildRevision(42),
                manifest_hash: ContentHash::digest(b"manifest"),
                publication_hash,
            };
            let error = NodeFailure {
                phase: NodePhase::Publication,
                kind: NodeFailureKind::CommitUncertain,
                message: "diagnostics are not identity".into(),
                commit_uncertainty: Some(identity.clone()),
            };
            let encoded = failure(&error);
            assert_eq!(
                encoded,
                json!({
                    "phase":"Publication", "kind":"commit_uncertain",
                    "message":"diagnostics are not identity",
                    "commit_uncertainty": {
                        "transaction_id":"abababababababababababababababab", "revision":42,
                        "manifest_hash":identity.manifest_hash.to_hex(),
                        "publication_hash":publication_hash.map(|h| h.to_hex()),
                    },
                })
            );
        }
    }

    #[test]
    fn ordinary_failure_does_not_emit_reconciliation_identity_and_bounds_message() {
        let encoded = failure(&NodeFailure {
            phase: NodePhase::Execute,
            kind: NodeFailureKind::InvalidOutput(prism_asset_build_core::JobId(1), "invalid"),
            message: "诊".repeat(5000),
            commit_uncertainty: None,
        });
        assert!(encoded.get("commit_uncertainty").is_none());
        assert_eq!(encoded["kind"], "invalid_output");
        assert_eq!(encoded["message"].as_str().unwrap().chars().count(), 4096);
    }
}
