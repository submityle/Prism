//! End-to-end coverage for the bounded asset-build pipeline protocol.

use prism_editor_content::pipeline::{
    BuildOutcome, CacheDisposition, CommitUncertainty, DeterminismStatus, ExecutionEventKind,
    FailureKind, NodeOutcome, NodePhase, Pipeline, PipelineAsset, PipelineCompletion,
    PipelineError, PipelineJob, PipelineLimits, PipelineOutput, PipelineRequest,
};
use prism_editor_content::validation::{
    ValidatedCatalog, ValidationLimits, ValidationOperation, ValidationPolicy, ValidationRegistry,
};
use prism_editor_content::{AssetId, AssetKind, AssetRecord, ContentCatalog};
use std::task::Poll;
use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5, 0x1c, 0x0c,
    0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64, 0xf8, 0x0f, 0x00,
    0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
];

fn temp() -> PathBuf {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let p = std::env::temp_dir().join(format!("prism-pipeline-{n}"));
    fs::create_dir_all(&p).expect("temp");
    p
}
fn cli() -> PathBuf {
    std::env::var_os("PRISM_ASSET_BUILD_CLI")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("/private/tmp/prism-asset-build-check/debug/prism_asset_build_cli")
        })
}
fn checked<'a>(c: &'a ContentCatalog, r: &'a ValidationRegistry) -> ValidatedCatalog<'a> {
    r.validate(c, ValidationOperation::Cook)
        .expect("validate")
        .authorize(c, r, ValidationOperation::Cook, ValidationPolicy::default())
        .expect("authorize")
}
fn wait_unchecked(mut job: PipelineJob) -> Result<PipelineCompletion, PipelineError> {
    wait_unchecked_ref(&mut job)
}
fn wait_unchecked_ref(job: &mut PipelineJob) -> Result<PipelineCompletion, PipelineError> {
    for _ in 0..10000 {
        match job.poll() {
            Poll::Ready(r) => return r,
            Poll::Pending => thread::sleep(Duration::from_millis(2)),
        }
    }
    job.cancel();
    panic!("pipeline polling bound exceeded")
}
fn wait_checked(
    mut job: PipelineJob,
    catalog: &ContentCatalog,
) -> Result<PipelineCompletion, PipelineError> {
    wait_checked_ref(&mut job, catalog)
}
fn wait_checked_ref(
    job: &mut PipelineJob,
    catalog: &ContentCatalog,
) -> Result<PipelineCompletion, PipelineError> {
    let mut previous = job.progress();
    for _ in 0..10000 {
        match job.poll_checked(catalog) {
            Poll::Ready(r) => {
                let final_progress = job.progress();
                assert!(final_progress.events.starts_with(&previous.events));
                if let Ok(done) = &r {
                    assert_eq!(done.progress, final_progress);
                }
                return r;
            }
            Poll::Pending => {
                let current = job.progress();
                assert!(current.events.starts_with(&previous.events));
                assert!(!previous.command_started || current.command_started);
                previous = current;
                thread::sleep(Duration::from_millis(2));
            }
        }
    }
    job.cancel();
    panic!("checked pipeline polling bound exceeded")
}
fn catalog() -> (ContentCatalog, ValidationRegistry) {
    let mut c = ContentCatalog::new();
    c.insert(
        AssetRecord::new(
            AssetId::from_raw(7),
            "textures/hero.png",
            AssetKind::new("texture").expect("kind"),
        )
        .expect("record"),
    )
    .expect("insert");
    (c, ValidationRegistry::new(ValidationLimits::default()))
}

fn assert_query_progress(result: &PipelineCompletion) {
    assert_eq!(result.event_count, 2);
    assert!(result.progress.command_started);
    assert_eq!(result.progress.command_exit_code, Some(0));
    assert!(result.progress.events.is_empty());
}

// mode: cold, warm, or fresh double-execution verification. Counts below come
// from real executor reports, not estimates based on the final manifest.
fn assert_publish_progress(result: &PipelineCompletion, mode: usize) {
    let (PipelineOutput::Import(published) | PipelineOutput::Build(published)) = &result.output
    else {
        panic!("expected publication");
    };
    let progress = &result.progress;
    assert!(progress.command_started);
    assert_eq!(progress.command_exit_code, Some(0));
    assert_eq!(result.event_count, progress.events.len() + 2);
    assert!(
        matches!(progress.events[0].kind, ExecutionEventKind::BuildStarted { revision } if revision == published.revision)
    );
    assert!(matches!(
        progress.events[1].kind,
        ExecutionEventKind::GraphPrepared { node_count: 2 }
    ));
    for (index, event) in progress.events.iter().enumerate() {
        assert_eq!(event.sequence, index + 1);
        assert_eq!(event.execution_sequence, index as u64);
    }
    let reports: Vec<_> = progress
        .events
        .iter()
        .filter_map(|e| match &e.kind {
            ExecutionEventKind::NodeCompleted(report) => Some(report),
            _ => None,
        })
        .collect();
    assert_eq!(reports.len(), 2);
    for report in reports {
        assert_eq!(report.outcome, NodeOutcome::Accepted);
        assert_eq!(report.processor_calls, [1, 0, 2][mode]);
        assert!(report.failure.is_none());
        assert_eq!(
            report.cache == CacheDisposition::Bypass,
            report.cache_bypass.is_some()
        );
        if let Some(bypass) = &report.cache_bypass {
            assert!(bypass.dirty || bypass.determinism || bypass.non_cacheable);
            assert_eq!(bypass.determinism, mode == 2);
        }
        if mode == 1 {
            assert_eq!(report.cache, CacheDisposition::Hit);
        } else {
            assert_ne!(report.cache, CacheDisposition::Hit);
        }
        if mode == 2 {
            assert_eq!(report.determinism, DeterminismStatus::Verified);
            assert_eq!(report.cache, CacheDisposition::Bypass);
            assert!(
                report
                    .cache_bypass
                    .as_ref()
                    .expect("bypass evidence")
                    .determinism
            );
        } else {
            assert_eq!(report.determinism, DeterminismStatus::NotRequested);
        }
        let artifact = published
            .artifacts
            .iter()
            .find(|a| a.asset_id == report.asset_id)
            .expect("artifact");
        assert_eq!(report.artifact_key.as_ref(), Some(&artifact.artifact_key));
        let prepared = report.prepared_output.as_ref().expect("prepared bytes");
        assert_eq!(prepared.content_hash, artifact.content_hash);
        assert_eq!(prepared.bytes, artifact.bytes);
    }
    assert_eq!(published.cache_hits, if mode == 1 { 2 } else { 0 });
    assert_eq!(
        published.determinism_verified_jobs,
        (mode == 2).then_some(2)
    );
    let end = progress.events.len();
    assert!(matches!(&progress.events[end - 2].kind,
        ExecutionEventKind::PublicationCommitted { revision, build_manifest_hash }
        if *revision == published.revision && *build_manifest_hash == published.build_manifest_hash));
    assert!(matches!(
        &progress.events[end - 1].kind,
        ExecutionEventKind::BuildCompleted {
            outcome: BuildOutcome::Published,
            failure: None
        }
    ));
    assert_eq!(
        progress
            .events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::PublicationCommitted { .. }))
            .count(),
        1
    );
}

#[test]
fn real_cli_import_and_build_cold_warm_and_verify_determinism_progress() {
    for import in [true, false] {
        let root = temp();
        let source = root.join("textures/hero.png");
        fs::create_dir_all(source.parent().expect("parent")).expect("parent");
        fs::write(source, PNG).expect("png");
        let store = root.join("store");
        let (c, r) = catalog();
        let auth = checked(&c, &r);
        let pipeline =
            Pipeline::new(cli(), root.clone(), PipelineLimits::default()).expect("pipeline");
        for mode in 0..3 {
            let asset = PipelineAsset {
                asset: AssetId::from_raw(7),
                logical_path: "textures/hero.png".into(),
            };
            let request = if import {
                PipelineRequest::Import {
                    source: asset,
                    store: store.clone(),
                    verify_determinism: mode == 2,
                }
            } else {
                PipelineRequest::Build {
                    source: asset,
                    store: store.clone(),
                    verify_determinism: mode == 2,
                }
            };
            let done = wait_checked(pipeline.submit_checked(&auth, request).expect("submit"), &c)
                .expect("publication");
            done.ensure_current(&c).expect("fence");
            assert_publish_progress(&done, mode);
            let (PipelineOutput::Import(result) | PipelineOutput::Build(result)) = &done.output
            else {
                unreachable!()
            };
            assert_eq!(result.revision, mode as u64);
        }
        fs::remove_dir_all(root).expect("cleanup");
    }
}

#[test]
fn real_png_import_package_validate_inspect() {
    let root = temp();
    let source = root.join("textures/hero.png");
    fs::create_dir_all(source.parent().expect("parent")).expect("parent");
    fs::write(&source, PNG).expect("png");
    let store = root.join("store");
    let output = root.join("package");
    let (c, r) = catalog();
    let auth = checked(&c, &r);
    let p = Pipeline::new(cli(), root.clone(), PipelineLimits::default()).expect("pipeline");
    let asset = PipelineAsset {
        asset: AssetId::from_raw(7),
        logical_path: "textures/hero.png".into(),
    };
    let result = wait_checked(
        p.submit_checked(
            &auth,
            PipelineRequest::Import {
                source: asset.clone(),
                store: store.clone(),
                verify_determinism: false,
            },
        )
        .expect("import"),
        &c,
    )
    .expect("import result");
    assert_publish_progress(&result, 0);
    assert!(matches!(result.output, PipelineOutput::Import(_)));
    result.ensure_current(&c).expect("fence");
    let result = wait_checked(
        p.submit_checked(
            &auth,
            PipelineRequest::Build {
                source: asset.clone(),
                store: store.clone(),
                verify_determinism: false,
            },
        )
        .expect("build"),
        &c,
    )
    .expect("build result");
    assert_publish_progress(&result, 1);
    assert!(matches!(result.output, PipelineOutput::Build(_)));
    let result = wait_checked(
        p.submit_checked(
            &auth,
            PipelineRequest::Package {
                source: asset.clone(),
                store: store.clone(),
                output: output.clone(),
            },
        )
        .expect("package"),
        &c,
    )
    .expect("package result");
    assert_query_progress(&result);
    assert!(matches!(result.output, PipelineOutput::Package(_)));
    let result = wait_checked(
        p.submit_checked(
            &auth,
            PipelineRequest::Validate {
                source: asset,
                store: store.clone(),
                package: output,
            },
        )
        .expect("validate"),
        &c,
    )
    .expect("validate result");
    assert_query_progress(&result);
    assert!(matches!(result.output, PipelineOutput::Validate(_)));
    let result = wait_unchecked(
        p.submit_unvalidated(PipelineRequest::Inspect { store })
            .expect("inspect"),
    )
    .expect("inspect result");
    assert_query_progress(&result);
    assert!(matches!(result.output, PipelineOutput::Inspect(_)));
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn real_cli_empty_inspect_and_prebuild_failure_keep_two_event_contract() {
    let root = temp();
    let pipeline = Pipeline::new(cli(), root.clone(), PipelineLimits::default()).expect("pipeline");
    let done = wait_unchecked(
        pipeline
            .submit_unvalidated(PipelineRequest::Inspect {
                store: root.join("empty"),
            })
            .expect("inspect"),
    )
    .expect("empty inspect");
    assert_query_progress(&done);
    let PipelineOutput::Inspect(result) = done.output else {
        panic!("inspect")
    };
    assert_eq!(result.current_revision, None);
    assert!(result.artifacts.is_empty());

    // The file passes the editor's preflight but fails PNG decoding before the
    // observed executor starts. No DAG events should be invented for this error.
    let source = root.join("textures/hero.png");
    fs::create_dir_all(source.parent().expect("parent")).expect("parent");
    fs::write(source, b"not a PNG").expect("invalid png");
    let (c, r) = catalog();
    let mut job = pipeline
        .submit_checked(
            &checked(&c, &r),
            PipelineRequest::Build {
                source: PipelineAsset {
                    asset: AssetId::from_raw(7),
                    logical_path: "textures/hero.png".into(),
                },
                store: root.join("failed"),
                verify_determinism: false,
            },
        )
        .expect("submit");
    assert!(matches!(
        wait_checked_ref(&mut job, &c),
        Err(PipelineError::CommandFailed {
            exit_code: Some(1),
            code: Some(_),
            ..
        })
    ));
    let progress = job.progress();
    assert!(progress.command_started);
    assert_eq!(progress.command_exit_code, Some(1));
    assert!(progress.events.is_empty());
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn checked_submission_rejects_path_substitution() {
    let root = temp();
    let (c, r) = catalog();
    let auth = checked(&c, &r);
    let p = Pipeline::new(cli(), root.clone(), PipelineLimits::default()).expect("pipeline");
    let result = p.submit_checked(
        &auth,
        PipelineRequest::Import {
            source: PipelineAsset {
                asset: AssetId::from_raw(7),
                logical_path: "textures/other.png".into(),
            },
            store: root.join("store"),
            verify_determinism: false,
        },
    );
    assert!(matches!(result, Err(PipelineError::UnauthorizedAsset)));
    fs::remove_dir_all(root).expect("cleanup");
}

#[cfg(unix)]
#[test]
fn cancellation_reaps_fixture_without_success() {
    use std::os::unix::fs::PermissionsExt;
    let root = temp();
    let executable = root.join("sleep-fixture");
    fs::write(&executable, b"#!/bin/sh\nexec /bin/sleep 30\n").expect("fixture");
    let mut permissions = fs::metadata(&executable).expect("metadata").permissions();
    permissions.set_mode(0o700);
    fs::set_permissions(&executable, permissions).expect("permissions");
    let pipeline =
        Pipeline::new(executable, root.clone(), PipelineLimits::default()).expect("pipeline");
    let mut job = pipeline
        .submit_unvalidated(PipelineRequest::Inspect {
            store: root.join("store"),
        })
        .expect("submit");
    let startup_deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < startup_deadline {
        if job.process_id().is_some() {
            break;
        }
        thread::yield_now();
    }
    assert!(job.process_id().is_some());
    job.cancel();
    assert!(matches!(
        wait_unchecked_ref(&mut job),
        Err(PipelineError::Cancelled)
    ));
    assert!(!job.progress().command_started);
    assert!(job.progress().events.is_empty());
    assert_eq!(job.progress().command_exit_code, None);
    fs::remove_dir_all(root).expect("cleanup");
}

#[cfg(unix)]
#[test]
fn fixture_commit_uncertainty_retains_identity_without_claiming_publication() {
    use serde_json::{json, Value};
    use std::os::unix::fs::PermissionsExt;

    // A protocol fixture, not a claim that a real transaction fault was injected.
    for publication_hash in [None, Some("e".repeat(64))] {
        let root = temp();
        fs::write(root.join("image.png"), PNG).expect("source");
        let identity = CommitUncertainty {
            transaction_id: "d".repeat(32),
            revision: 9,
            manifest_hash: "c".repeat(64),
            publication_hash: publication_hash.clone(),
        };
        let key = "a".repeat(64);
        let mut events: Vec<_> = [
            ("command_started", Value::Null),
            ("build_started", json!({"revision":9})),
            ("graph_prepared", json!({"node_count":1})),
            ("node_ready", json!({"job_id":"1"})),
            ("node_dispatched", json!({"job_id":"1","artifact_key":key})),
            (
                "node_completed",
                json!({"job_id":"1","asset_id":"7","artifact_key":key,
                "prepared_output":{"content_hash":"b".repeat(64),"bytes":4},
                "outcome":"accepted","cache":"miss","cache_bypass":null,
                "processor_calls":1,"determinism":"not_requested",
                "phase":"CoordinatorCache","failure":null}),
            ),
            (
                "build_completed",
                json!({"outcome":"commit_uncertain","failure":{
                "phase":"Publication","kind":"commit_uncertain","message":"sync failed",
                "commit_uncertainty":{"transaction_id":identity.transaction_id,
                    "revision":identity.revision,"manifest_hash":identity.manifest_hash,
                    "publication_hash":publication_hash}}}),
            ),
            ("command_failed", Value::Null),
        ]
        .into_iter()
        .enumerate()
        .map(|(sequence, (event, mut result))| {
            if !event.starts_with("command_") {
                result["execution_sequence"] = json!(sequence - 1);
            }
            json!({"schema_version":1,"sequence":sequence,"event":event,"command":"build",
                "result":result,"error":null,"exit_code":null})
        })
        .collect();
        let terminal = events.last_mut().expect("terminal");
        terminal["error"] = json!({"code":"build_error","message":"sync failed"});
        terminal["exit_code"] = json!(1);
        let log = root.join("events.jsonl");
        let mut jsonl = events
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        jsonl.push('\n');
        fs::write(&log, jsonl).expect("events");
        let executable = root.join("uncertain-fixture");
        fs::write(
            &executable,
            format!("#!/bin/sh\n/bin/cat {}\nexit 1\n", shell_quote(&log)),
        )
        .expect("fixture");
        let mut permissions = fs::metadata(&executable).expect("metadata").permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&executable, permissions).expect("permissions");
        let pipeline =
            Pipeline::new(executable, root.clone(), PipelineLimits::default()).expect("pipeline");
        let mut job = pipeline
            .submit_unvalidated(PipelineRequest::Build {
                source: PipelineAsset {
                    asset: AssetId::from_raw(7),
                    logical_path: "image.png".into(),
                },
                store: root.join("store"),
                verify_determinism: false,
            })
            .expect("submit");
        assert!(matches!(
            wait_unchecked_ref(&mut job),
            Err(PipelineError::CommandFailed {
                exit_code: Some(1),
                code: Some(_),
                ..
            })
        ));
        let progress = job.progress();
        assert_eq!(progress.command_exit_code, Some(1));
        assert_eq!(progress.events.len(), 6);
        assert!(!progress
            .events
            .iter()
            .any(|e| matches!(e.kind, ExecutionEventKind::PublicationCommitted { .. })));
        let ExecutionEventKind::BuildCompleted {
            outcome: BuildOutcome::CommitUncertain,
            failure: Some(failure),
        } = &progress.events.last().expect("build terminal").kind
        else {
            panic!("uncertain terminal")
        };
        assert_eq!(failure.kind, FailureKind::CommitUncertain);
        assert_eq!(failure.phase, NodePhase::Publication);
        assert_eq!(failure.commit_uncertainty.as_ref(), Some(&identity));
        assert!(matches!(
            job.poll(),
            Poll::Ready(Err(PipelineError::WorkerStopped))
        ));
        assert_eq!(job.progress(), progress);
        fs::remove_dir_all(root).expect("cleanup");
    }
}

#[cfg(unix)]
fn shell_quote(path: &Path) -> String {
    format!(
        "'{}'",
        path.to_str().expect("UTF-8 path").replace('\'', "'\\''")
    )
}

#[cfg(unix)]
fn record_cli_build(executable: &Path, source: &Path, store: &Path, log: &Path) {
    // Record before starting the transport fixture. Keeping the CLI a direct
    // child here prevents a failed gate wait from orphaning a shell grandchild.
    struct Recorder(std::process::Child);
    impl Drop for Recorder {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let diagnostics = log.with_extension("stderr");
    let mut recorder = Recorder(
        std::process::Command::new(executable)
            .args(["--json", "build", "--source"])
            .arg(source)
            .args([
                "--logical-path",
                "textures/hero.png",
                "--asset-id",
                "7",
                "--store",
            ])
            .arg(store)
            .stdin(std::process::Stdio::null())
            .stdout(fs::File::create(log).expect("CLI output log"))
            .stderr(fs::File::create(&diagnostics).expect("CLI diagnostics log"))
            .spawn()
            .expect("real CLI recorder"),
    );
    let deadline = std::time::Instant::now() + PipelineLimits::default().timeout;
    loop {
        if let Some(status) = recorder.0.try_wait().expect("wait real CLI recorder") {
            assert!(
                status.success(),
                "real CLI failed: {status}; {}",
                fs::read_to_string(&diagnostics).expect("CLI diagnostics")
            );
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "real CLI recorder timed out"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

#[cfg(unix)]
#[test]
fn cancellation_retains_real_cli_prefix_and_committed_evidence() {
    use std::os::unix::fs::PermissionsExt;
    // Gate delivery of an actual CLI build at an exact event. This tests
    // transport cancellation, not processor interruption: the real build has
    // already committed, even when only the graph prefix has been delivered.
    for gate in [
        "graph_prepared",
        "node_completed",
        "publication_committed",
        "build_completed",
    ] {
        let root = temp();
        let source = root.join("textures/hero.png");
        fs::create_dir_all(source.parent().expect("parent")).expect("parent");
        fs::write(source, PNG).expect("png");
        let log = root.join("actual-cli.jsonl");
        let real_cli = fs::canonicalize(cli()).expect("real CLI executable");
        let store = root.join("store");
        record_cli_build(&real_cli, &root.join("textures/hero.png"), &store, &log);
        let script = format!(
            r#"#!/bin/sh
while IFS= read -r event; do
    printf '%s\n' "$event"
    case "$event" in
        *'"event":"{gate}"'*) break ;;
    esac
done < {log}
exec /bin/sleep 30
"#,
            log = shell_quote(&log)
        );
        let executable = root.join("real-cli-transport-gate");
        fs::write(&executable, script).expect("fixture");
        let mut permissions = fs::metadata(&executable).expect("metadata").permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&executable, permissions).expect("permissions");
        let pipeline =
            Pipeline::new(executable, root.clone(), PipelineLimits::default()).expect("pipeline");
        let (c, r) = catalog();
        let mut job = pipeline
            .submit_checked(
                &checked(&c, &r),
                PipelineRequest::Build {
                    source: PipelineAsset {
                        asset: AssetId::from_raw(7),
                        logical_path: "textures/hero.png".into(),
                    },
                    store: store.clone(),
                    verify_determinism: false,
                },
            )
            .expect("submit");
        let mut reached_gate = false;
        for _ in 0..10000 {
            reached_gate = job.progress().events.last().is_some_and(|e| {
                matches!(
                    (&e.kind, gate),
                    (ExecutionEventKind::GraphPrepared { .. }, "graph_prepared")
                        | (ExecutionEventKind::NodeCompleted(_), "node_completed")
                        | (
                            ExecutionEventKind::PublicationCommitted { .. },
                            "publication_committed"
                        )
                        | (ExecutionEventKind::BuildCompleted { .. }, "build_completed")
                )
            });
            if reached_gate {
                break;
            }
            assert!(
                matches!(job.poll_checked(&c), Poll::Pending),
                "gate exited early"
            );
            thread::sleep(Duration::from_millis(2));
        }
        assert!(reached_gate, "real CLI progress gate was not reached");
        let before = job.progress();
        assert!(job.has_started());
        assert!(job.process_id().is_some());
        assert!(before.command_started);
        assert_eq!(before.command_exit_code, None);
        assert_eq!(
            before
                .events
                .iter()
                .any(|e| matches!(e.kind, ExecutionEventKind::PublicationCommitted { .. })),
            matches!(gate, "publication_committed" | "build_completed")
        );
        assert_eq!(
            before
                .events
                .iter()
                .filter(|e| matches!(e.kind, ExecutionEventKind::NodeCompleted(_)))
                .count(),
            match gate {
                "graph_prepared" => 0,
                "node_completed" => 1,
                _ => 2,
            }
        );
        job.cancel();
        assert!(matches!(
            wait_checked_ref(&mut job, &c),
            Err(PipelineError::Cancelled)
        ));
        assert_eq!(job.progress(), before);
        assert!(matches!(
            job.poll_checked(&c),
            Poll::Ready(Err(PipelineError::WorkerStopped))
        ));
        assert_eq!(job.progress(), before);

        let recorded: Vec<serde_json::Value> = fs::read_to_string(&log)
            .expect("real output")
            .lines()
            .map(|line| serde_json::from_str(line).expect("real event"))
            .collect();
        assert_eq!(
            recorded.last().expect("terminal")["event"],
            "command_succeeded"
        );
        assert_eq!(recorded[0]["event"], "command_started");
        let gate_index = recorded
            .iter()
            .position(|event| event["event"] == gate)
            .expect("real CLI emitted gate");
        // The retained prefix must match the actual CLI payloads, not just a
        // plausible count or locally reconstructed completion evidence.
        assert_eq!(before.events.len(), gate_index);
        for (observed, raw) in before.events.iter().zip(&recorded[1..=gate_index]) {
            assert_eq!(raw["sequence"].as_u64(), Some(observed.sequence as u64));
            let mut payload = raw["result"].clone();
            let sequence = payload
                .as_object_mut()
                .expect("execution payload")
                .remove("execution_sequence")
                .expect("execution sequence");
            assert_eq!(sequence.as_u64(), Some(observed.execution_sequence));
            let kind: ExecutionEventKind = serde_json::from_value(serde_json::json!({
                "event": raw["event"],
                "result": payload,
            }))
            .expect("typed real CLI event");
            assert_eq!(observed.kind, kind);
        }
        // Cancellation must not be misrepresented as a rollback of this build.
        let actual = Pipeline::new(real_cli, root.clone(), PipelineLimits::default())
            .expect("real pipeline");
        let inspected = wait_unchecked(
            actual
                .submit_unvalidated(PipelineRequest::Inspect { store })
                .expect("inspect"),
        )
        .expect("committed store");
        assert_query_progress(&inspected);
        let PipelineOutput::Inspect(result) = inspected.output else {
            panic!("inspect")
        };
        assert_eq!(result.current_revision, Some(0));
        assert_eq!(result.asset_count, 2);
        if matches!(gate, "publication_committed" | "build_completed") {
            assert!(before.events.iter().any(|e| matches!(&e.kind,
                ExecutionEventKind::PublicationCommitted { revision: 0, build_manifest_hash }
                if Some(build_manifest_hash) == result.build_manifest_hash.as_ref())));
        }
        fs::remove_dir_all(root).expect("cleanup");
    }
}
