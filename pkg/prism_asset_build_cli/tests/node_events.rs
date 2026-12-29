//! Real CLI execution, not reconstructed progress inferred from final manifests.
use prism_asset_build_core::import::IMAGE_ARTIFACT_KIND;
use prism_asset_build_core::{
    AssetId, BuildRevision, ContentHash, EditableAsset, RevisionStore, SourceRecord,
};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_prism_asset_build_cli"))
        .args(args)
        .output()
        .unwrap()
}
fn path(path: &Path) -> &str {
    path.to_str().unwrap()
}
fn events(output: &Output, exit: i32) -> Vec<Value> {
    assert_eq!(output.status.code(), Some(exit), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let text = std::str::from_utf8(&output.stdout).unwrap();
    let events: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence"], index, "{text}");
    }
    assert_eq!(events.first().unwrap()["event"], "command_started");
    assert_eq!(
        events.last().unwrap()["event"],
        if exit == 0 {
            "command_succeeded"
        } else {
            "command_failed"
        }
    );
    events
}
fn png() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[7, 11, 13, 255])
            .unwrap();
    }
    bytes
}
fn completed(events: &[Value]) -> Vec<&Value> {
    events
        .iter()
        .filter(|event| event["event"] == "node_completed")
        .map(|e| &e["result"])
        .collect()
}
fn assert_publication(events: &[Value], nodes: usize) {
    let terminal = events.last().unwrap();
    let committed = events
        .iter()
        .position(|event| event["event"] == "publication_committed")
        .unwrap();
    let finished = events
        .iter()
        .position(|event| event["event"] == "build_completed")
        .unwrap();
    assert!(committed < finished && finished < events.len() - 1);
    assert_eq!(
        events[committed]["result"]["revision"],
        terminal["result"]["revision"]
    );
    assert_eq!(
        events[committed]["result"]["build_manifest_hash"],
        terminal["result"]["build_manifest_hash"]
    );
    let reports = completed(events);
    assert_eq!(reports.len(), nodes);
    for report in reports {
        assert_eq!(report["outcome"], "accepted");
        let artifacts = terminal["result"]["artifacts"].as_array().unwrap();
        let artifact = artifacts
            .iter()
            .find(|artifact| artifact["asset_id"] == report["asset_id"])
            .unwrap();
        assert_eq!(report["artifact_key"], artifact["artifact_key"]);
        assert_eq!(
            report["prepared_output"]["content_hash"],
            artifact["content_hash"]
        );
        assert_eq!(report["prepared_output"]["bytes"], artifact["bytes"]);
    }
    for event in &events[committed + 1..] {
        assert_ne!(event["event"], "node_completed");
    }
    let execution: Vec<_> = events
        .iter()
        .filter(|e| e["result"]["execution_sequence"].is_u64())
        .collect();
    for (index, event) in execution.iter().enumerate() {
        assert_eq!(event["result"]["execution_sequence"], index);
    }
}

#[test]
fn build_and_import_emit_real_cold_warm_and_double_run_evidence() {
    for operation in ["build", "import"] {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("source.png");
        let store = root.path().join("store");
        fs::write(&source, png()).unwrap();
        let mut args = vec![
            "--json",
            operation,
            "--source",
            path(&source),
            "--logical-path",
            "events/image.png",
            "--asset-id",
            "7",
            "--store",
            path(&store),
        ];
        let cold = events(&run(&args), 0);
        assert_publication(&cold, 2);
        for report in completed(&cold) {
            assert_eq!(report["processor_calls"], 1);
            assert_ne!(report["cache"], "hit");
        }
        let warm = events(&run(&args), 0);
        assert_publication(&warm, 2);
        for report in completed(&warm) {
            assert_eq!(report["cache"], "hit");
            assert_eq!(report["processor_calls"], 0);
        }
        args.push("--verify-determinism");
        let verified = events(&run(&args), 0);
        assert_publication(&verified, 2);
        for report in completed(&verified) {
            assert_eq!(report["processor_calls"], 2);
            assert_eq!(report["determinism"], "verified");
            assert_eq!(report["cache_bypass"]["determinism"], true);
        }
        assert_eq!(
            RevisionStore::open(&store)
                .unwrap()
                .current_revision()
                .unwrap(),
            Some(BuildRevision(2))
        );
    }
}

fn saved(root: &Path, valid: bool) {
    let payload = if valid {
        prism_asset_build_core::import::CanonicalPngProcessor::import_mip_artifact(&png())
            .unwrap()
            .encode()
            .unwrap()
    } else {
        b"invalid image artifact".to_vec()
    };
    let asset = EditableAsset::new(
        AssetId(7),
        IMAGE_ARTIFACT_KIND,
        0,
        Vec::new(),
        SourceRecord::external(
            "does-not-exist.png",
            "image/png",
            ContentHash::digest(b"source"),
        )
        .unwrap(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        payload,
        None,
    )
    .unwrap();
    fs::create_dir_all(root).unwrap();
    asset.write_to_path(root.join("image.prism")).unwrap();
}

#[test]
fn editable_build_emits_same_events_and_failed_execute_never_claims_commit() {
    for valid in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("workspace");
        let store = root.path().join("store");
        saved(&workspace, valid);
        let args = [
            "--json",
            "editable-build",
            "--workspace",
            path(&workspace),
            "--root",
            "7",
            "--store",
            path(&store),
        ];
        let output = events(&run(&args), if valid { 0 } else { 1 });
        if valid {
            assert_publication(&output, 1);
            let warm = events(&run(&args), 0);
            assert_publication(&warm, 1);
            assert_eq!(completed(&warm)[0]["cache"], "hit");
            assert_eq!(completed(&warm)[0]["processor_calls"], 0);
        } else {
            assert!(output
                .iter()
                .all(|event| event["event"] != "publication_committed"));
            assert_eq!(
                output.last().unwrap()["error"]["code"],
                "editable_build_error"
            );
            assert_eq!(completed(&output)[0]["outcome"], "failed");
            assert_eq!(completed(&output)[0]["processor_calls"], 1);
            assert_eq!(
                RevisionStore::open(&store)
                    .unwrap()
                    .current_revision()
                    .unwrap(),
                None
            );
        }
    }
}

#[test]
fn resource_admission_failure_has_complete_reports_but_no_prepared_output() {
    let root = tempfile::tempdir().unwrap();
    let workspace = root.path().join("workspace");
    let store = root.path().join("store");
    saved(&workspace, true);
    let output = events(
        &run(&[
            "--json",
            "editable-build",
            "--workspace",
            path(&workspace),
            "--root",
            "7",
            "--store",
            path(&store),
            "--memory-bytes",
            "0",
        ]),
        1,
    );
    assert!(output.iter().any(|e| e["event"] == "graph_prepared"));
    let reports = completed(&output);
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["processor_calls"], 0);
    assert!(reports[0]["prepared_output"].is_null());
    assert!(output.iter().all(|e| e["event"] != "publication_committed"));
}

#[test]
fn durable_log_replays_exact_sequences_and_partial_tail_without_rerunning() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source.png");
    let store = root.path().join("store");
    let log = root.path().join("events.jsonl");
    fs::write(&source, png()).unwrap();
    let output = run(&[
        "--event-log",
        path(&log),
        "--json",
        "build",
        "--source",
        path(&source),
        "--logical-path",
        "events/image.png",
        "--asset-id",
        "7",
        "--store",
        path(&store),
    ]);
    let records = events(&output, 0);
    assert_publication(&records, 2);
    assert_eq!(fs::read(&log).unwrap(), output.stdout);
    let replay = run(&["replay-events", "--log", path(&log)]);
    assert!(replay.status.success(), "{replay:?}");
    assert_eq!(replay.stdout, output.stdout);
    let suffix = run(&[
        "replay-events",
        "--log",
        path(&log),
        "--after-sequence",
        "3",
    ]);
    assert!(suffix.status.success());
    let expected: String = std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .skip(4)
        .map(|line| format!("{line}\n"))
        .collect();
    assert_eq!(suffix.stdout, expected.as_bytes());
    use std::io::Write;
    fs::OpenOptions::new()
        .append(true)
        .open(&log)
        .unwrap()
        .write_all(b"{\"sequence\":")
        .unwrap();
    let interrupted = fs::read(&log).unwrap();
    let replay = run(&["replay-events", "--log", path(&log)]);
    assert!(replay.status.success());
    assert_eq!(replay.stdout, output.stdout);
    assert_eq!(fs::read(&log).unwrap(), interrupted);
    let exhausted = run(&[
        "--json",
        "replay-events",
        "--log",
        path(&log),
        "--after-sequence",
        "18446744073709551615",
    ]);
    assert!(exhausted.status.success(), "{exhausted:?}");
    assert!(exhausted.stdout.is_empty());
    assert!(exhausted.stderr.is_empty());
    assert_eq!(
        RevisionStore::open(&store)
            .unwrap()
            .current_revision()
            .unwrap(),
        Some(BuildRevision(0))
    );
}

#[test]
fn failed_execution_log_replays_original_failure_without_retrying() {
    let root = tempfile::tempdir().unwrap();
    let workspace = root.path().join("workspace");
    let store = root.path().join("store");
    let log = root.path().join("failed.jsonl");
    saved(&workspace, false);
    let output = run(&[
        "--json",
        "--event-log",
        path(&log),
        "editable-build",
        "--workspace",
        path(&workspace),
        "--root",
        "7",
        "--store",
        path(&store),
    ]);
    let records = events(&output, 1);
    assert_eq!(
        records.last().unwrap()["error"]["code"],
        "editable_build_error"
    );
    assert!(records
        .iter()
        .all(|event| event["event"] != "publication_committed"));
    assert_eq!(fs::read(&log).unwrap(), output.stdout);
    // Remove the inputs: replay must need neither the workspace nor a live
    // build, and its own success exit does not rewrite the recorded failure.
    let detached = root.path().join("detached-workspace");
    fs::rename(&workspace, &detached).unwrap();
    let replay = run(&["replay-events", "--log", path(&log)]);
    assert!(replay.status.success(), "{replay:?}");
    assert!(replay.stderr.is_empty());
    assert_eq!(replay.stdout, output.stdout);
    assert!(!workspace.exists());
    assert_eq!(
        RevisionStore::open(&store)
            .unwrap()
            .current_revision()
            .unwrap(),
        None
    );
}

#[test]
fn human_build_logs_real_events_but_replay_has_no_human_wrapper() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source.png");
    let store = root.path().join("store");
    let log = root.path().join("human.jsonl");
    fs::write(&source, png()).unwrap();
    let output = run(&[
        "--event-log",
        path(&log),
        "build",
        "--source",
        path(&source),
        "--logical-path",
        "events/image.png",
        "--asset-id",
        "7",
        "--store",
        path(&store),
    ]);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    assert!(std::str::from_utf8(&output.stdout)
        .unwrap()
        .starts_with("revision=0\n"));
    let recorded = fs::read(&log).unwrap();
    let records: Vec<Value> = std::str::from_utf8(&recorded)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_publication(&records, 2);
    let replay = run(&["replay-events", "--log", path(&log)]);
    assert!(replay.status.success(), "{replay:?}");
    assert!(replay.stderr.is_empty());
    assert_eq!(replay.stdout, recorded);
    assert_eq!(
        RevisionStore::open(&store)
            .unwrap()
            .current_revision()
            .unwrap(),
        Some(BuildRevision(0))
    );
}

#[test]
fn replay_cannot_create_a_second_log_and_never_rewrites_the_input() {
    let root = tempfile::tempdir().unwrap();
    let log = root.path().join("events.jsonl");
    let extra = root.path().join("extra.jsonl");
    let output = run(&[
        "--event-log",
        path(&log),
        "--json",
        "inspect",
        "--store",
        path(root.path()),
    ]);
    events(&output, 0);
    let bytes = fs::read(&log).unwrap();
    for destination in [&extra, &log] {
        let rejected = run(&[
            "--json",
            "--event-log",
            path(destination),
            "replay-events",
            "--log",
            path(&log),
        ]);
        let records = events(&rejected, 1);
        assert_eq!(records.last().unwrap()["error"]["code"], "invalid_input");
        assert_eq!(fs::read(&log).unwrap(), bytes);
        assert!(!extra.exists());
    }
}

#[test]
fn event_log_admission_never_overwrites_inputs_or_starts_a_build() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source.png");
    let store = root.path().join("store");
    fs::write(&source, png()).unwrap();
    let original = fs::read(&source).unwrap();
    let result = events(
        &run(&[
            "--json",
            "--event-log",
            path(&source),
            "build",
            "--source",
            path(&source),
            "--logical-path",
            "events/image.png",
            "--asset-id",
            "7",
            "--store",
            path(&store),
        ]),
        1,
    );
    assert_eq!(result.len(), 2);
    assert_eq!(result.last().unwrap()["error"]["code"], "io_error");
    assert_eq!(fs::read(&source).unwrap(), original);
    assert!(!store.exists());
}

#[test]
fn replay_rejects_complete_corruption_gaps_and_oversized_or_nonregular_files() {
    let root = tempfile::tempdir().unwrap();
    let log = root.path().join("events");
    for bytes in [
        b"{}\n".as_slice(),
        b"{\"schema_version\":1,\"sequence\":1,\"event\":\"command_started\"}\n",
        b"not-json\n",
    ] {
        fs::write(&log, bytes).unwrap();
        let result = run(&["replay-events", "--log", path(&log)]);
        assert!(!result.status.success(), "{result:?}");
    }
    let file = fs::File::create(&log).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    assert!(!run(&["replay-events", "--log", path(&log)])
        .status
        .success());
    assert!(!run(&["replay-events", "--log", path(root.path())])
        .status
        .success());
    #[cfg(unix)]
    {
        let link = root.path().join("link");
        std::os::unix::fs::symlink(&log, &link).unwrap();
        assert!(!run(&["replay-events", "--log", path(&link)])
            .status
            .success());
    }
}
