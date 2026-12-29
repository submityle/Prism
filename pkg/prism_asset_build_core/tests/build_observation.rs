//! Coordinator evidence from the real DAG/CAS/DDC/publication path.
//!
//! These tests assert public outcomes, not worker timing. A node accepted by the
//! coordinator is deliberately distinct from an atomically published revision.

use prism_asset_build_core::job::{ProcessorInput, StreamingProcessor};
use prism_asset_build_core::{
    ArtifactSpec, AssetId, BuildError, BuildEvent, BuildEventKind, BuildExecution,
    BuildExecutionError, BuildExecutor, BuildGraph, BuildInputSnapshot, BuildJob,
    BuildObservationOptions, BuildObserver, BuildOutcome, BuildResources, BuildRevision,
    CacheBypass, CacheDisposition, ContentHash, DerivedDataCache, DeterminismStatus, JobId,
    NodeFailureKind, NodeOutcome, NodePhase, ObservedBuild, ObserverError, ProcessorError,
    ResourceError, RevisionStore,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

const EXECUTOR: BuildExecutor = BuildExecutor {
    protocol_version: 1,
};
type Specs = BTreeMap<JobId, ArtifactSpec>;
type Counts = Arc<BTreeMap<JobId, AtomicUsize>>;

struct Fixture {
    root: tempfile::TempDir,
    store: RevisionStore,
    ddc: DerivedDataCache,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let store = RevisionStore::open(root.path()).unwrap();
        let ddc = DerivedDataCache::open(root.path().join("ddc")).unwrap();
        Self { root, store, ddc }
    }

    fn observed(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        revision: u64,
        options: BuildObservationOptions<'_>,
        observer: &mut dyn BuildObserver,
    ) -> ObservedBuild {
        EXECUTOR.execute_observed(
            graph,
            specs,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
            options,
            observer,
        )
    }

    fn reopen(&mut self) {
        self.store = RevisionStore::open(self.root.path()).unwrap();
        self.ddc = DerivedDataCache::open(self.root.path().join("ddc")).unwrap();
    }

    fn assert_unpublished(&self) {
        assert_eq!(self.store.current_revision().unwrap(), None);
        assert!(self.store.manifest(BuildRevision(0)).is_err());
    }
}

fn spec(id: u128) -> ArtifactSpec {
    ArtifactSpec {
        asset: AssetId(1000 + id),
        processor_id: 0x4f42_5345_5256_45,
        processor_version: 1,
        canonical_settings: id.to_le_bytes().to_vec(),
        profile_hash: [7; 32],
        toolchain_fingerprint: b"observation-test-toolchain".to_vec(),
        environment_fingerprint: b"observation-test-environment".to_vec(),
        kind: 19,
        schema: 1,
        alignment: 16,
    }
}

fn specs(ids: impl IntoIterator<Item = u128>) -> Specs {
    ids.into_iter().map(|id| (JobId(id), spec(id))).collect()
}

fn counts(ids: impl IntoIterator<Item = u128>) -> Counts {
    Arc::new(
        ids.into_iter()
            .map(|id| (JobId(id), AtomicUsize::new(0)))
            .collect(),
    )
}

fn calls(counts: &Counts, id: u128) -> usize {
    counts[&JobId(id)].load(Ordering::SeqCst)
}

fn graph(edges: &[(u128, &[u128])], counts: &Counts) -> BuildGraph {
    let mut graph = BuildGraph::new();
    // Insertion order must not become event/reduction order.
    for &(id, dependencies) in edges.iter().rev() {
        let counts = Arc::clone(counts);
        graph
            .add_job(BuildJob::new(
                JobId(id),
                dependencies.iter().copied().map(JobId).collect::<Vec<_>>(),
                move |inputs: &[&[u8]]| {
                    counts[&JobId(id)].fetch_add(1, Ordering::SeqCst);
                    let mut bytes = id.to_le_bytes().to_vec();
                    for input in inputs {
                        bytes.extend_from_slice(input);
                    }
                    Ok(bytes)
                },
            ))
            .unwrap();
    }
    graph
}

struct Recorder {
    events: Vec<BuildEvent>,
    coordinator: ThreadId,
    publish_lock: Option<PathBuf>,
}

impl Recorder {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            coordinator: thread::current().id(),
            publish_lock: None,
        }
    }

    fn terminal_ids(&self) -> Vec<JobId> {
        self.events
            .iter()
            .filter_map(|event| match &event.kind {
                BuildEventKind::NodeFinished { job, .. } => Some(*job),
                _ => None,
            })
            .collect()
    }

    fn assert_complete(&self, build: &ObservedBuild, ids: impl IntoIterator<Item = u128>) {
        assert!(build.observer_failure.is_none());
        for (sequence, event) in self.events.iter().enumerate() {
            assert_eq!(event.sequence, sequence as u64);
        }
        assert!(matches!(
            self.events.first().unwrap().kind,
            BuildEventKind::BuildStarted { .. }
        ));
        assert!(matches!(
            self.events.last().unwrap().kind,
            BuildEventKind::BuildFinished { .. }
        ));
        let expected: BTreeSet<_> = ids.into_iter().map(JobId).collect();
        let graphs: Vec<_> = self
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                BuildEventKind::GraphReady { nodes } => Some(nodes),
                _ => None,
            })
            .collect();
        assert_eq!(graphs.len(), 1);
        assert_eq!(
            graphs[0].iter().map(|(id, _)| *id).collect::<BTreeSet<_>>(),
            expected
        );
        let terminal_ids = self.terminal_ids();
        assert_eq!(terminal_ids.len(), expected.len(), "one terminal per node");
        assert_eq!(terminal_ids.into_iter().collect::<BTreeSet<_>>(), expected);
        assert_eq!(
            build.nodes.keys().copied().collect::<BTreeSet<_>>(),
            expected
        );
        for event in &self.events {
            if let BuildEventKind::NodeFinished { job, report } = &event.kind {
                assert_eq!(report, &build.nodes[job]);
            }
        }
    }

    fn assert_outcome(&self, expected: BuildOutcome) {
        match &self.events.last().unwrap().kind {
            BuildEventKind::BuildFinished { outcome, failure } => {
                assert_eq!(*outcome, expected);
                assert_eq!(failure.is_none(), expected == BuildOutcome::Published);
            }
            other => panic!("not a build terminal: {other:?}"),
        }
        assert_eq!(
            self.events
                .iter()
                .filter(|event| matches!(event.kind, BuildEventKind::PublicationCommitted { .. }))
                .count(),
            usize::from(expected == BuildOutcome::Published)
        );
    }
}

impl BuildObserver for Recorder {
    fn on_event(&mut self, event: &BuildEvent) -> Result<(), String> {
        assert_eq!(thread::current().id(), self.coordinator);
        if let Some(path) = &self.publish_lock {
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            assert!(fs4::fs_std::FileExt::try_lock_exclusive(&file).unwrap());
            fs4::fs_std::FileExt::unlock(&file).unwrap();
        }
        self.events.push(event.clone());
        Ok(())
    }
}

fn assert_equivalent(left: &BuildExecution, right: &BuildExecution) {
    // Transaction identities are independent. Compare published content and
    // graph/cache evidence, not unrelated per-transaction identity or timing.
    assert_eq!(left.published.manifest, right.published.manifest);
    assert_eq!(left.published.manifest_hash, right.published.manifest_hash);
    assert_eq!(left.artifact_keys, right.artifact_keys);
    assert_eq!(left.cache_hits, right.cache_hits);
}

#[test]
fn cold_serial_and_parallel_match_unobserved_without_reexecuting_graph() {
    let edges: &[(u128, &[u128])] = &[(1, &[]), (2, &[]), (3, &[2, 1]), (4, &[1]), (5, &[4, 3])];
    let specs = specs(1..=5);
    for concurrency in [1, 3] {
        let counts = counts(1..=5);
        let graph = graph(edges, &counts);
        let mut ordinary = Fixture::new();
        let reference = EXECUTOR
            .execute_parallel_with_limit(
                &graph,
                &specs,
                &ordinary.store,
                &mut ordinary.ddc,
                BuildRevision(0),
                concurrency,
            )
            .unwrap();
        let mut observed = Fixture::new();
        let mut recorder = Recorder::new();
        recorder.publish_lock = Some(observed.root.path().join(".publish.lock"));
        let build = observed.observed(
            &graph,
            &specs,
            0,
            BuildObservationOptions {
                max_concurrency: concurrency,
                ..Default::default()
            },
            &mut recorder,
        );
        recorder.assert_complete(&build, 1..=5);
        recorder.assert_outcome(BuildOutcome::Published);
        assert_equivalent(&reference, build.result.as_ref().unwrap());
        for id in 1..=5 {
            let report = &build.nodes[&JobId(id)];
            assert_eq!(calls(&counts, id), 2, "one ordinary + one observed call");
            assert_eq!(report.evidence.processor_calls, 1);
            assert_eq!(report.evidence.cache, CacheDisposition::Miss);
            assert_eq!(report.evidence.determinism, DeterminismStatus::NotRequested);
            assert_eq!(report.outcome, NodeOutcome::Accepted);
            let descriptor = report.descriptor.as_ref().unwrap();
            assert_eq!(Some(descriptor.key), report.key);
            assert_eq!(
                descriptor,
                &reference.published.manifest.entries[&specs[&JobId(id)].asset]
            );
        }
        // A second fresh run must have identical coordinator events and reports.
        let mut repeated = Fixture::new();
        let mut repeated_recorder = Recorder::new();
        let repeated = repeated.observed(
            &graph,
            &specs,
            0,
            BuildObservationOptions {
                max_concurrency: concurrency,
                ..Default::default()
            },
            &mut repeated_recorder,
        );
        assert!(repeated.result.is_ok());
        assert_eq!(build.nodes, repeated.nodes);
        assert_eq!(recorder.events, repeated_recorder.events);
    }
}

#[test]
fn reopened_warm_cache_has_verified_descriptors_and_zero_processor_calls() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=3);
    let graph = graph(&[(1, &[]), (2, &[]), (3, &[2, 1])], &counts);
    let specs = specs(1..=3);
    let cold = fixture.observed(&graph, &specs, 0, Default::default(), &mut Recorder::new());
    let cold = cold.result.unwrap();
    fixture.reopen();
    let mut recorder = Recorder::new();
    let warm = fixture.observed(
        &graph,
        &specs,
        1,
        BuildObservationOptions {
            max_concurrency: 3,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&warm, 1..=3);
    recorder.assert_outcome(BuildOutcome::Published);
    let result = warm.result.as_ref().unwrap();
    assert_eq!(result.cache_hits, (1..=3).map(JobId).collect());
    for id in 1..=3 {
        let report = &warm.nodes[&JobId(id)];
        assert_eq!(report.evidence.cache, CacheDisposition::Hit);
        assert_eq!(report.evidence.processor_calls, 0);
        assert_eq!(calls(&counts, id), 1);
        assert_eq!(report.outcome, NodeOutcome::Accepted);
        assert_eq!(
            report.descriptor.as_ref().unwrap(),
            &cold.published.manifest.entries[&specs[&JobId(id)].asset]
        );
    }
}

#[test]
fn corrupt_indexed_blob_is_rebuilt_not_reported_as_a_hit_or_plain_miss() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=2);
    let current_graph = graph(&[(2, &[])], &counts);
    let graph = graph(&[(1, &[]), (2, &[])], &counts);
    let specs = specs(1..=2);
    let cold = fixture.observed(&graph, &specs, 0, Default::default(), &mut Recorder::new());
    let cold = cold.result.unwrap();
    let descriptor = &cold.published.manifest.entries[&specs[&JobId(1)].asset];
    // Keep the old descriptor indexed in DDC, but publish a valid CURRENT that
    // does not reference its blob. Corrupt CURRENT must fail closed on reopen;
    // only non-current cache entries are eligible for selective rebuilding.
    let current_specs = BTreeMap::from([(JobId(2), specs[&JobId(2)].clone())]);
    let mut recorder = Recorder::new();
    let current = fixture.observed(
        &current_graph,
        &current_specs,
        1,
        Default::default(),
        &mut recorder,
    );
    recorder.assert_complete(&current, [2]);
    recorder.assert_outcome(BuildOutcome::Published);
    let current = current.result.unwrap();
    assert!(current
        .published
        .manifest
        .entries
        .values()
        .all(|entry| entry.content_hash != descriptor.content_hash));
    assert_eq!(current.cache_hits, BTreeSet::from([JobId(2)]));
    fs::write(
        fixture.store.cas().blob_path(descriptor.content_hash),
        [0; 16],
    )
    .unwrap();
    fixture.reopen();
    assert_eq!(
        fixture.store.current_revision().unwrap(),
        Some(BuildRevision(1))
    );
    assert_eq!(fixture.ddc.get(descriptor.key).as_ref(), Some(descriptor));
    let mut recorder = Recorder::new();
    let repaired = fixture.observed(
        &graph,
        &specs,
        2,
        BuildObservationOptions {
            max_concurrency: 2,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&repaired, 1..=2);
    recorder.assert_outcome(BuildOutcome::Published);
    assert!(repaired.result.is_ok());
    assert_eq!(
        repaired.nodes[&JobId(1)].evidence.cache,
        CacheDisposition::InvalidBlob
    );
    assert_eq!(repaired.nodes[&JobId(1)].evidence.processor_calls, 1);
    assert_eq!(
        repaired.nodes[&JobId(2)].evidence.cache,
        CacheDisposition::Hit
    );
    assert_eq!(repaired.nodes[&JobId(2)].evidence.processor_calls, 0);
    assert_eq!((calls(&counts, 1), calls(&counts, 2)), (2, 1));
    assert_eq!(
        fixture.store.cas().read(descriptor.content_hash).unwrap(),
        1_u128.to_le_bytes()
    );
}

#[test]
fn reopening_rejects_corrupt_current_payload_instead_of_rebuilding_from_ddc() {
    use prism_asset_build_core::{CasError, PublishError};

    let mut fixture = Fixture::new();
    let counts = counts([1]);
    let graph = graph(&[(1, &[])], &counts);
    let specs = specs([1]);
    let mut recorder = Recorder::new();
    let build = fixture.observed(&graph, &specs, 0, Default::default(), &mut recorder);
    recorder.assert_complete(&build, [1]);
    recorder.assert_outcome(BuildOutcome::Published);
    let published = build.result.unwrap();
    let descriptor = &published.published.manifest.entries[&specs[&JobId(1)].asset];
    assert_eq!(fixture.ddc.get(descriptor.key).as_ref(), Some(descriptor));
    let pointer_before = fs::read(fixture.root.path().join("CURRENT")).unwrap();
    let corrupt_bytes = [0; 16];
    let actual_hash = ContentHash::digest(&corrupt_bytes);
    assert_ne!(actual_hash, descriptor.content_hash);
    let blob = fixture.store.cas().blob_path(descriptor.content_hash);
    fs::write(&blob, corrupt_bytes).unwrap();
    drop(fixture.store);

    assert!(matches!(
        RevisionStore::open(fixture.root.path()),
        Err(PublishError::Cas(CasError::Corrupt { expected, actual }))
            if expected == descriptor.content_hash && actual == actual_hash
    ));
    assert_eq!(calls(&counts, 1), 1, "recovery must not invoke processors");
    assert_eq!(fs::read(&blob).unwrap(), corrupt_bytes);
    assert_eq!(
        fs::read(fixture.root.path().join("CURRENT")).unwrap(),
        pointer_before,
        "failed recovery must not replace CURRENT"
    );
}

#[test]
fn dirty_successor_closure_and_verified_double_run_have_distinct_evidence() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=3);
    let graph = graph(&[(1, &[]), (2, &[]), (3, &[1])], &counts);
    let specs = specs(1..=3);
    assert!(fixture
        .observed(&graph, &specs, 0, Default::default(), &mut Recorder::new())
        .result
        .is_ok());
    let dirty = graph.dirty_set([JobId(1)]).unwrap();
    let mut recorder = Recorder::new();
    let incremental = fixture.observed(
        &graph,
        &specs,
        1,
        BuildObservationOptions {
            max_concurrency: 3,
            dirty: Some(&dirty),
            resources: BuildResources {
                cpu_threads: 2,
                ..BuildResources::UNLIMITED
            },
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&incremental, 1..=3);
    assert!(incremental.result.is_ok());
    for id in [1, 3] {
        let evidence = &incremental.nodes[&JobId(id)].evidence;
        assert_eq!(
            evidence.cache,
            CacheDisposition::Bypass(CacheBypass {
                dirty: true,
                ..Default::default()
            })
        );
        assert_eq!(evidence.processor_calls, 1);
        assert_eq!(calls(&counts, id), 2);
    }
    assert_eq!(
        incremental.nodes[&JobId(2)].evidence.cache,
        CacheDisposition::Hit
    );
    assert_eq!(calls(&counts, 2), 1);
    let mut recorder = Recorder::new();
    let verified = fixture.observed(
        &graph,
        &specs,
        2,
        BuildObservationOptions {
            max_concurrency: 3,
            dirty: Some(&dirty),
            verify_determinism: true,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&verified, 1..=3);
    recorder.assert_outcome(BuildOutcome::Published);
    assert!(verified.result.as_ref().unwrap().cache_hits.is_empty());
    for id in 1..=3 {
        let evidence = &verified.nodes[&JobId(id)].evidence;
        assert_eq!(
            evidence.cache,
            CacheDisposition::Bypass(CacheBypass {
                dirty: id != 2,
                determinism: true,
                non_cacheable: false
            })
        );
        assert_eq!(evidence.processor_calls, 2);
        assert_eq!(evidence.determinism, DeterminismStatus::Verified);
        assert_eq!(calls(&counts, id), if id == 2 { 3 } else { 4 });
    }
}

#[test]
fn semantic_input_options_use_same_explained_path_and_override_explicit_dirty() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=2);
    let graph = graph(&[(1, &[]), (2, &[1])], &counts);
    let specs = specs(1..=2);
    let inputs = BuildInputSnapshot::new().with_settings(JobId(1), b"source-v1".to_vec());
    let cold = fixture.observed(
        &graph,
        &specs,
        0,
        BuildObservationOptions {
            inputs: Some(&inputs),
            ..Default::default()
        },
        &mut Recorder::new(),
    );
    assert!(cold.result.is_ok());
    fixture.reopen();
    let dirty = graph.dirty_set([JobId(1)]).unwrap();
    let mut recorder = Recorder::new();
    let warm = fixture.observed(
        &graph,
        &specs,
        1,
        BuildObservationOptions {
            inputs: Some(&inputs),
            dirty: Some(&dirty),
            max_concurrency: 2,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&warm, 1..=2);
    recorder.assert_outcome(BuildOutcome::Published);
    assert!(warm.result.is_ok());
    for report in warm.nodes.values() {
        assert_eq!(report.evidence.cache, CacheDisposition::Hit);
        assert_eq!(report.evidence.processor_calls, 0);
    }
    let changed = inputs
        .clone()
        .with_settings(JobId(1), b"source-v2".to_vec());
    let mut recorder = Recorder::new();
    let rebuilt = fixture.observed(
        &graph,
        &specs,
        2,
        BuildObservationOptions {
            inputs: Some(&changed),
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&rebuilt, 1..=2);
    assert!(rebuilt.result.is_ok());
    for id in 1..=2 {
        assert_eq!(
            rebuilt.nodes[&JobId(id)].evidence.cache,
            CacheDisposition::Bypass(CacheBypass {
                dirty: true,
                ..Default::default()
            })
        );
        assert_eq!(calls(&counts, id), 2);
    }
}

#[test]
fn resource_admission_failures_complete_every_graph_ready_node_without_callbacks() {
    for case in 0..3 {
        let mut fixture = Fixture::new();
        let counts = counts(1..=3);
        let mut graph = BuildGraph::new();
        for id in 1..=3 {
            let counts = Arc::clone(&counts);
            graph
                .add_job(
                    BuildJob::new(JobId(id), [], move |_: &[&[u8]]| {
                        counts[&JobId(id)].fetch_add(1, Ordering::SeqCst);
                        Ok(vec![id as u8])
                    })
                    .with_resources(BuildResources {
                        cpu_threads: if id == 2 && case == 1 {
                            0
                        } else if id == 2 && case == 2 {
                            3
                        } else {
                            1
                        },
                        ..Default::default()
                    }),
                )
                .unwrap();
        }
        let mut recorder = Recorder::new();
        let build = fixture.observed(
            &graph,
            &specs(1..=3),
            0,
            BuildObservationOptions {
                resources: BuildResources {
                    cpu_threads: if case == 0 { 0 } else { 2 },
                    ..BuildResources::UNLIMITED
                },
                max_concurrency: 3,
                ..Default::default()
            },
            &mut recorder,
        );
        recorder.assert_complete(&build, 1..=3);
        recorder.assert_outcome(BuildOutcome::Failed);
        assert!(matches!(
            build.result,
            Err(BuildExecutionError::Resources(_))
        ));
        for id in 1..=3 {
            let report = &build.nodes[&JobId(id)];
            assert_eq!(calls(&counts, id), 0);
            assert_eq!(report.evidence.processor_calls, 0);
            assert_eq!(report.evidence.cache, CacheDisposition::NotChecked);
            assert!(report.descriptor.is_none());
            assert!(report.key.is_none());
            if id == 2 && case != 0 {
                let NodeOutcome::Failed(failure) = &report.outcome else {
                    panic!("culpable job must fail")
                };
                assert_eq!(failure.phase, NodePhase::Admission);
                assert!(matches!(failure.kind, NodeFailureKind::Resources(_)));
                if case == 1 {
                    assert_eq!(
                        failure.kind,
                        NodeFailureKind::Resources(ResourceError::ZeroCpuRequest(JobId(2)))
                    );
                }
            } else {
                assert_eq!(report.outcome, NodeOutcome::NotRun);
            }
        }
        assert!(!recorder
            .events
            .iter()
            .any(|event| matches!(event.kind, BuildEventKind::NodeDispatched { .. })));
        fixture.assert_unpublished();
        assert!(fixture.ddc.is_empty());
    }
}

#[test]
fn later_wave_preparation_failure_preserves_notrun_cache_phase() {
    use prism_asset_build_core::processor::{
        prepare_process, AnalyzeContext, ArtifactType, ArtifactWriter, ExecuteContext,
        InputCatalog, ProcessCancellation, ProcessLimits, ProcessPlan, ProcessReport,
        ProcessRequest, Processor, ProcessorCategory, ProcessorDescriptor,
    };
    use prism_asset_build_core::{ArtifactDescriptor, ProcessorIdentity};

    const OUTPUT: ArtifactType = ArtifactType {
        kind: 19,
        schema: 1,
    };
    struct FrozenInputProcessor(ProcessorDescriptor, Counts);
    impl Processor for FrozenInputProcessor {
        fn descriptor(&self) -> &ProcessorDescriptor {
            &self.0
        }

        fn analyze(
            &self,
            _: &mut AnalyzeContext<'_>,
            _: &ProcessRequest,
        ) -> Result<ProcessPlan, ProcessorError> {
            Ok(ProcessPlan {
                output: OUTPUT,
                alignment: 16,
                canonical_settings: Vec::new(),
                resources: BuildResources::default(),
                cacheable: true,
            })
        }

        fn execute(
            &self,
            _: &mut ExecuteContext<'_, '_>,
            _: &ProcessPlan,
            _: &mut ArtifactWriter<'_>,
        ) -> Result<ProcessReport, ProcessorError> {
            self.1[&JobId(3)].fetch_add(1, Ordering::SeqCst);
            panic!("frozen input validation must fail before dispatch");
        }
    }

    let mut fixture = Fixture::new();
    let counts = counts(1..=4);
    let mut graph = graph(&[(1, &[]), (2, &[1]), (4, &[1])], &counts);
    let mut specs = specs(1..=4);
    // Freeze valid old bytes, then let the first wave produce different bytes
    // under the same upstream key. This fails real SDK validation in wave two.
    let root_key = specs[&JobId(1)].artifact_key(1, &[]).unwrap();
    let frozen_bytes = b"previous upstream output";
    fixture.store.cas().put(frozen_bytes).unwrap();
    let mut catalog = InputCatalog::new(&fixture.store).unwrap();
    catalog
        .insert(
            "upstream.bin",
            JobId(1),
            ArtifactDescriptor::for_bytes(root_key, 19, 1, 16, vec![], frozen_bytes),
        )
        .unwrap();
    let prepared = prepare_process(
        Arc::new(FrozenInputProcessor(
            ProcessorDescriptor {
                identity: ProcessorIdentity::new(789, 1),
                name: "frozen input observation regression".to_owned(),
                category: ProcessorCategory::Compiler,
                input_types: vec![OUTPUT],
                output_types: vec![OUTPUT],
                settings_schema: 456,
                deterministic: true,
                supports_cancellation: true,
            },
            Arc::clone(&counts),
        )),
        &catalog,
        ProcessRequest {
            job: JobId(3),
            asset: specs[&JobId(3)].asset,
            primary_inputs: vec!["upstream.bin".to_owned()],
            canonical_settings: Vec::new(),
            profile_hash: [7; 32],
            toolchain_fingerprint: Vec::new(),
            environment_fingerprint: Vec::new(),
        },
        ProcessLimits::default(),
        ProcessCancellation::default(),
    )
    .unwrap();
    drop(catalog);
    graph.add_job(prepared.job).unwrap();
    specs.insert(JobId(3), prepared.spec);

    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &graph,
        &specs,
        0,
        BuildObservationOptions {
            max_concurrency: 3,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&build, 1..=4);
    recorder.assert_outcome(BuildOutcome::Failed);
    assert!(
        matches!(&build.result, Err(BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(3), source })) if source.message() == "execution inputs differ from frozen processor plan")
    );
    assert_eq!(build.nodes[&JobId(1)].outcome, NodeOutcome::Accepted);
    assert_eq!(calls(&counts, 1), 1);
    let prior = &build.nodes[&JobId(2)];
    assert_eq!(prior.outcome, NodeOutcome::NotRun);
    assert_eq!(prior.evidence.phase, NodePhase::Cache);
    assert_eq!(prior.evidence.cache, CacheDisposition::Miss);
    assert!(prior.key.is_some());
    let failed = &build.nodes[&JobId(3)];
    let NodeOutcome::Failed(failure) = &failed.outcome else {
        panic!("later preparation must fail")
    };
    assert_eq!(failure.phase, NodePhase::Validation);
    assert_eq!(failed.evidence.phase, NodePhase::Validation);
    assert_eq!(failed.evidence.cache, CacheDisposition::NotChecked);
    assert!(failed.key.is_some());
    let untouched = &build.nodes[&JobId(4)];
    assert_eq!(untouched.outcome, NodeOutcome::NotRun);
    assert_eq!(untouched.evidence.phase, NodePhase::Admission);
    assert_eq!(untouched.evidence.cache, CacheDisposition::NotChecked);
    assert!(untouched.key.is_none());
    for id in 2..=4 {
        let report = &build.nodes[&JobId(id)];
        assert_eq!(report.evidence.processor_calls, 0);
        assert_eq!(calls(&counts, id), 0);
        assert!(report.descriptor.is_none());
    }
    let dispatched: Vec<_> = recorder
        .events
        .iter()
        .filter_map(|event| match &event.kind {
            BuildEventKind::NodeDispatched { job, .. } => Some(*job),
            _ => None,
        })
        .collect();
    assert_eq!(dispatched, vec![JobId(1)]);
    assert_eq!(fixture.ddc.len(), 1);
    assert_eq!(
        fixture.ddc.get(root_key).as_ref(),
        build.nodes[&JobId(1)].descriptor.as_ref()
    );
    fixture.assert_unpublished();
}

#[test]
fn invalid_pregraph_request_has_no_invented_node_terminals() {
    let mut fixture = Fixture::new();
    let counts = counts([1]);
    let graph = graph(&[(1, &[])], &counts);
    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &graph,
        &specs([1]),
        0,
        BuildObservationOptions {
            max_concurrency: 0,
            ..Default::default()
        },
        &mut recorder,
    );
    assert!(matches!(
        build.result,
        Err(BuildExecutionError::Graph(BuildError::InvalidConcurrency))
    ));
    assert!(build.nodes.is_empty());
    assert_eq!(recorder.events.len(), 2);
    recorder.assert_outcome(BuildOutcome::Failed);
    assert_eq!(calls(&counts, 1), 0);
}

#[test]
fn multiwave_failure_reduces_by_job_id_and_preserves_ddc_cutoff() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=8);
    let edges: &[(u128, &[u128])] = &[
        (1, &[]),
        (2, &[]),
        (3, &[1]),
        (4, &[2]),
        (5, &[1]),
        (6, &[2]),
        (7, &[3]),
        (8, &[4]),
    ];
    let fail_order = Arc::new((Mutex::new(Vec::new()), Condvar::new()));
    let mut graph = BuildGraph::new();
    for &(id, dependencies) in edges.iter().rev() {
        let counts = Arc::clone(&counts);
        let fail_order = Arc::clone(&fail_order);
        graph
            .add_job(BuildJob::new(
                JobId(id),
                dependencies.iter().copied().map(JobId).collect::<Vec<_>>(),
                move |_: &[&[u8]]| {
                    counts[&JobId(id)].fetch_add(1, Ordering::SeqCst);
                    if id == 4 || id == 6 {
                        let (lock, changed) = &*fail_order;
                        let order = lock.lock().unwrap();
                        let mut order = if id == 4 {
                            let (order, timeout) = changed
                                .wait_timeout_while(order, Duration::from_secs(10), |order| {
                                    order.is_empty()
                                })
                                .unwrap();
                            assert!(
                                !timeout.timed_out(),
                                "both failure peers must be dispatched in one wave"
                            );
                            order
                        } else {
                            order
                        };
                        order.push(id);
                        changed.notify_all();
                        return Err(ProcessorError::new(format!("explicit failure {id}")));
                    }
                    Ok(id.to_le_bytes().to_vec())
                },
            ))
            .unwrap();
    }
    let specs = specs(1..=8);
    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &graph,
        &specs,
        0,
        BuildObservationOptions {
            max_concurrency: 4,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&build, 1..=8);
    recorder.assert_outcome(BuildOutcome::Failed);
    assert!(
        matches!(&build.result, Err(BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(4), source })) if source.message() == "explicit failure 4")
    );
    assert_eq!(fail_order.0.lock().unwrap().as_slice(), &[6, 4]);
    assert_eq!(
        recorder.terminal_ids(),
        (1..=8).map(JobId).collect::<Vec<_>>()
    );
    for id in [1, 2, 3] {
        let report = &build.nodes[&JobId(id)];
        assert_eq!(report.outcome, NodeOutcome::Accepted);
        assert_eq!(
            fixture.ddc.get(report.key.unwrap()).as_ref(),
            report.descriptor.as_ref()
        );
    }
    for id in [4, 6] {
        let report = &build.nodes[&JobId(id)];
        let NodeOutcome::Failed(failure) = &report.outcome else {
            panic!("failed peer")
        };
        assert_eq!(failure.phase, NodePhase::Execute);
        assert!(
            matches!(failure.kind, NodeFailureKind::Graph(BuildError::ProcessorFailed { job, .. }) if job == JobId(id))
        );
        assert_eq!(report.evidence.processor_calls, 1);
        assert!(fixture.ddc.get(report.key.unwrap()).is_none());
    }
    let abandoned = &build.nodes[&JobId(5)];
    assert_eq!(abandoned.outcome, NodeOutcome::Abandoned);
    assert_eq!(abandoned.evidence.processor_calls, 1);
    let descriptor = abandoned.descriptor.as_ref().unwrap();
    assert_eq!(
        fixture.store.cas().read(descriptor.content_hash).unwrap(),
        5_u128.to_le_bytes()
    );
    assert!(fixture.ddc.get(descriptor.key).is_none());
    for id in [7, 8] {
        assert_eq!(build.nodes[&JobId(id)].outcome, NodeOutcome::NotRun);
        assert_eq!(build.nodes[&JobId(id)].evidence.processor_calls, 0);
        assert_eq!(calls(&counts, id), 0);
    }
    fixture.assert_unpublished();
    let persisted_ddc = DerivedDataCache::open(fixture.ddc.root()).unwrap();
    assert_eq!(persisted_ddc.len(), 3);
}

#[test]
fn determinism_failures_preserve_actual_calls_and_publish_neither_candidate() {
    for case in 0..5 {
        let mut fixture = Fixture::new();
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let mut graph = BuildGraph::new();
        graph
            .add_job(BuildJob::new(JobId(1), [], move |_: &[&[u8]]| {
                let call = counter.fetch_add(1, Ordering::SeqCst);
                match (case, call) {
                    (2, 1) | (4, 0) => Err(ProcessorError::new("deliberate processor failure")),
                    (3, 1) => panic!("second callback panic"),
                    (_, 0) => Ok(b"candidate-a".to_vec()),
                    (0, _) => Ok(b"candidate-b".to_vec()),
                    (1, _) => Ok(b"candidate-a-longer".to_vec()),
                    _ => unreachable!(),
                }
            }))
            .unwrap();
        let mut recorder = Recorder::new();
        let build = fixture.observed(
            &graph,
            &specs([1]),
            0,
            BuildObservationOptions {
                verify_determinism: true,
                ..Default::default()
            },
            &mut recorder,
        );
        recorder.assert_complete(&build, [1]);
        recorder.assert_outcome(BuildOutcome::Failed);
        let report = &build.nodes[&JobId(1)];
        let expected_calls = if case == 4 { 1 } else { 2 };
        assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
        assert_eq!(report.evidence.processor_calls, expected_calls as u64);
        assert_eq!(report.evidence.determinism, DeterminismStatus::NotCompleted);
        assert_eq!(
            report.evidence.cache,
            CacheDisposition::Bypass(CacheBypass {
                determinism: true,
                ..Default::default()
            })
        );
        let NodeOutcome::Failed(failure) = &report.outcome else {
            panic!("failed determinism run")
        };
        if case < 2 {
            let Err(BuildExecutionError::NonDeterministic(difference)) = &build.result else {
                panic!("exact mismatch evidence")
            };
            assert_eq!(difference.first_difference, if case == 0 { 10 } else { 11 });
            assert_eq!(
                failure.kind,
                NodeFailureKind::NonDeterministic(difference.clone())
            );
            assert_eq!(failure.phase, NodePhase::Determinism);
        } else {
            assert!(matches!(
                build.result,
                Err(BuildExecutionError::Graph(BuildError::ProcessorFailed {
                    job: JobId(1),
                    ..
                }))
            ));
            assert_eq!(failure.phase, NodePhase::Execute);
        }
        assert!(report.descriptor.is_none());
        fixture.assert_unpublished();
        assert!(fixture.ddc.is_empty());
        for bytes in [
            b"candidate-a".as_slice(),
            b"candidate-b",
            b"candidate-a-longer",
        ] {
            assert!(!fixture
                .store
                .cas()
                .blob_path(ContentHash::digest(bytes))
                .exists());
        }
    }
}

#[test]
fn buffered_input_budget_failure_is_not_counted_as_a_processor_call() {
    let mut fixture = Fixture::new();
    let counts = counts(1..=3);
    let mut graph = BuildGraph::new();
    for id in 1..=3 {
        let counts = Arc::clone(&counts);
        let dependencies: Vec<_> = if id == 1 { vec![] } else { vec![JobId(id - 1)] };
        graph
            .add_job(
                BuildJob::new(JobId(id), dependencies, move |_: &[&[u8]]| {
                    counts[&JobId(id)].fetch_add(1, Ordering::SeqCst);
                    Ok(vec![42; 17])
                })
                .with_max_materialized_input_bytes(16),
            )
            .unwrap();
    }
    let mut recorder = Recorder::new();
    let build = fixture.observed(&graph, &specs(1..=3), 0, Default::default(), &mut recorder);
    recorder.assert_complete(&build, 1..=3);
    recorder.assert_outcome(BuildOutcome::Failed);
    assert_eq!(build.nodes[&JobId(1)].outcome, NodeOutcome::Accepted);
    let report = &build.nodes[&JobId(2)];
    let NodeOutcome::Failed(failure) = &report.outcome else {
        panic!("input admission must fail")
    };
    assert_eq!(failure.phase, NodePhase::InputAdmission);
    assert_eq!(report.evidence.processor_calls, 0);
    assert_eq!(calls(&counts, 2), 0);
    assert_eq!(build.nodes[&JobId(3)].outcome, NodeOutcome::NotRun);
    assert_eq!(calls(&counts, 3), 0);
    fixture.assert_unpublished();
}

struct CopyStream(Arc<AtomicUsize>);

impl StreamingProcessor for CopyStream {
    fn execute(
        &self,
        inputs: &mut [ProcessorInput<'_>],
        output: &mut dyn Write,
    ) -> Result<(), ProcessorError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let mut block = [0; 8192];
        loop {
            let read = inputs[0]
                .read(&mut block)
                .map_err(|error| ProcessorError::new(error.to_string()))?;
            if read == 0 {
                break;
            }
            output
                .write_all(&block[..read])
                .map_err(|error| ProcessorError::new(error.to_string()))?;
        }
        Ok(())
    }
}

#[test]
fn native_stream_reports_calls_without_buffered_materialization() {
    let mut fixture = Fixture::new();
    let stream_calls = Arc::new(AtomicUsize::new(0));
    let mut graph = BuildGraph::new();
    graph
        .add_job(BuildJob::new(JobId(1), [], |_: &[&[u8]]| {
            Ok(vec![0x71; 2 * 65536 + 9])
        }))
        .unwrap();
    graph
        .add_job(
            BuildJob::streaming(JobId(2), [JobId(1)], CopyStream(Arc::clone(&stream_calls)))
                .with_max_materialized_input_bytes(0),
        )
        .unwrap();
    let specs = specs(1..=2);
    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &graph,
        &specs,
        0,
        BuildObservationOptions {
            verify_determinism: true,
            max_concurrency: 2,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&build, 1..=2);
    recorder.assert_outcome(BuildOutcome::Published);
    assert!(build.result.is_ok());
    assert_eq!(stream_calls.load(Ordering::SeqCst), 2);
    assert_eq!(build.nodes[&JobId(2)].evidence.processor_calls, 2);
    assert_eq!(
        build.nodes[&JobId(2)].evidence.determinism,
        DeterminismStatus::Verified
    );
    fixture.reopen();
    let warm = fixture.observed(&graph, &specs, 1, Default::default(), &mut Recorder::new());
    assert!(warm.result.is_ok());
    assert_eq!(warm.nodes[&JobId(2)].evidence.processor_calls, 0);
    assert_eq!(stream_calls.load(Ordering::SeqCst), 2);
}

struct BrokenSink {
    calls: usize,
    panic: bool,
    fail_on: u64,
}

impl BuildObserver for BrokenSink {
    fn on_event(&mut self, event: &BuildEvent) -> Result<(), String> {
        self.calls += 1;
        if event.sequence == self.fail_on {
            if self.panic {
                panic!("deliberate observer panic");
            }
            return Err("deliberate observer error".to_owned());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ObserverPanicAt {
    BuildStarted,
    NodeFinished,
    PublicationCommitted,
    BuildFinished,
}

impl ObserverPanicAt {
    fn matches(self, kind: &BuildEventKind) -> bool {
        matches!(
            (self, kind),
            (Self::BuildStarted, BuildEventKind::BuildStarted { .. })
                | (Self::NodeFinished, BuildEventKind::NodeFinished { .. })
                | (
                    Self::PublicationCommitted,
                    BuildEventKind::PublicationCommitted { .. }
                )
                | (Self::BuildFinished, BuildEventKind::BuildFinished { .. })
        )
    }
}

struct PanickingDropPayload {
    drops: Arc<AtomicUsize>,
    secondary_drops: Arc<AtomicUsize>,
}

impl Drop for PanickingDropPayload {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        std::panic::panic_any(SecondaryPanickingDropPayload {
            drops: Arc::clone(&self.secondary_drops),
        });
    }
}

struct SecondaryPanickingDropPayload {
    drops: Arc<AtomicUsize>,
}

impl Drop for SecondaryPanickingDropPayload {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        panic!("disposing the secondary panic payload must not escape either");
    }
}

fn assert_worker_payload_drop_failure(original_error: Option<ProcessorError>) {
    let counts = counts(1..=7);
    let payload_drops = Arc::new(AtomicUsize::new(0));
    let secondary_drops = Arc::new(AtomicUsize::new(0));
    let panic_job = if original_error.is_some() { 3 } else { 2 };
    let expected_source = original_error
        .clone()
        .unwrap_or_else(|| ProcessorError::new("build worker thread panicked"));
    let mut graph = BuildGraph::new();
    // First accept an ancestor, then dispatch a complete three-node wave. Its
    // canonical failure must not let successful peers release their children.
    let edges: &[(u128, &[u128])] = &[
        (1, &[]),
        (2, &[1]),
        (3, &[1]),
        (4, &[1]),
        (5, &[2]),
        (6, &[3]),
        (7, &[4]),
    ];
    for &(id, dependencies) in edges.iter().rev() {
        let counts = Arc::clone(&counts);
        let payload_drops = Arc::clone(&payload_drops);
        let secondary_drops = Arc::clone(&secondary_drops);
        let original_error = original_error.clone();
        graph
            .add_job(BuildJob::new(
                JobId(id),
                dependencies.iter().copied().map(JobId).collect::<Vec<_>>(),
                move |_: &[&[u8]]| {
                    counts[&JobId(id)].fetch_add(1, Ordering::SeqCst);
                    if id == 2 {
                        if let Some(error) = &original_error {
                            return Err(error.clone());
                        }
                    }
                    if id == panic_job {
                        std::panic::panic_any(PanickingDropPayload {
                            drops: Arc::clone(&payload_drops),
                            secondary_drops: Arc::clone(&secondary_drops),
                        });
                    }
                    Ok(id.to_le_bytes().to_vec())
                },
            ))
            .unwrap();
    }
    let specs = specs(1..=7);
    let mut fixture = Fixture::new();
    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &graph,
        &specs,
        0,
        BuildObservationOptions {
            max_concurrency: 3,
            ..Default::default()
        },
        &mut recorder,
    );
    recorder.assert_complete(&build, 1..=7);
    recorder.assert_outcome(BuildOutcome::Failed);
    assert!(matches!(
        &build.result,
        Err(BuildExecutionError::Graph(BuildError::ProcessorFailed {
            job: JobId(2),
            source,
        })) if source == &expected_source
    ));
    assert_eq!(
        recorder.terminal_ids(),
        (1..=7).map(JobId).collect::<Vec<_>>()
    );
    assert_eq!(payload_drops.load(Ordering::SeqCst), 1);
    // A forgotten secondary payload must not cause a third panic at either
    // worker boundary, nor replace an earlier canonical ProcessorError.
    assert_eq!(secondary_drops.load(Ordering::SeqCst), 0);

    let accepted = &build.nodes[&JobId(1)];
    assert_eq!(accepted.outcome, NodeOutcome::Accepted);
    for id in 1..=4 {
        assert_eq!(calls(&counts, id), 1, "workers are never retried");
        assert_eq!(build.nodes[&JobId(id)].evidence.processor_calls, 1);
    }
    for id in 2..=4 {
        let report = &build.nodes[&JobId(id)];
        assert!(fixture.ddc.get(report.key.unwrap()).is_none());
        if id == 2 || id == panic_job {
            let NodeOutcome::Failed(failure) = &report.outcome else {
                panic!("failed processor must have a failure report");
            };
            let source = if id == 2 {
                expected_source.clone()
            } else {
                ProcessorError::new("build worker thread panicked")
            };
            assert_eq!(failure.phase, NodePhase::Execute);
            assert_eq!(report.evidence.phase, NodePhase::Execute);
            assert_eq!(
                failure.kind,
                NodeFailureKind::Graph(BuildError::ProcessorFailed {
                    job: JobId(id),
                    source,
                })
            );
            assert!(report.descriptor.is_none());
        } else {
            assert_eq!(report.outcome, NodeOutcome::Abandoned);
            let descriptor = report.descriptor.as_ref().unwrap();
            assert_eq!(
                fixture.store.cas().read(descriptor.content_hash).unwrap(),
                id.to_le_bytes()
            );
        }
    }
    for id in 5..=7 {
        assert_eq!(calls(&counts, id), 0);
        let report = &build.nodes[&JobId(id)];
        assert_eq!(report.outcome, NodeOutcome::NotRun);
        assert_eq!(report.evidence.processor_calls, 0);
    }
    fixture.reopen();
    fixture.assert_unpublished();
    assert_eq!(fixture.ddc.len(), 1);
    assert_eq!(
        fixture.ddc.get(accepted.key.unwrap()).as_ref(),
        accepted.descriptor.as_ref()
    );
}

#[test]
fn worker_panicking_payload_drop_preserves_complete_failure_reports() {
    assert_worker_payload_drop_failure(None);
}

#[test]
fn worker_panicking_payload_drop_does_not_replace_original_processor_error() {
    assert_worker_payload_drop_failure(Some(ProcessorError::new(
        "original canonical processor error before peer payload cleanup",
    )));
}

struct PanickingDropSink {
    panic_at: ObserverPanicAt,
    calls: usize,
    failed_sequence: Option<u64>,
    payload_drops: Arc<AtomicUsize>,
    secondary_drops: Arc<AtomicUsize>,
}

impl PanickingDropSink {
    fn new(panic_at: ObserverPanicAt) -> Self {
        Self {
            panic_at,
            calls: 0,
            failed_sequence: None,
            payload_drops: Arc::new(AtomicUsize::new(0)),
            secondary_drops: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn assert_isolated(&self, build: &ObservedBuild, expected_sequence: u64) {
        let failure = build.observer_failure.as_ref().unwrap();
        assert_eq!(failure.sequence, expected_sequence);
        assert_eq!(self.failed_sequence, Some(expected_sequence));
        assert_eq!(self.calls, expected_sequence as usize + 1);
        assert_eq!(
            failure.error,
            ObserverError::Panicked("observer panicked with a non-string payload".to_owned())
        );
        assert_eq!(self.payload_drops.load(Ordering::SeqCst), 1);
        // The secondary payload also has a panicking Drop. It must be forgotten,
        // not recursively disposed, to keep that panic out of the build result.
        assert_eq!(self.secondary_drops.load(Ordering::SeqCst), 0);
    }
}

impl BuildObserver for PanickingDropSink {
    fn on_event(&mut self, event: &BuildEvent) -> Result<(), String> {
        self.calls += 1;
        assert!(
            self.failed_sequence.is_none(),
            "failed sink was called again"
        );
        if self.panic_at.matches(&event.kind) {
            self.failed_sequence = Some(event.sequence);
            std::panic::panic_any(PanickingDropPayload {
                drops: Arc::clone(&self.payload_drops),
                secondary_drops: Arc::clone(&self.secondary_drops),
            });
        }
        Ok(())
    }
}

fn assert_panicking_payload_drop_preserves_success(panic_at: ObserverPanicAt) {
    let counts = counts(1..=3);
    let graph = graph(&[(1, &[]), (2, &[]), (3, &[1, 2])], &counts);
    let specs = specs(1..=3);
    let options = BuildObservationOptions {
        max_concurrency: 3,
        ..Default::default()
    };
    let mut reference = Fixture::new();
    let mut recorder = Recorder::new();
    let expected = reference.observed(&graph, &specs, 0, options, &mut recorder);
    recorder.assert_complete(&expected, 1..=3);
    recorder.assert_outcome(BuildOutcome::Published);
    let expected_sequence = recorder
        .events
        .iter()
        .find(|event| panic_at.matches(&event.kind))
        .unwrap()
        .sequence;

    let mut fixture = Fixture::new();
    let mut sink = PanickingDropSink::new(panic_at);
    let build = fixture.observed(&graph, &specs, 0, options, &mut sink);
    assert_equivalent(
        expected.result.as_ref().unwrap(),
        build.result.as_ref().unwrap(),
    );
    assert_eq!(build.nodes, expected.nodes);
    sink.assert_isolated(&build, expected_sequence);
    for id in 1..=3 {
        assert_eq!(calls(&counts, id), 2, "one call per build, without retries");
    }

    fixture.reopen();
    assert_eq!(
        fixture.store.current_revision().unwrap(),
        Some(BuildRevision(0))
    );
    assert_eq!(
        fixture.store.manifest(BuildRevision(0)).unwrap(),
        build.result.as_ref().unwrap().published.manifest
    );
    for report in build.nodes.values() {
        assert_eq!(report.outcome, NodeOutcome::Accepted);
        assert_eq!(
            fixture.ddc.get(report.key.unwrap()).as_ref(),
            report.descriptor.as_ref()
        );
    }
}

#[test]
fn panicking_payload_drop_before_publication_preserves_success_reports() {
    for panic_at in [ObserverPanicAt::BuildStarted, ObserverPanicAt::NodeFinished] {
        assert_panicking_payload_drop_preserves_success(panic_at);
    }
}

#[test]
fn panicking_payload_drop_after_publication_preserves_committed_result() {
    for panic_at in [
        ObserverPanicAt::PublicationCommitted,
        ObserverPanicAt::BuildFinished,
    ] {
        assert_panicking_payload_drop_preserves_success(panic_at);
    }
}

#[test]
fn panicking_payload_drop_does_not_replace_original_processor_error() {
    for panic_at in [
        ObserverPanicAt::BuildStarted,
        ObserverPanicAt::NodeFinished,
        ObserverPanicAt::BuildFinished,
    ] {
        let source = ProcessorError::new("original processor error before observer failure");
        let captured = source.clone();
        let mut graph = BuildGraph::new();
        graph
            .add_job(BuildJob::new(JobId(1), [], move |_: &[&[u8]]| {
                Err(captured.clone())
            }))
            .unwrap();
        graph
            .add_job(BuildJob::new(JobId(2), [JobId(1)], |_: &[&[u8]]| {
                panic!("dependent of failed processor must not run")
            }))
            .unwrap();
        let specs = specs(1..=2);
        let mut reference = Fixture::new();
        let mut recorder = Recorder::new();
        let expected = reference.observed(&graph, &specs, 0, Default::default(), &mut recorder);
        recorder.assert_complete(&expected, 1..=2);
        recorder.assert_outcome(BuildOutcome::Failed);
        let expected_sequence = recorder
            .events
            .iter()
            .find(|event| panic_at.matches(&event.kind))
            .unwrap()
            .sequence;

        let mut fixture = Fixture::new();
        let mut sink = PanickingDropSink::new(panic_at);
        let build = fixture.observed(&graph, &specs, 0, Default::default(), &mut sink);
        assert!(matches!(
            &build.result,
            Err(BuildExecutionError::Graph(BuildError::ProcessorFailed {
                job: JobId(1),
                source: original,
            })) if original == &source
        ));
        assert_eq!(build.nodes, expected.nodes);
        assert!(matches!(
            &build.nodes[&JobId(1)].outcome,
            NodeOutcome::Failed(failure)
                if failure.kind == NodeFailureKind::Graph(BuildError::ProcessorFailed {
                    job: JobId(1),
                    source: source.clone(),
                })
        ));
        assert_eq!(build.nodes[&JobId(1)].evidence.processor_calls, 1);
        assert_eq!(build.nodes[&JobId(2)].outcome, NodeOutcome::NotRun);
        assert_eq!(build.nodes[&JobId(2)].evidence.processor_calls, 0);
        sink.assert_isolated(&build, expected_sequence);
        fixture.reopen();
        fixture.assert_unpublished();
    }
}

#[test]
fn sink_errors_and_panics_disable_only_sink_and_preserve_success_reports() {
    for panic in [false, true] {
        for fail_on in [0, 3] {
            let counts = counts(1..=3);
            let graph = graph(&[(1, &[]), (2, &[]), (3, &[1, 2])], &counts);
            let specs = specs(1..=3);
            let options = BuildObservationOptions {
                max_concurrency: 3,
                ..Default::default()
            };
            let mut reference = Fixture::new();
            let expected = reference.observed(&graph, &specs, 0, options, &mut Recorder::new());
            let mut fixture = Fixture::new();
            let mut sink = BrokenSink {
                calls: 0,
                panic,
                fail_on,
            };
            let build = fixture.observed(&graph, &specs, 0, options, &mut sink);
            assert_equivalent(
                expected.result.as_ref().unwrap(),
                build.result.as_ref().unwrap(),
            );
            assert_eq!(
                build.nodes, expected.nodes,
                "reports survive a disabled sink"
            );
            let failure = build.observer_failure.as_ref().unwrap();
            assert_eq!(failure.sequence, fail_on);
            assert_eq!(
                failure.error,
                if panic {
                    ObserverError::Panicked("deliberate observer panic".to_owned())
                } else {
                    ObserverError::Returned("deliberate observer error".to_owned())
                }
            );
            assert_eq!(
                sink.calls,
                fail_on as usize + 1,
                "never retry a disabled sink"
            );
            fixture.reopen();
            assert_eq!(
                fixture.store.current_revision().unwrap(),
                Some(BuildRevision(0))
            );
            for report in build.nodes.values() {
                assert_eq!(
                    fixture.ddc.get(report.key.unwrap()).as_ref(),
                    report.descriptor.as_ref()
                );
            }
        }
    }
}

#[test]
fn sink_failure_does_not_replace_original_processor_error_or_lose_notrun_reports() {
    for panic in [false, true] {
        let mut fixture = Fixture::new();
        let source = ProcessorError::new("cancelled is only user text, not a typed outcome");
        let captured = source.clone();
        let mut graph = BuildGraph::new();
        graph
            .add_job(BuildJob::new(JobId(1), [], move |_: &[&[u8]]| {
                Err(captured.clone())
            }))
            .unwrap();
        graph
            .add_job(BuildJob::new(JobId(2), [JobId(1)], |_: &[&[u8]]| {
                panic!("notrun callback")
            }))
            .unwrap();
        let mut sink = BrokenSink {
            calls: 0,
            panic,
            fail_on: 1,
        };
        let build = fixture.observed(&graph, &specs(1..=2), 0, Default::default(), &mut sink);
        assert!(
            matches!(&build.result, Err(BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(1), source: original })) if original == &source)
        );
        assert_eq!(build.nodes.len(), 2);
        let NodeOutcome::Failed(failure) = &build.nodes[&JobId(1)].outcome else {
            panic!("original typed failure")
        };
        assert_eq!(
            failure.kind,
            NodeFailureKind::Graph(BuildError::ProcessorFailed {
                job: JobId(1),
                source
            })
        );
        assert_eq!(build.nodes[&JobId(1)].evidence.processor_calls, 1);
        assert_eq!(build.nodes[&JobId(2)].outcome, NodeOutcome::NotRun);
        assert_eq!(build.nodes[&JobId(2)].evidence.processor_calls, 0);
        assert_eq!(sink.calls, 2);
        assert_eq!(build.observer_failure.as_ref().unwrap().sequence, 1);
        fixture.assert_unpublished();
    }
}

#[test]
fn empty_valid_graph_publishes_with_empty_complete_reports() {
    let mut fixture = Fixture::new();
    let mut recorder = Recorder::new();
    let build = fixture.observed(
        &BuildGraph::new(),
        &BTreeMap::new(),
        0,
        Default::default(),
        &mut recorder,
    );
    recorder.assert_complete(&build, []);
    recorder.assert_outcome(BuildOutcome::Published);
    assert!(build.result.is_ok());
    assert!(build.nodes.is_empty());
}
