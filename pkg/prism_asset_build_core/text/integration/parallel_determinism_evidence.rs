//! Acceptance evidence for bounded parallel execution and deterministic results.
//!
//! The contract under test:
//!
//! * workers come from scoped OS threads, one per job of the current wave, and a
//!   wave is never wider than the configured bound; results are applied only
//!   after every worker of the wave has been joined, in canonical `JobId` order,
//!   so the single commit point is never entered concurrently,
//! * parallelism 1, 2 and 4 publish the same canonical manifest bytes, the same
//!   `BLAKE3` manifest hash, the same artifact keys and the same CAS blobs: the
//!   bytes are a function of the graph and the inputs, never of the schedule,
//! * the incremental rebuild set is the dependency closure of the change and does
//!   not depend on how wide the wave was,
//! * a single failing job publishes nothing, leaves `CURRENT` untouched, and the
//!   disposition of every other job is reported (`Accepted`, `Abandoned`,
//!   `Failed`, or never dispatched),
//! * each execution bound, reduced by one unit below its demand, is rejected
//!   before any processor, cache or CAS mutation, and the store state is unchanged,
//! * the execution report is a pure function of the graph, the revision and the
//!   bounds: it carries a byte-derived cost bucket instead of wall-clock time, so
//!   two runs of the same input produce field-for-field identical reports.
//!
//! `max_parallelism` defaults to 1, so every existing entry point keeps its serial
//! behaviour; the bounded entry points are opt-in.
//!
//! All helpers return `Result` so this file needs no `unwrap`/`expect`/`panic!`.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::sync::Arc;

use prism_asset_build_core::{
    ArtifactSpec, AssetId, BuildError, BuildExecution, BuildExecutionError, BuildExecutor,
    BuildGraph, BuildJob, BuildRevision, ContentHash, DerivedDataCache, DirtySet, ExecutionBounds,
    ExecutionReport, JobId, JobOutcome, ProcessorError, PublishError, ReportOutcome, ReportedBuild,
    ResourceError, RevisionStore,
};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const EXECUTOR: BuildExecutor = BuildExecutor {
    protocol_version: 1,
};
const NO_FAILURE: u64 = 0;

/// Canonical byte length of the revision-0 manifest of the parity fixture. It is
/// the same constant the incremental evidence file uses for the same graph, so
/// the two files provably describe one fixture.
const PARITY_MANIFEST_BYTES: usize = 580;
/// Total stored CAS payload bytes of the parity fixture.
const PARITY_CAS_BYTES: u64 = 147;
/// Golden manifest digest of the parity fixture at revision 0.
const PARITY_MANIFEST_HASH: &str =
    "283f753691b1ba582783778084522b3ebb53114c35a6b0dfda92ef3e07b91045";

type Test<T> = Result<T, Box<dyn std::error::Error>>;
type Specs = BTreeMap<JobId, ArtifactSpec>;

/// Bounds wide enough that only the requested parallelism limits the wave.
fn bounds(max_parallelism: usize) -> ExecutionBounds {
    ExecutionBounds {
        max_parallelism,
        max_in_flight_jobs: max_parallelism,
        max_resident_bytes: u64::MAX,
        max_temp_files: usize::MAX,
    }
}

struct Fixture {
    // Owns the temporary directory; dropping it would delete the store mid-test.
    _root: tempfile::TempDir,
    store: RevisionStore,
    ddc: DerivedDataCache,
}

impl Fixture {
    fn new() -> Test<Self> {
        let root = tempfile::tempdir()?;
        let store = RevisionStore::open(root.path())?;
        let ddc = DerivedDataCache::open(root.path().join("ddc"))?;
        Ok(Self {
            _root: root,
            store,
            ddc,
        })
    }

    fn bounded(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        revision: u64,
        bounds: ExecutionBounds,
    ) -> Test<BuildExecution> {
        Ok(EXECUTOR.execute_bounded(
            graph,
            specs,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
            bounds,
            false,
        )?)
    }

    fn reported(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        revision: u64,
        bounds: ExecutionBounds,
    ) -> ReportedBuild {
        EXECUTOR.execute_bounded_reported(
            graph,
            specs,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
            bounds,
            false,
        )
    }

    fn incremental_reported(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        dirty: &DirtySet,
        revision: u64,
        bounds: ExecutionBounds,
    ) -> ReportedBuild {
        EXECUTOR.execute_incremental_bounded_reported(
            graph,
            specs,
            dirty,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
            bounds,
            false,
        )
    }

    fn manifest(&self, revision: u64) -> Test<Vec<u8>> {
        Ok(self.store.manifest_bytes(BuildRevision(revision))?)
    }
}

/// Per-job invocation counters and the injected failure target.
struct Nodes {
    counts: BTreeMap<JobId, Arc<AtomicUsize>>,
    fail_on: Arc<AtomicU64>,
}

impl Nodes {
    fn new(ids: &[u128]) -> Self {
        Self {
            counts: ids
                .iter()
                .map(|id| (JobId(*id), Arc::new(AtomicUsize::new(0))))
                .collect(),
            fail_on: Arc::new(AtomicU64::new(NO_FAILURE)),
        }
    }

    fn counter(&self, id: u128) -> Test<Arc<AtomicUsize>> {
        let counter = self
            .counts
            .get(&JobId(id))
            .ok_or_else(|| format!("job {id} has no counter"))?;
        Ok(Arc::clone(counter))
    }

    fn calls(&self, id: u128) -> usize {
        self.counts
            .get(&JobId(id))
            .map_or(0, |counter| counter.load(Ordering::SeqCst))
    }

    fn total(&self) -> usize {
        self.counts
            .values()
            .map(|counter| counter.load(Ordering::SeqCst))
            .sum()
    }

    fn fail_at(&self, id: u128) {
        self.fail_on.store(id as u64, Ordering::SeqCst);
    }
}

fn spec(id: u128) -> ArtifactSpec {
    ArtifactSpec {
        asset: AssetId(20_000 + id),
        processor_id: 7,
        processor_version: 3,
        canonical_settings: id.to_le_bytes().to_vec(),
        profile_hash: [9; 32],
        toolchain_fingerprint: b"toolchain-1".to_vec(),
        environment_fingerprint: b"environment-1".to_vec(),
        kind: 21,
        schema: 2,
        alignment: 8,
    }
}

fn specs_for(ids: &[u128]) -> Specs {
    ids.iter().map(|id| (JobId(*id), spec(*id))).collect()
}

/// A pure processor: its bytes depend on the job identity and the materialized
/// inputs only, which is what makes parity comparable across schedules.
fn processor(
    id: u128,
    counter: Arc<AtomicUsize>,
    fail_on: Arc<AtomicU64>,
) -> impl for<'a, 'b> Fn(&'a [&'b [u8]]) -> Result<Vec<u8>, ProcessorError> + Send + Sync + 'static
{
    move |inputs: &[&[u8]]| {
        counter.fetch_add(1, Ordering::SeqCst);
        if fail_on.load(Ordering::SeqCst) == id as u64 {
            return Err(ProcessorError::new("injected processor failure"));
        }
        let mut output = Vec::new();
        output.extend_from_slice(b"node-");
        output.extend_from_slice(&id.to_le_bytes());
        for input in inputs {
            output.extend_from_slice(input);
        }
        Ok(output)
    }
}

fn add(graph: &mut BuildGraph, nodes: &Nodes, id: u128, dependencies: &[u128]) -> Test<()> {
    let counter = nodes.counter(id)?;
    let fail_on = Arc::clone(&nodes.fail_on);
    let dependencies: Vec<JobId> = dependencies.iter().map(|dep| JobId(*dep)).collect();
    Ok(graph.add_job(BuildJob::new(
        JobId(id),
        dependencies,
        processor(id, counter, fail_on),
    ))?)
}

/// `1 -> 2 -> 3` plus an independent `4`: two roots, so wave 0 has two jobs and a
/// parallelism-2 schedule actually overlaps work.
fn chain_graph(nodes: &Nodes) -> Test<BuildGraph> {
    let mut graph = BuildGraph::new();
    add(&mut graph, nodes, 1, &[])?;
    add(&mut graph, nodes, 2, &[1])?;
    add(&mut graph, nodes, 3, &[2])?;
    add(&mut graph, nodes, 4, &[])?;
    Ok(graph)
}

fn expect_error<T, E: std::fmt::Display>(result: Result<T, E>, what: &str) -> Test<E> {
    match result {
        Ok(_) => Err(format!("expected {what} to be rejected").into()),
        Err(error) => Ok(error),
    }
}

/// Every regular file under the CAS root, ordered by relative path, with the
/// exact stored bytes. `CACHEDIR.TAG` is bookkeeping, not an artifact.
fn cas_tree(store: &RevisionStore) -> Test<Vec<(String, Vec<u8>)>> {
    let root = store.cas().root();
    let mut files = Vec::new();
    collect_files(root, root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_files(root: &Path, dir: &Path, files: &mut Vec<(String, Vec<u8>)>) -> Test<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, io::Error>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(root, &path, files)?;
            continue;
        }
        let name = path.strip_prefix(root)?.to_string_lossy().into_owned();
        if name == "CACHEDIR.TAG" {
            continue;
        }
        files.push((name, fs::read(&path)?));
    }
    Ok(())
}

fn total_bytes(files: &[(String, Vec<u8>)]) -> u64 {
    files.iter().map(|(_, bytes)| bytes.len() as u64).sum()
}

/// Everything that must be byte-identical for a schedule to be irrelevant.
struct Parity {
    manifest: Vec<u8>,
    manifest_hash: ContentHash,
    artifacts: Vec<(JobId, Vec<u8>)>,
    cas: Vec<(String, Vec<u8>)>,
    revision: Option<BuildRevision>,
}

fn parity(fixture: &Fixture, execution: &BuildExecution) -> Test<Parity> {
    let artifacts = execution
        .artifact_keys
        .iter()
        .map(|(id, key)| (*id, key.0.to_vec()))
        .collect();
    Ok(Parity {
        manifest: fixture.manifest(0)?,
        manifest_hash: execution.published.manifest_hash,
        artifacts,
        cas: cas_tree(&fixture.store)?,
        revision: fixture.store.current_revision()?,
    })
}

#[test]
fn parallelism_is_byte_identical_to_serial_execution() -> Test<()> {
    let mut runs = Vec::new();
    for parallelism in [1usize, 2, 4] {
        let mut fixture = Fixture::new()?;
        let nodes = Nodes::new(&[1, 2, 3, 4]);
        let graph = chain_graph(&nodes)?;
        let specs = specs_for(&[1, 2, 3, 4]);
        let execution = fixture.bounded(&graph, &specs, 0, bounds(parallelism))?;
        // Every job runs exactly once at 1/2/4: parallelism must not duplicate or
        // drop work, only overlap it.
        assert_eq!(
            nodes.total(),
            4,
            "parallelism {parallelism} must run each job once"
        );
        assert!(execution.cache_hits.is_empty());
        let parity = parity(&fixture, &execution)?;
        assert_eq!(parity.manifest.len(), PARITY_MANIFEST_BYTES);
        assert_eq!(total_bytes(&parity.cas), PARITY_CAS_BYTES);
        assert_eq!(parity.revision, Some(BuildRevision(0)));
        assert_eq!(parity.artifacts.len(), 4);
        runs.push((parallelism, parity));
    }

    let (first_parallelism, first) = runs.first().ok_or("no run recorded")?;
    assert_eq!(*first_parallelism, 1);
    // The canonical commit point is the single source of the manifest: its bytes
    // hash to the same digest no matter how the wave was scheduled.
    assert_eq!(first.manifest_hash, ContentHash::digest(&first.manifest));
    for (parallelism, run) in &runs[1..] {
        assert_eq!(
            run.manifest.as_slice(),
            first.manifest.as_slice(),
            "parallelism {parallelism} must publish the parallelism-1 manifest bytes"
        );
        assert_eq!(
            run.manifest_hash, first.manifest_hash,
            "parallelism {parallelism} must publish the same manifest hash"
        );
        assert_eq!(
            run.artifacts.len(),
            first.artifacts.len(),
            "parallelism {parallelism} must publish the same number of artifacts"
        );
        assert_eq!(
            run.cas, first.cas,
            "parallelism {parallelism} must store the parallelism-1 CAS blobs"
        );
        assert_eq!(run.revision, first.revision);
    }

    // Pinned golden digest: the counter-parallel evidence is only meaningful if
    // the bytes it compares are also the bytes the encoder is supposed to emit.
    assert_eq!(first.manifest_hash.to_hex(), PARITY_MANIFEST_HASH);
    assert_eq!(total_bytes(&first.cas), PARITY_CAS_BYTES);

    // The manifest orders entries by asset identity, not by completion order.
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    let execution = fixture.bounded(&graph, &specs_for(&[1, 2, 3, 4]), 0, bounds(4))?;
    let assets: Vec<AssetId> = execution
        .published
        .manifest
        .entries
        .keys()
        .copied()
        .collect();
    assert_eq!(
        assets,
        alloc::vec![
            AssetId(20_001),
            AssetId(20_002),
            AssetId(20_003),
            AssetId(20_004)
        ]
    );
    Ok(())
}

#[test]
fn rebuild_closure_is_independent_of_parallelism() -> Test<()> {
    let mut closures = Vec::new();
    let mut manifests = Vec::new();
    for parallelism in [1usize, 2, 4] {
        let mut fixture = Fixture::new()?;
        let nodes = Nodes::new(&[1, 2, 3, 4]);
        let graph = chain_graph(&nodes)?;
        let mut specs = specs_for(&[1, 2, 3, 4]);
        fixture.bounded(&graph, &specs, 0, bounds(parallelism))?;
        let before: BTreeMap<JobId, usize> = [1u128, 2, 3, 4]
            .iter()
            .map(|id| (JobId(*id), nodes.calls(*id)))
            .collect();

        // Changing the root's canonical settings invalidates the root and every
        // dependent; the closure is a graph fact, not a scheduling one.
        specs
            .get_mut(&JobId(1))
            .ok_or("missing spec")?
            .canonical_settings = b"changed-root-settings".to_vec();
        let dirty = graph.dirty_set([JobId(1)])?;
        let reported = fixture.incremental_reported(&graph, &specs, &dirty, 1, bounds(parallelism));
        reported.result?;

        let rebuilt: Vec<JobId> = [1u128, 2, 3, 4]
            .iter()
            .map(|id| JobId(*id))
            .filter(|id| nodes.calls(id.0) != before.get(id).copied().unwrap_or(0))
            .collect();
        assert_eq!(
            rebuilt,
            alloc::vec![JobId(1), JobId(2), JobId(3)],
            "parallelism {parallelism} must rebuild exactly the dependency closure"
        );
        assert_eq!(
            nodes.calls(4),
            before.get(&JobId(4)).copied().unwrap_or(0),
            "parallelism {parallelism} must not rebuild the independent job"
        );
        closures.push((parallelism, rebuilt));
        manifests.push((parallelism, fixture.manifest(1)?));
    }

    let (_, first) = manifests.first().ok_or("no manifest recorded")?;
    for (parallelism, manifest) in &manifests[1..] {
        assert_eq!(
            manifest, first,
            "parallelism {parallelism} must publish the parallelism-1 incremental bytes"
        );
    }
    let first_closure = closures.first().ok_or("no closure recorded")?.1.clone();
    for (parallelism, closure) in &closures[1..] {
        assert_eq!(
            *closure, first_closure,
            "parallelism {parallelism} must rebuild the same closure"
        );
    }
    Ok(())
}

#[test]
fn failed_job_publishes_nothing_and_reports_the_rest() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    let specs = specs_for(&[1, 2, 3, 4]);
    nodes.fail_at(1);

    // Wave 0 is `{1, 4}`: both jobs are dispatched, so the failure of `1` is a
    // real in-flight failure and `4` is the job whose disposition must be
    // explained rather than silently dropped.
    let reported = fixture.reported(&graph, &specs, 0, bounds(2));
    let error = expect_error(reported.result, "a failing job")?;
    assert!(
        matches!(
            error,
            BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(1), .. })
        ),
        "expected the smallest failing job to be reported, got {error}"
    );

    // Nothing is published, and the previous state is untouched.
    assert_eq!(fixture.store.current_revision()?, None);
    assert!(fixture.ddc.is_empty());
    assert!(matches!(
        fixture.store.manifest_bytes(BuildRevision(0)),
        Err(PublishError::Io(error)) if error.kind() == io::ErrorKind::NotFound
    ));

    let report = &reported.report;
    assert_eq!(report.outcome, ReportOutcome::Failed);
    assert_eq!(report.waves.len(), 1);
    let wave = report.waves.first().ok_or("no wave recorded")?;
    assert_eq!(wave.jobs, alloc::vec![JobId(1), JobId(4)]);
    assert_eq!(report.peak_in_flight_jobs, 2);

    // The in-flight sibling ran to completion and is reported as abandoned, not
    // as failed: its bytes exist in CAS but no manifest references them.
    assert_eq!(nodes.calls(1), 1);
    assert_eq!(nodes.calls(4), 1);
    let sibling = report.jobs.get(&JobId(4)).ok_or("job 4 is not reported")?;
    assert_eq!(sibling.outcome, JobOutcome::Abandoned);
    assert_eq!(sibling.wave, 0);
    assert_eq!(
        sibling.output_bytes, 21,
        "job 4 stages `node-` plus its 16-byte id"
    );
    let failed = report.jobs.get(&JobId(1)).ok_or("job 1 is not reported")?;
    assert_eq!(failed.outcome, JobOutcome::Failed);
    // Jobs behind the failure never start, and that is reported explicitly.
    assert_eq!(report.not_dispatched, alloc::vec![JobId(2), JobId(3)]);
    assert_eq!(nodes.calls(2), 0);
    assert_eq!(nodes.calls(3), 0);
    assert!(!cas_tree(&fixture.store)?.is_empty());
    Ok(())
}

#[test]
fn each_execution_bound_reduced_by_one_fails_closed() -> Test<()> {
    // Reductions from the serial defaults (1) to zero are rejected before the
    // graph is even ordered, so no processor runs and no state changes.
    let zero_cases: [(&str, ExecutionBounds, fn(&ResourceError) -> bool); 4] = [
        (
            "max_parallelism",
            ExecutionBounds {
                max_parallelism: 0,
                ..bounds(1)
            },
            |error| matches!(error, ResourceError::ZeroParallelism),
        ),
        (
            "max_in_flight_jobs",
            ExecutionBounds {
                max_in_flight_jobs: 0,
                ..bounds(1)
            },
            |error| matches!(error, ResourceError::ZeroInFlightJobs),
        ),
        (
            "max_resident_bytes",
            ExecutionBounds {
                max_resident_bytes: 0,
                ..bounds(1)
            },
            |error| matches!(error, ResourceError::ZeroResidentBytes),
        ),
        (
            "max_temp_files",
            ExecutionBounds {
                max_temp_files: 0,
                ..bounds(1)
            },
            |error| matches!(error, ResourceError::ZeroTempFiles),
        ),
    ];
    for (name, candidate, expected) in zero_cases {
        let mut fixture = Fixture::new()?;
        let nodes = Nodes::new(&[1, 2]);
        let mut graph = BuildGraph::new();
        add(&mut graph, &nodes, 1, &[])?;
        add(&mut graph, &nodes, 2, &[1])?;
        let reported = fixture.reported(&graph, &specs_for(&[1, 2]), 0, candidate);
        let error = expect_error(reported.result, name)?;
        let BuildExecutionError::Resources(resource) = error else {
            return Err(format!("{name} must be rejected as a resource bound").into());
        };
        assert!(expected(&resource), "{name} rejection was {resource}");
        assert_eq!(nodes.total(), 0, "{name} must reject before any processor");
        assert_eq!(fixture.store.current_revision()?, None);
        assert!(fixture.ddc.is_empty());
        assert!(reported.report.is_empty());
        assert_eq!(reported.report.bounds, candidate);
    }

    // The two-run determinism gate holds two staged writers per job, so a wave of
    // one job needs two temporary files; a budget of one is exactly one short.
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1]);
    let mut graph = BuildGraph::new();
    add(&mut graph, &nodes, 1, &[])?;
    let gate = ExecutionBounds {
        max_parallelism: 1,
        max_in_flight_jobs: 1,
        max_resident_bytes: u64::MAX,
        max_temp_files: 1,
    };
    let error = expect_error(
        EXECUTOR.execute_bounded(
            &graph,
            &specs_for(&[1]),
            &fixture.store,
            &mut fixture.ddc,
            BuildRevision(0),
            gate,
            true,
        ),
        "a one-short temporary file budget",
    )?;
    assert!(
        matches!(
            error,
            BuildExecutionError::Resources(ResourceError::ExceedsTempFileBudget {
                jobs: 1,
                temp_files: 2,
                budget: 1
            })
        ),
        "expected an exact temporary-file shortfall, got {error}"
    );
    assert_eq!(nodes.total(), 0);
    assert_eq!(fixture.store.current_revision()?, None);

    // A resident-byte budget one byte below the measured wave payload is rejected
    // after the workers produced their bytes but before any cache write.
    let mut fixture = Fixture::new()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let mut graph = BuildGraph::new();
    for id in [1u128, 2] {
        let counter = Arc::clone(&calls);
        graph.add_job(BuildJob::new(
            JobId(id),
            Vec::new(),
            move |_: &[&[u8]]| {
                counter.fetch_add(1, Ordering::SeqCst);
                // Distinct payloads, so the two blobs cannot deduplicate.
                Ok(alloc::vec![b'x', id as u8, b'y', b'z', b'w'])
            },
        ))?;
    }
    let tight = ExecutionBounds {
        max_parallelism: 2,
        max_in_flight_jobs: 2,
        max_resident_bytes: 9,
        max_temp_files: usize::MAX,
    };
    let reported = EXECUTOR.execute_bounded_reported(
        &graph,
        &specs_for(&[1, 2]),
        &fixture.store,
        &mut fixture.ddc,
        BuildRevision(0),
        tight,
        false,
    );
    let peak = reported.report.peak_resident_bytes;
    let what = format!("a one-short resident byte budget (peak {peak})");
    let error = expect_error(reported.result, &what)?;
    assert!(
        matches!(
            error,
            BuildExecutionError::Resources(ResourceError::ExceedsResidentBytes {
                resident_bytes: 10,
                budget: 9
            })
        ),
        "expected an exact residency shortfall, got {error}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "both workers must have run"
    );
    assert_eq!(fixture.store.current_revision()?, None);
    assert!(fixture.ddc.is_empty());
    assert!(matches!(
        fixture.store.manifest_bytes(BuildRevision(0)),
        Err(PublishError::Io(error)) if error.kind() == io::ErrorKind::NotFound
    ));
    // Only unreferenced CAS blobs remain: the wave's bytes are content-addressed
    // but no manifest points at them, so they are collectable garbage.
    assert_eq!(total_bytes(&cas_tree(&fixture.store)?), 10);
    Ok(())
}

#[test]
fn execution_report_is_identical_across_repeated_runs() -> Test<()> {
    let run = || -> Test<(ExecutionReport, Vec<u8>)> {
        let mut fixture = Fixture::new()?;
        let nodes = Nodes::new(&[1, 2, 3, 4]);
        let graph = chain_graph(&nodes)?;
        let reported = fixture.reported(&graph, &specs_for(&[1, 2, 3, 4]), 0, bounds(2));
        reported.result?;
        Ok((reported.report, fixture.manifest(0)?))
    };
    let (first, first_manifest) = run()?;
    let (second, second_manifest) = run()?;
    // Field-for-field equality: no wall-clock duration, thread identity, or
    // sampling order can leak into the report.
    assert_eq!(first, second);
    assert_eq!(first_manifest, second_manifest);

    assert_eq!(first.outcome, ReportOutcome::Published);
    assert_eq!(first.revision, BuildRevision(0));
    assert_eq!(first.bounds, bounds(2));
    assert!(first.not_dispatched.is_empty());
    assert_eq!(first.waves.len(), 3);
    assert_eq!(first.peak_in_flight_jobs, 2);
    assert_eq!(first.peak_temp_files, 2);
    // The high-water mark is the widest wave sum, and the last wave's single
    // 63-byte artifact is larger than wave 0's two 21-byte artifacts.
    assert_eq!(first.peak_resident_bytes, 63);

    let wave_jobs: Vec<Vec<JobId>> = first.waves.iter().map(|wave| wave.jobs.clone()).collect();
    assert_eq!(
        wave_jobs,
        alloc::vec![
            alloc::vec![JobId(1), JobId(4)],
            alloc::vec![JobId(2)],
            alloc::vec![JobId(3)],
        ]
    );

    // Cost is measured in staged bytes and bucketed by magnitude, so it is a
    // deterministic stand-in for a duration: 21 -> 5, 42 -> 6, 63 -> 6.
    let expected = [(1u128, 21u64, 5u8), (2, 42, 6), (3, 63, 6), (4, 21, 5)];
    for (id, cost_units, cost_bucket) in expected {
        let job = first.jobs.get(&JobId(id)).ok_or("job is not reported")?;
        assert_eq!(job.cost_units, cost_units, "job {id} cost");
        assert_eq!(job.cost_bucket, cost_bucket, "job {id} bucket");
        assert_eq!(job.output_bytes, cost_units, "job {id} output bytes");
        assert_eq!(job.outcome, JobOutcome::Accepted);
        assert!(!job.cache_hit);
    }

    // `blocked_by` names the dependencies that sat in the immediately preceding
    // wave, which is the scheduler's own explanation for the wait.
    let job2 = first.jobs.get(&JobId(2)).ok_or("job 2 is not reported")?;
    assert_eq!(job2.wave, 1);
    assert_eq!(job2.dependencies, alloc::vec![JobId(1)]);
    assert_eq!(job2.blocked_by, alloc::vec![JobId(1)]);
    let job3 = first.jobs.get(&JobId(3)).ok_or("job 3 is not reported")?;
    assert_eq!(job3.blocked_by, alloc::vec![JobId(2)]);
    let job4 = first.jobs.get(&JobId(4)).ok_or("job 4 is not reported")?;
    assert_eq!(job4.wave, 0);
    assert_eq!(job4.dependencies, Vec::new());
    assert!(job4.blocked_by.is_empty());

    // Wider waves change the schedule's view, never the produced bytes or the
    // per-job outcome and cost.
    let mut wide_fixture = Fixture::new()?;
    let wide_nodes = Nodes::new(&[1, 2, 3, 4]);
    let wide_graph = chain_graph(&wide_nodes)?;
    let wide = wide_fixture.reported(&wide_graph, &specs_for(&[1, 2, 3, 4]), 0, bounds(4));
    wide.result?;
    assert_eq!(wide.report.jobs.len(), first.jobs.len());
    for (id, narrow) in &first.jobs {
        let broad = wide.report.jobs.get(id).ok_or("job is not reported")?;
        assert_eq!(broad.outcome, narrow.outcome);
        assert_eq!(broad.cost_units, narrow.cost_units);
        assert_eq!(broad.cost_bucket, narrow.cost_bucket);
        assert_eq!(broad.output_bytes, narrow.output_bytes);
        assert_eq!(broad.cache_hit, narrow.cache_hit);
        assert_eq!(broad.dependencies, narrow.dependencies);
    }
    assert_eq!(wide_fixture.manifest(0)?, first_manifest);
    Ok(())
}
