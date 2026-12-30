//! Acceptance evidence for deterministic incremental rebuild.
//!
//! The contract under test is the one the build engine already implements:
//!
//! * the rebuild set is exactly the dependency closure of the change (and a
//!   conservative superset is the only thing allowed to be larger),
//! * an incremental revision is byte-for-byte the same as a full rebuild of the
//!   same inputs, including the canonical manifest bytes and every CAS blob,
//! * reuse is refused whenever the stored fingerprint and the stored bytes
//!   disagree, in either direction,
//! * a failure in the middle of a build leaves the previous revision and every
//!   artifact it references byte-identical, and never publishes a half manifest,
//! * budgets are fail-closed at one unit below the declared demand,
//! * job insertion order never influences the published bytes.
//!
//! All helpers return `Result` so the file needs no `unwrap`/`expect`/`panic!`.

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;

use prism_asset_build_core::{
    ArtifactSpec, AssetId, BuildError, BuildExecution, BuildExecutionError, BuildExecutor,
    BuildGraph, BuildInputSnapshot, BuildJob, BuildResources, BuildRevision, ContentHash,
    DerivedDataCache, DirtySet, JobId, ProcessorError, PublishError, ResourceError, RevisionStore,
};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const EXECUTOR: BuildExecutor = BuildExecutor {
    protocol_version: 1,
};
const NO_FAILURE: u64 = 0;

/// Canonical byte length of the revision-1 manifest of the parity fixture.
const PARITY_MANIFEST_BYTES: usize = 580;
/// Total stored CAS payload bytes after the parity fixture's incremental and
/// full rebuilds; both stores must hold exactly this many bytes.
const PARITY_CAS_BYTES: u64 = 147;

type Test<T> = Result<T, Box<dyn std::error::Error>>;
type Specs = BTreeMap<JobId, ArtifactSpec>;

struct Fixture {
    root: tempfile::TempDir,
    store: RevisionStore,
    ddc: DerivedDataCache,
}

// The engine's error type is deliberately rich; boxing it here would only move
// the allocation into every assertion in this file.
#[expect(
    clippy::result_large_err,
    reason = "the engine error type is deliberately rich; boxing it would move the allocation into every assertion"
)]
impl Fixture {
    fn new() -> Test<Self> {
        let root = tempfile::tempdir()?;
        let store = RevisionStore::open(root.path())?;
        let ddc = DerivedDataCache::open(root.path().join("ddc"))?;
        Ok(Self { root, store, ddc })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn full(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        revision: u64,
    ) -> Result<BuildExecution, BuildExecutionError> {
        EXECUTOR.execute(
            graph,
            specs,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
        )
    }

    fn incremental(
        &mut self,
        graph: &BuildGraph,
        specs: &Specs,
        dirty: &DirtySet,
        revision: u64,
    ) -> Result<BuildExecution, BuildExecutionError> {
        EXECUTOR.execute_incremental(
            graph,
            specs,
            dirty,
            &self.store,
            &mut self.ddc,
            BuildRevision(revision),
        )
    }
}

/// Counters, fault injection and the immutable identity of every test job.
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

    fn tally(&self) -> BTreeMap<JobId, usize> {
        self.counts
            .iter()
            .map(|(id, counter)| (*id, counter.load(Ordering::SeqCst)))
            .collect()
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

/// A pure processor: its bytes are a function of the job identity and the
/// materialized inputs only, which is what makes parity comparable.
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
    graph.add_job(BuildJob::new(
        JobId(id),
        dependencies,
        processor(id, counter, fail_on),
    ))?;
    Ok(())
}

/// `1 -> 2 -> 3` plus an independent `4`.
fn chain_graph(nodes: &Nodes) -> Test<BuildGraph> {
    let mut graph = BuildGraph::new();
    add(&mut graph, nodes, 1, &[])?;
    add(&mut graph, nodes, 2, &[1])?;
    add(&mut graph, nodes, 3, &[2])?;
    add(&mut graph, nodes, 4, &[])?;
    Ok(graph)
}

/// `1 -> {2, 3} -> 4` plus an independent `5`.
fn diamond_graph(nodes: &Nodes) -> Test<BuildGraph> {
    diamond_in_order(nodes, &[1, 2, 3, 4, 5])
}

fn diamond_in_order(nodes: &Nodes, order: &[u128]) -> Test<BuildGraph> {
    let mut graph = BuildGraph::new();
    for id in order {
        let dependencies: &[u128] = match *id {
            2 | 3 => &[1],
            4 => &[2, 3],
            _ => &[],
        };
        add(&mut graph, nodes, *id, dependencies)?;
    }
    Ok(graph)
}

/// `1 -> 2 -> 3` where the first job emits fresh bytes on every generation, so
/// a mid-build failure leaves a genuinely new, unpublished artifact behind.
fn fault_graph(nodes: &Nodes, generation: Arc<AtomicU64>) -> Test<BuildGraph> {
    let mut graph = BuildGraph::new();
    let counter = nodes.counter(1)?;
    let fail_on = Arc::clone(&nodes.fail_on);
    graph.add_job(BuildJob::new(
        JobId(1),
        Vec::new(),
        move |_: &[&[u8]]| {
            counter.fetch_add(1, Ordering::SeqCst);
            if fail_on.load(Ordering::SeqCst) == 1 {
                return Err(ProcessorError::new("injected processor failure"));
            }
            let mut output = Vec::from(&b"generation-"[..]);
            output.extend_from_slice(&generation.load(Ordering::SeqCst).to_le_bytes());
            Ok(output)
        },
    ))?;
    add(&mut graph, nodes, 2, &[1])?;
    add(&mut graph, nodes, 3, &[2])?;
    Ok(graph)
}

fn expect_error<T, E: std::fmt::Display>(result: Result<T, E>, what: &str) -> Test<E> {
    match result {
        Ok(_) => Err(format!("expected {what} to be rejected").into()),
        Err(error) => Ok(error),
    }
}

fn rebuilt(before: &BTreeMap<JobId, usize>, after: &BTreeMap<JobId, usize>) -> BTreeSet<JobId> {
    after
        .iter()
        .filter(|(id, count)| before.get(id).copied() != Some(**count))
        .map(|(id, _)| *id)
        .collect()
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

#[test]
fn chain_and_diamond_rebuild_sets_equal_the_dependency_closure() -> Test<()> {
    // Chain: changing A rebuilds A, B and C, and never the independent node.
    let mut chain = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    let specs = specs_for(&[1, 2, 3, 4]);
    chain.full(&graph, &specs, 0)?;
    let before = nodes.tally();
    assert_eq!(
        before.values().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([1])
    );

    let dirty = graph.dirty_set([JobId(1)])?;
    assert_eq!(
        dirty.jobs().collect::<Vec<_>>(),
        [JobId(1), JobId(2), JobId(3)]
    );
    let second = chain.incremental(&graph, &specs, &dirty, 1)?;
    let after = nodes.tally();
    let chain_rebuilt = rebuilt(&before, &after);

    assert_eq!(
        chain_rebuilt,
        BTreeSet::from([JobId(1), JobId(2), JobId(3)]),
        "chain rebuild set must be exactly the dependency closure"
    );
    // The contract allows a conservative superset; it never allows a subset.
    assert!(chain_rebuilt.is_superset(&dirty.jobs().collect::<BTreeSet<_>>()));
    assert_eq!(second.cache_hits, BTreeSet::from([JobId(4)]));
    assert_eq!(
        after[&JobId(4)],
        before[&JobId(4)],
        "the independent job must be reused, not rebuilt"
    );

    // Diamond: changing A rebuilds both branches and the join, not the
    // unrelated node.
    let mut diamond = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4, 5]);
    let graph = diamond_graph(&nodes)?;
    let specs = specs_for(&[1, 2, 3, 4, 5]);
    diamond.full(&graph, &specs, 0)?;
    let before = nodes.tally();
    let dirty = graph.dirty_set([JobId(1)])?;
    assert_eq!(
        dirty.jobs().collect::<Vec<_>>(),
        [JobId(1), JobId(2), JobId(3), JobId(4)]
    );
    let second = diamond.incremental(&graph, &specs, &dirty, 1)?;
    let after = nodes.tally();

    assert_eq!(
        rebuilt(&before, &after),
        BTreeSet::from([JobId(1), JobId(2), JobId(3), JobId(4)])
    );
    assert_eq!(second.cache_hits, BTreeSet::from([JobId(5)]));

    // Changing only B rebuilds exactly B and the join: no over-rebuild of the
    // unchanged branch, which is the "not one job more" half of the contract.
    let before = nodes.tally();
    let dirty = graph.dirty_set([JobId(2)])?;
    assert_eq!(dirty.jobs().collect::<Vec<_>>(), [JobId(2), JobId(4)]);
    let third = diamond.incremental(&graph, &specs, &dirty, 2)?;
    let after = nodes.tally();

    assert_eq!(
        rebuilt(&before, &after),
        BTreeSet::from([JobId(2), JobId(4)])
    );
    assert_eq!(
        third.cache_hits,
        BTreeSet::from([JobId(1), JobId(3), JobId(5)])
    );
    Ok(())
}

#[test]
fn persisted_build_inputs_answer_the_minimal_rebuild_set() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    let specs = specs_for(&[1, 2, 3, 4]);

    let mut first = BuildInputSnapshot::new();
    for id in [1_u128, 2, 3, 4] {
        first.set_settings(JobId(id), vec![id as u8]);
    }
    EXECUTOR.execute_explained_with_resources(
        &graph,
        &specs,
        &first,
        &fixture.store,
        &mut fixture.ddc,
        BuildRevision(0),
        1,
        BuildResources::UNLIMITED,
        false,
    )?;

    // Only the root's recorded input changes; the graph says that invalidates
    // the root and everything downstream of it.
    let mut second = first.clone();
    second.set_settings(JobId(1), vec![0xff]);
    let before = nodes.tally();
    let result = EXECUTOR.execute_explained_with_resources(
        &graph,
        &specs,
        &second,
        &fixture.store,
        &mut fixture.ddc,
        BuildRevision(1),
        1,
        BuildResources::UNLIMITED,
        false,
    )?;

    assert_eq!(
        rebuilt(&before, &nodes.tally()),
        BTreeSet::from([JobId(1), JobId(2), JobId(3)])
    );
    assert_eq!(result.cache_hits, BTreeSet::from([JobId(4)]));

    // The answer is durable: it can be read back from the committed revision.
    let committed = EXECUTOR.load_committed_build_inputs(fixture.root.path(), BuildRevision(1))?;
    assert_eq!(committed.revision, BuildRevision(1));
    assert_eq!(committed.previous_revision, Some(BuildRevision(0)));
    assert_eq!(
        committed.plan.dirty_set().jobs().collect::<Vec<_>>(),
        [JobId(1), JobId(2), JobId(3)]
    );
    assert_eq!(committed.plan.changes().len(), 1);
    assert_eq!(
        committed.snapshot.canonical_bytes(),
        second.canonical_bytes()
    );
    Ok(())
}

#[test]
fn incremental_revision_matches_a_full_rebuild_byte_for_byte() -> Test<()> {
    let mut incremental = Fixture::new()?;
    let incremental_nodes = Nodes::new(&[1, 2, 3, 4]);
    let incremental_graph = chain_graph(&incremental_nodes)?;

    let mut full = Fixture::new()?;
    let full_nodes = Nodes::new(&[1, 2, 3, 4]);
    let full_graph = chain_graph(&full_nodes)?;

    // Both stores start from the same committed revision.
    let mut changed = specs_for(&[1, 2, 3, 4]);
    incremental.full(&incremental_graph, &changed, 0)?;
    full.full(&full_graph, &changed, 0)?;
    assert_eq!(
        incremental.store.manifest_bytes(BuildRevision(0))?,
        full.store.manifest_bytes(BuildRevision(0))?
    );
    assert_eq!(cas_tree(&incremental.store)?, cas_tree(&full.store)?);

    // A real input change: the root's canonical settings feed its fingerprint,
    // so the root and every dependent job get new artifact keys and new bytes.
    changed
        .get_mut(&JobId(1))
        .ok_or("missing spec")?
        .canonical_settings = b"changed-root-settings".to_vec();

    let before_incremental = incremental_nodes.tally();
    let before_full = full_nodes.tally();
    let dirty = incremental_graph.dirty_set([])?;
    let incremental_result = incremental.incremental(&incremental_graph, &changed, &dirty, 1)?;

    // A full rebuild is the same graph against a cold cache: no reuse at all.
    let mut full_ddc = DerivedDataCache::open(full.path("ddc-cold"))?;
    let full_result = EXECUTOR.execute(
        &full_graph,
        &changed,
        &full.store,
        &mut full_ddc,
        BuildRevision(1),
    )?;

    // The incremental run rebuilt only the fingerprint-invalidated closure; the
    // full run rebuilt everything. Same inputs, so the bytes must agree.
    assert_eq!(
        rebuilt(&before_incremental, &incremental_nodes.tally()),
        BTreeSet::from([JobId(1), JobId(2), JobId(3)])
    );
    assert_eq!(incremental_result.cache_hits, BTreeSet::from([JobId(4)]));
    assert_eq!(
        rebuilt(&before_full, &full_nodes.tally()),
        BTreeSet::from([JobId(1), JobId(2), JobId(3), JobId(4)])
    );
    assert!(full_result.cache_hits.is_empty());

    let incremental_manifest = incremental.store.manifest_bytes(BuildRevision(1))?;
    let full_manifest = full.store.manifest_bytes(BuildRevision(1))?;
    assert_eq!(incremental_manifest.len(), PARITY_MANIFEST_BYTES);
    assert_eq!(incremental_manifest, full_manifest);
    assert_eq!(incremental_result.artifact_keys, full_result.artifact_keys);
    assert_eq!(
        incremental_result.published.manifest.entries,
        full_result.published.manifest.entries
    );

    let incremental_tree = cas_tree(&incremental.store)?;
    let full_tree = cas_tree(&full.store)?;
    assert_eq!(total_bytes(&incremental_tree), PARITY_CAS_BYTES);
    assert_eq!(incremental_tree.len(), full_tree.len());
    assert_eq!(incremental_tree, full_tree);
    Ok(())
}

#[test]
fn changed_fingerprint_and_damaged_storage_both_force_a_rebuild() -> Test<()> {
    // (1) The fingerprint changed while every stored byte is intact: the engine
    // must derive a new key and rebuild instead of trusting the old artifact.
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    let specs = specs_for(&[1, 2, 3, 4]);
    fixture.full(&graph, &specs, 0)?;
    let intact = cas_tree(&fixture.store)?;

    let mut toolchain_changed = specs.clone();
    toolchain_changed
        .get_mut(&JobId(2))
        .ok_or("missing spec")?
        .toolchain_fingerprint = b"toolchain-2".to_vec();
    let before = nodes.tally();
    let dirty = graph.dirty_set([])?;
    let result = fixture.incremental(&graph, &toolchain_changed, &dirty, 1)?;

    assert_eq!(
        rebuilt(&before, &nodes.tally()),
        BTreeSet::from([JobId(2), JobId(3)]),
        "only the re-fingerprinted job and its dependents may rebuild"
    );
    assert_eq!(result.cache_hits, BTreeSet::from([JobId(1), JobId(4)]));
    // Every artifact from the first revision is still present and unchanged.
    let after_first = cas_tree(&fixture.store)?;
    for entry in &intact {
        assert!(
            after_first.contains(entry),
            "stored artifact {} was rewritten by a fingerprint change",
            entry.0
        );
    }

    // (2) A damaged blob with an unchanged manifest fingerprint: reuse must be
    // refused and the artifact restored to its exact canonical bytes.
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3, 4]);
    let graph = chain_graph(&nodes)?;
    fixture.full(&graph, &specs, 0)?;
    let reference = fixture.store.manifest_bytes(BuildRevision(0))?;
    let reference_manifest = fixture.store.manifest(BuildRevision(0))?;
    let descriptor = reference_manifest.entries[&specs[&JobId(3)].asset].clone();
    let canonical = fixture.store.cas().read(descriptor.content_hash)?;
    let mut damaged = fixture.store.cas().read(descriptor.content_hash)?;
    damaged[0] ^= 0xff;
    fs::write(
        fixture.store.cas().blob_path(descriptor.content_hash),
        &damaged,
    )?;

    let before = nodes.tally();
    let dirty = graph.dirty_set([])?;
    let result = fixture.incremental(&graph, &specs, &dirty, 1)?;

    assert_eq!(
        rebuilt(&before, &nodes.tally()),
        BTreeSet::from([JobId(3)]),
        "a blob that fails verification must be rebuilt, not reused"
    );
    assert_eq!(
        result.cache_hits,
        BTreeSet::from([JobId(1), JobId(2), JobId(4)])
    );
    assert_eq!(
        fixture.store.cas().read(descriptor.content_hash)?,
        canonical,
        "the rebuilt artifact must be byte-identical to the canonical output"
    );
    assert_eq!(fixture.store.manifest_bytes(BuildRevision(0))?, reference);
    Ok(())
}

#[test]
fn failed_incremental_build_leaves_the_previous_revision_byte_identical() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let nodes = Nodes::new(&[1, 2, 3]);
    let generation = Arc::new(AtomicU64::new(0));
    let graph = fault_graph(&nodes, Arc::clone(&generation))?;
    let mut specs = specs_for(&[1, 2, 3]);
    fixture.full(&graph, &specs, 0)?;

    let manifest_before = fixture.store.manifest_bytes(BuildRevision(0))?;
    let tree_before = cas_tree(&fixture.store)?;
    let referenced_before: BTreeSet<ContentHash> = fixture
        .store
        .manifest(BuildRevision(0))?
        .entries
        .values()
        .map(|descriptor| descriptor.content_hash)
        .collect();

    // A real input change on the root (new fingerprint, fresh bytes) while the
    // dependent job fails mid-build.
    generation.store(1, Ordering::SeqCst);
    specs
        .get_mut(&JobId(1))
        .ok_or("missing spec")?
        .canonical_settings = b"root-settings-2".to_vec();
    nodes.fail_at(2);
    let dirty = graph.dirty_set([JobId(1)])?;
    let error = expect_error(
        fixture.incremental(&graph, &specs, &dirty, 1),
        "the injected failure",
    )?;

    assert!(
        matches!(
            error,
            BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(2), .. })
        ),
        "expected the injected failure to surface for job 2, got {error:?} ({error})"
    );
    assert_eq!(fixture.store.current_revision()?, Some(BuildRevision(0)));
    assert_eq!(
        fixture.store.manifest_bytes(BuildRevision(0))?,
        manifest_before,
        "the committed manifest must not change"
    );
    assert!(matches!(
        fixture.store.manifest_bytes(BuildRevision(1)),
        Err(PublishError::Io(error)) if error.kind() == io::ErrorKind::NotFound
    ));

    // Every file that existed before the failed build still holds exactly the
    // same bytes: nothing is truncated, rewritten or replaced in place.
    let tree_after = cas_tree(&fixture.store)?;
    for entry in &tree_before {
        assert!(
            tree_after.contains(entry),
            "pre-existing artifact {} changed during a failed build",
            entry.0
        );
    }
    // The only permitted residue is a fully written, unreferenced artifact from
    // the work that already finished; it is garbage, never a partial product.
    let residue: Vec<&(String, Vec<u8>)> = tree_after
        .iter()
        .filter(|entry| !tree_before.contains(entry))
        .collect();
    assert!(
        !residue.is_empty(),
        "the fixture must produce a new artifact before failing"
    );
    for entry in residue {
        assert!(
            !referenced_before.contains(&ContentHash::digest(&entry.1)),
            "residue {} must not be a partial version of a referenced artifact",
            entry.0
        );
    }
    Ok(())
}

#[test]
fn each_budget_reduced_by_one_fails_closed_without_publishing() -> Test<()> {
    // (1) Artifact byte bound, one byte below the actual output.
    let mut fixture = Fixture::new()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut graph = BuildGraph::new();
    graph.add_job(
        BuildJob::new(JobId(1), Vec::new(), move |_: &[&[u8]]| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(b"four".to_vec())
        })
        .with_max_output_bytes(3),
    )?;
    let specs = specs_for(&[1]);
    let error = expect_error(fixture.full(&graph, &specs, 0), "an oversized artifact")?;
    assert!(matches!(
        error,
        BuildExecutionError::InvalidOutput(JobId(1), "output exceeds declared byte bound")
    ));
    assert!(fixture.store.current_revision()?.is_none());
    assert!(fixture.ddc.is_empty());
    assert!(!fixture
        .store
        .cas()
        .blob_path(ContentHash::digest(b"four"))
        .exists());

    // (2) Materialized input budget, one byte below the produced input.
    let mut fixture = Fixture::new()?;
    let producer = Arc::new(AtomicUsize::new(0));
    let consumer = Arc::new(AtomicUsize::new(0));
    let producer_count = Arc::clone(&producer);
    let consumer_count = Arc::clone(&consumer);
    let mut graph = BuildGraph::new();
    graph.add_job(BuildJob::new(
        JobId(1),
        Vec::new(),
        move |_: &[&[u8]]| {
            producer_count.fetch_add(1, Ordering::SeqCst);
            Ok(b"four".to_vec())
        },
    ))?;
    graph.add_job(
        BuildJob::new(JobId(2), [JobId(1)], move |inputs: &[&[u8]]| {
            consumer_count.fetch_add(1, Ordering::SeqCst);
            Ok(inputs.concat())
        })
        .with_max_materialized_input_bytes(3),
    )?;
    let specs = specs_for(&[1, 2]);
    let error = expect_error(
        fixture.full(&graph, &specs, 0),
        "an over-budget materialized input",
    )?;
    assert!(
        matches!(
            &error,
            BuildExecutionError::Graph(BuildError::ProcessorFailed { job: JobId(2), source })
                if source.message() == "processor inputs exceed materialization byte bound"
        ),
        "expected a materialization bound rejection, got {error}"
    );
    assert_eq!(producer.load(Ordering::SeqCst), 1);
    assert_eq!(
        consumer.load(Ordering::SeqCst),
        0,
        "the over-budget consumer must never run"
    );
    assert!(fixture.store.current_revision()?.is_none());
    assert!(matches!(
        fixture.store.manifest_bytes(BuildRevision(0)),
        Err(PublishError::Io(error)) if error.kind() == io::ErrorKind::NotFound
    ));

    // (3) Declared resource demand, one byte below the declared memory.
    let mut fixture = Fixture::new()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut graph = BuildGraph::new();
    graph.add_job(
        BuildJob::new(JobId(1), Vec::new(), move |_: &[&[u8]]| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(b"budget".to_vec())
        })
        .with_resources(BuildResources {
            cpu_threads: 1,
            memory_bytes: 10,
            ..BuildResources::UNLIMITED
        }),
    )?;
    let budget = BuildResources {
        cpu_threads: 2,
        memory_bytes: 9,
        ..BuildResources::UNLIMITED
    };
    let error = expect_error(
        EXECUTOR.execute_with_resources(
            &graph,
            &specs_for(&[1]),
            &fixture.store,
            &mut fixture.ddc,
            BuildRevision(0),
            2,
            budget,
            false,
        ),
        "an over-budget resource declaration",
    )?;
    assert!(matches!(
        error,
        BuildExecutionError::Resources(ResourceError::ExceedsBudget {
            job: JobId(1),
            requested: BuildResources {
                memory_bytes: 10,
                ..
            },
            budget: BuildResources {
                memory_bytes: 9,
                ..
            },
        })
    ));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "admission must reject before any processor runs"
    );
    assert!(fixture.store.current_revision()?.is_none());
    assert!(fixture.ddc.is_empty());
    assert!(!fixture
        .store
        .cas()
        .blob_path(ContentHash::digest(b"budget"))
        .exists());
    Ok(())
}

#[test]
fn shuffled_job_insertion_order_produces_identical_bytes() -> Test<()> {
    let mut first = Fixture::new()?;
    let first_nodes = Nodes::new(&[1, 2, 3, 4, 5]);
    let first_graph = diamond_in_order(&first_nodes, &[1, 2, 3, 4, 5])?;
    let specs = specs_for(&[1, 2, 3, 4, 5]);
    let first_result = first.full(&first_graph, &specs, 0)?;

    let mut second = Fixture::new()?;
    let second_nodes = Nodes::new(&[1, 2, 3, 4, 5]);
    let second_graph = diamond_in_order(&second_nodes, &[1, 3, 2, 5, 4])?;
    let second_result = second.full(&second_graph, &specs, 0)?;

    assert_eq!(
        first.store.manifest_bytes(BuildRevision(0))?,
        second.store.manifest_bytes(BuildRevision(0))?
    );
    assert_eq!(
        first_result.published.manifest.canonical_bytes(),
        second_result.published.manifest.canonical_bytes()
    );
    assert_eq!(first_result.artifact_keys, second_result.artifact_keys);
    assert_eq!(cas_tree(&first.store)?, cas_tree(&second.store)?);
    Ok(())
}
