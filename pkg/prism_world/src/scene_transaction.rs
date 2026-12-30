//! Unified atomic reload transaction across world cells and nested scene trees.
//!
//! [`SceneEcsHost::reload_cells_atomic`](crate::SceneEcsHost::reload_cells_atomic)
//! owns only world cells and
//! [`prism_scene::reload_invalidated_nested_trees`] owns only dependent scene
//! trees. A template change usually invalidates both halves at once, and until
//! this module existed the two batches could commit independently: a cell batch
//! could publish while the tree batch still failed, leaving one generation of
//! cells paired with the previous generation of trees.
//!
//! The transaction defined here runs both halves in one critical section and
//! publishes them at one commit point:
//!
//! 1. **Validate** — the nested tree candidate list is sorted into one stable
//!    order and every candidate must be registered with a live root anchor of
//!    the expected template. Nothing is staged yet.
//! 2. **Stage cells** — sectors are sorted and staged through
//!    [`SceneEcsHost::stage_cell_batch`](crate::SceneEcsHost), optionally
//!    against one replayed persistence snapshot shared by the whole batch.
//! 3. **Stage trees** — every candidate tree is regenerated inside one
//!    `prism_scene` batch built on
//!    [`prism_scene::stage_nested_replacement`], which is additive: the staged
//!    generation is complete and live before any old entity is touched, and
//!    this phase retires nothing. The batch therefore holds one
//!    [`prism_scene::NestedTreeStage`] per candidate plus its own handle to the
//!    previous generation.
//! 4. **Publish** — cell ownership switches first
//!    ([`SceneEcsHost::publish_staged_cell_batch`](crate::SceneEcsHost)), then
//!    [`StagedTreeBatch::publish`] installs every staged generation into the
//!    ledger (tree map, GUID to tree IDs reverse index) and retires every
//!    previous one, clearing its pending invalidation closure. Neither step can
//!    fail.
//!
//! Any failure before phase 4 despawns every staged cell replacement, restores
//! every previous tree in candidate order, keeps every pending invalidation and
//! leaves all previous cell ownership tokens authoritative.
//!
//! ## Why cell ownership publishes before the old trees retire
//!
//! Phase 4 orders the two swaps as "new cells, then retire old trees", so the
//! only observable intermediate state is *new cells + previous trees*, and the
//! previous trees are still complete and still resolvable. Retiring the trees
//! first would produce the opposite state — *previous cells + dead trees* — in
//! which the entities every previous cell still names have already been freed.
//! The asymmetry is deliberate: freeing an entity is the one irreversible step,
//! so it runs last, after the ownership that could still name it has been
//! replaced.
//!
//! Cells and trees each swap atomically, but they swap one after the other, so a
//! `NestedSceneProvider::replay_instance_overrides` callback (the production
//! equivalent of a despawn hook that re-enters the world) observes both
//! transitions in that order and never an empty one: during phase 3 and during
//! the cell swap every previous tree is alive and every staged tree is alive
//! beside it.
//!
//! ## Ordering and determinism
//!
//! Cells commit in ascending [`SectorId`] order and trees commit in ascending
//! [`SceneTreeKey`] order (`StableGuid` then ledger id). No `HashMap` iteration
//! or caller order can influence either the commit order or the failure point:
//! a batch replayed twice from the same input fails at the same candidate and
//! commits the same sequence.
//!
//! ## Known boundary
//!
//! `NestedTreeStage::commit` fuses "install the staged generation" with "retire
//! the previous generation", and it is the only public call that hands over a
//! staged [`prism_scene::SceneTreeSpawn`]. [`StagedTreeBatch::publish`] therefore
//! cannot split the tree half into two separately observable steps the way the
//! cell half is split: it publishes the tree batch tree by tree, and for each
//! tree the staged generation is already live before that tree's previous
//! generation dies. A despawn hook still observes one previous generation
//! progressing to death, which is the same exposure as any single-generation
//! teardown — never a world with no resolvable generation. See
//! `pkg/prism_world/docs/scene_unified_reload_transaction_zh.md` §6 for the
//! remaining boundary.

use crate::scene_host::StagedCellBatch;
use crate::{SceneEcsHost, SceneEcsHostError, SceneEcsProvider};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::world::World;
use prism_scene::{
    stage_nested_replacement, NestedInstantiateError, NestedSceneProvider, NestedSpawnLimits,
    NestedTreeStage, SceneInstance, SceneTreeSpawn,
};
use prism_world_persist::AppendOnlyLog;
use prism_world_stream::SectorId;

/// Stable identity of one live nested scene tree inside a [`SceneTreeLedger`].
///
/// The key is the tree's template identity plus a ledger-assigned id, so several
/// instances of the same template stay distinguishable. Ordering is derived, so
/// a candidate list sorts into one deterministic reload order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SceneTreeKey {
    /// Template identity the tree was spawned from.
    pub template: StableGuid,
    /// Ledger-assigned tree id, unique within one ledger.
    pub id: u64,
}

impl SceneTreeKey {
    /// Builds a key from a template identity and ledger id.
    #[must_use]
    pub fn new(template: StableGuid, id: u64) -> Self {
        Self { template, id }
    }

    /// Returns the template identity of this tree.
    #[must_use]
    pub fn template(self) -> StableGuid {
        self.template
    }

    /// Returns the ledger-assigned tree id.
    #[must_use]
    pub fn id(self) -> u64 {
        self.id
    }
}

/// Failure of the nested-tree half of a unified scene reload transaction.
#[derive(Debug, Eq, PartialEq)]
pub enum SceneTreeStageError {
    /// A candidate key is not registered in the ledger.
    TreeNotRegistered(SceneTreeKey),
    /// The candidate list named the same tree more than once.
    DuplicateTree(SceneTreeKey),
    /// A registered tree no longer has a live root scene anchor.
    TreeAnchorMissing(SceneTreeKey),
    /// A registered tree's live root instance belongs to another template.
    TreeTemplateMismatch {
        /// Candidate key that failed validation.
        key: SceneTreeKey,
        /// Template identity found on the live root instance.
        live: StableGuid,
    },
    /// A candidate tree could not be regenerated.
    Candidate(SceneTreeReloadFailure),
}

/// One failed nested-tree candidate batch.
///
/// `prism_scene` reports only the cause of the first failing candidate in the
/// order it was given, so the transaction keeps that order to make the failure
/// point reproducible.
#[derive(Debug, Eq, PartialEq)]
pub struct SceneTreeReloadFailure {
    /// Reason the candidate generation was rejected.
    pub cause: NestedInstantiateError,
    /// Candidate order the batch attempted, in commit order.
    pub candidates: Vec<SceneTreeKey>,
}

/// Failure of a unified scene reload transaction.
///
/// Every variant means nothing was published: previous cells, previous trees and
/// the pending invalidation closure are exactly as they were before the call.
#[derive(Debug, Eq, PartialEq)]
pub enum SceneReloadError<E> {
    /// The cell half failed to stage.
    Cell(SceneEcsHostError<E>),
    /// The nested-tree half failed to validate or stage.
    Tree(SceneTreeStageError),
}

/// What one committed unified reload transaction published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneReloadOutcome {
    /// Sectors whose ownership switched, in commit order.
    pub cells: Vec<SectorId>,
    /// Trees whose ownership switched, in commit order.
    pub trees: Vec<SceneTreeKey>,
    /// Authoritative persistence snapshot the cell batch replayed, if any.
    pub persistence_snapshot: Option<u64>,
}

/// Tree-side participant of a unified reload transaction.
///
/// The ledger owns live nested trees together with the `GUID -> tree IDs`
/// reverse index and the pending invalidation closure. Staging delegates to the
/// stage-only primitives ([`prism_scene::stage_nested_replacement`]) and keeps
/// the resulting [`prism_scene::NestedTreeStage`] handles in a
/// [`StagedTreeBatch`], so a stage never retires a previous tree: retirement is
/// deferred to the publication step. Candidates are keyed by a stable identity so
/// the transaction can order them deterministically.
///
/// The ledger never iterates a hash container: trees and reverse-index ids live
/// in [`BTreeMap`]/[`BTreeSet`], so registration order only decides ids.
#[derive(Default)]
pub struct SceneTreeLedger {
    trees: BTreeMap<SceneTreeKey, SceneTreeSpawn>,
    by_template: BTreeMap<StableGuid, BTreeSet<u64>>,
    pending_invalidations: BTreeSet<StableGuid>,
    next_id: u64,
}

impl SceneTreeLedger {
    /// Creates an empty ledger whose first registered tree gets id `0`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of live trees owned by the ledger.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    /// Returns `true` when the ledger owns no tree.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// Returns the id the next registered tree will receive.
    #[must_use]
    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Takes ownership of one freshly spawned tree and returns its stable key.
    #[must_use]
    pub fn register(&mut self, template: StableGuid, tree: SceneTreeSpawn) -> SceneTreeKey {
        let key = SceneTreeKey::new(template, self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        self.insert(key, tree);
        key
    }

    /// Borrows the tree registered under `key`.
    #[must_use]
    pub fn get(&self, key: SceneTreeKey) -> Option<&SceneTreeSpawn> {
        self.trees.get(&key)
    }

    /// Returns the live root entity of one registered tree.
    #[must_use]
    pub fn root(&self, key: SceneTreeKey) -> Option<prism_ecs::entity::Entity> {
        self.trees.get(&key).and_then(|tree| tree.root.root)
    }

    /// Returns every live tree key, in ascending [`SceneTreeKey`] order.
    #[must_use]
    pub fn keys(&self) -> Vec<SceneTreeKey> {
        self.trees.keys().copied().collect()
    }

    /// Returns the tree ids registered for one template, in ascending id order.
    #[must_use]
    pub fn ids_for(&self, template: StableGuid) -> Vec<u64> {
        self.by_template
            .get(&template)
            .map(|ids| ids.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Releases one tree from the ledger without touching the world.
    ///
    /// The caller becomes responsible for the returned ownership token.
    pub fn unregister(&mut self, key: SceneTreeKey) -> Option<SceneTreeSpawn> {
        self.take(key)
    }

    /// Despawns one registered tree and forgets it. Returns `0` if unknown.
    pub fn despawn(&mut self, world: &mut World, key: SceneTreeKey) -> usize {
        self.take(key).map_or(0, |tree| tree.despawn_tree(world))
    }

    /// Records a template invalidation closure as pending.
    ///
    /// Returns how many templates were newly added. Duplicates collapse, so the
    /// closure keeps no caller-order information.
    pub fn admit_invalidations(&mut self, invalidated: &[StableGuid]) -> usize {
        let before = self.pending_invalidations.len();
        for &guid in invalidated {
            self.pending_invalidations.insert(guid);
        }
        self.pending_invalidations.len() - before
    }

    /// Returns the pending invalidation closure in ascending identity order.
    #[must_use]
    pub fn pending_invalidations(&self) -> Vec<StableGuid> {
        self.pending_invalidations.iter().copied().collect()
    }

    /// Returns every registered tree whose template is invalidated, sorted.
    ///
    /// The reverse index is iterated in identity order and each id set in id
    /// order, so the result is ascending [`SceneTreeKey`] order regardless of
    /// registration order.
    #[must_use]
    pub fn candidates(&self) -> Vec<SceneTreeKey> {
        self.candidates_in(&self.pending_invalidations)
    }

    /// Returns every registered tree of an explicit invalidation closure.
    #[must_use]
    pub fn candidates_for(&self, invalidated: &[StableGuid]) -> Vec<SceneTreeKey> {
        let set: BTreeSet<_> = invalidated.iter().copied().collect();
        self.candidates_in(&set)
    }

    fn candidates_in(&self, invalidated: &BTreeSet<StableGuid>) -> Vec<SceneTreeKey> {
        let mut keys = Vec::new();
        for guid in invalidated {
            if let Some(ids) = self.by_template.get(guid) {
                for &id in ids {
                    keys.push(SceneTreeKey::new(*guid, id));
                }
            }
        }
        keys
    }

    /// Sorts and validates a candidate list without touching the world.
    ///
    /// Returns the candidate list in commit order. Duplicate candidates, unknown
    /// keys, dead root anchors and root anchors of another template are rejected
    /// before any staging work happens.
    pub fn validate(
        &self,
        world: &World,
        candidates: &[SceneTreeKey],
    ) -> Result<Vec<SceneTreeKey>, SceneTreeStageError> {
        let mut ordered = candidates.to_vec();
        ordered.sort_unstable();
        if let Some(duplicate) = ordered.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(SceneTreeStageError::DuplicateTree(duplicate[0]));
        }
        for &key in &ordered {
            let Some(tree) = self.trees.get(&key) else {
                return Err(SceneTreeStageError::TreeNotRegistered(key));
            };
            let Some(root) = tree.root.root else {
                return Err(SceneTreeStageError::TreeAnchorMissing(key));
            };
            if !world.entities().contains(root) {
                return Err(SceneTreeStageError::TreeAnchorMissing(key));
            }
            let Some(instance) = world.get::<SceneInstance>(root) else {
                return Err(SceneTreeStageError::TreeAnchorMissing(key));
            };
            if instance.template != key.template {
                return Err(SceneTreeStageError::TreeTemplateMismatch {
                    key,
                    live: instance.template,
                });
            }
        }
        Ok(ordered)
    }

    /// Regenerates every candidate tree beside its previous generation.
    ///
    /// `ordered` must be the validated order returned by [`Self::validate`].
    /// Candidates leave the ledger while they are regenerated (the previous tree
    /// handles are moved into the returned batch) and **no previous tree is
    /// retired**: every staged generation is built additively through
    /// [`prism_scene::stage_nested_replacement`], so the old generation stays
    /// live and resolvable for the whole call, including inside provider
    /// callbacks that re-enter the world.
    ///
    /// Retirement happens only in [`StagedTreeBatch::publish`], which the caller
    /// runs after the cell half has published its ownership. On failure this
    /// method discards every completed stage, re-registers every previous tree
    /// under its original key and leaves the world exactly as it was.
    ///
    /// The batch keeps its own handle to each previous generation, so a later
    /// [`StagedTreeBatch::discard`] can hand the ledger back without needing the
    /// stage to return anything: `NestedTreeStage::discard` drops its private
    /// clone of that handle, while the entities stay alive.
    pub(crate) fn stage_trees<T: NestedSceneProvider>(
        &mut self,
        world: &mut World,
        ordered: &[SceneTreeKey],
        invalidated: &[StableGuid],
        provider: &T,
        limits: NestedSpawnLimits,
    ) -> Result<StagedTreeBatch, SceneTreeStageError> {
        if ordered.is_empty() {
            return Ok(StagedTreeBatch {
                keys: Vec::new(),
                previous: Vec::new(),
                stages: Vec::new(),
                cleared: Vec::new(),
            });
        }
        let mut taken = Vec::with_capacity(ordered.len());
        for &key in ordered {
            let Some(tree) = self.take(key) else {
                for (key, tree) in taken.drain(..).rev() {
                    self.insert(key, tree);
                }
                return Err(SceneTreeStageError::TreeNotRegistered(key));
            };
            taken.push((key, tree));
        }
        let keys: Vec<SceneTreeKey> = taken.iter().map(|(key, _)| *key).collect();
        let previous: Vec<SceneTreeSpawn> = taken.into_iter().map(|(_, tree)| tree).collect();
        let mut stages: Vec<NestedTreeStage> = Vec::with_capacity(previous.len());
        let mut staged_instances = 0usize;
        let mut failure: Option<NestedInstantiateError> = None;
        for (&key, tree) in keys.iter().zip(previous.iter()) {
            let Some(template) = provider.template(key.template) else {
                failure = Some(NestedInstantiateError::MissingTemplate(key.template));
                break;
            };
            let plan = match provider.typed_plan(key.template) {
                Ok(plan) => plan,
                Err(cause) => {
                    failure = Some(NestedInstantiateError::Provider(cause));
                    break;
                }
            };
            // The batch-wide instance budget is shared by every candidate, so a
            // later tree cannot stage more instances than the earlier ones left.
            let remaining = limits.max_instances.saturating_sub(staged_instances);
            let tree_limits = NestedSpawnLimits {
                max_depth: limits.max_depth,
                max_instances: remaining,
            };
            match stage_nested_replacement(world, tree, template, plan, provider, tree_limits) {
                Ok(stage) => {
                    staged_instances = staged_instances.saturating_add(stage.instance_count());
                    stages.push(stage);
                }
                Err(cause) => {
                    failure = Some(cause);
                    break;
                }
            }
        }
        if let Some(cause) = failure {
            for stage in stages.into_iter().rev() {
                stage.discard(world);
            }
            for (key, tree) in keys.into_iter().zip(previous) {
                self.insert(key, tree);
            }
            return Err(SceneTreeStageError::Candidate(SceneTreeReloadFailure {
                cause,
                candidates: ordered.to_vec(),
            }));
        }
        let invalidated: BTreeSet<_> = invalidated.iter().copied().collect();
        let cleared: Vec<StableGuid> = keys
            .iter()
            .map(|key| key.template)
            .filter(|template| invalidated.contains(template))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(StagedTreeBatch {
            keys,
            previous,
            stages,
            cleared,
        })
    }

    fn take(&mut self, key: SceneTreeKey) -> Option<SceneTreeSpawn> {
        let tree = self.trees.remove(&key)?;
        if let Some(ids) = self.by_template.get_mut(&key.template) {
            ids.remove(&key.id);
            if ids.is_empty() {
                self.by_template.remove(&key.template);
            }
        }
        Some(tree)
    }

    fn insert(&mut self, key: SceneTreeKey, tree: SceneTreeSpawn) {
        self.by_template
            .entry(key.template)
            .or_default()
            .insert(key.id);
        self.trees.insert(key, tree);
    }
}

impl core::fmt::Debug for SceneTreeLedger {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("SceneTreeLedger")
            .field("len", &self.trees.len())
            .field("next_id", &self.next_id)
            .field("pending_invalidations", &self.pending_invalidations)
            .finish_non_exhaustive()
    }
}

/// Tree-side staging result of one unified reload transaction.
///
/// The batch owns two generations at once: one live [`NestedTreeStage`] per
/// staged tree, and the previous tree it would retire. No previous tree has been
/// touched, so both generations are resolvable right up to [`Self::publish`].
/// Every stage must be consumed exactly once, so dropping the batch leaks the
/// staged instances; the transaction always calls [`Self::publish`] or
/// [`Self::discard`].
#[must_use = "a staged tree batch must be published or discarded; dropping it leaks every staged generation"]
pub struct StagedTreeBatch {
    keys: Vec<SceneTreeKey>,
    previous: Vec<SceneTreeSpawn>,
    stages: Vec<NestedTreeStage>,
    cleared: Vec<StableGuid>,
}

impl StagedTreeBatch {
    /// Returns the number of staged trees.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` when no tree was staged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns every staged tree key, in publication order.
    #[must_use]
    pub fn keys(&self) -> &[SceneTreeKey] {
        &self.keys
    }

    /// Returns the live root entity the staged generation of `key` already has,
    /// or `None` if the key is not staged.
    ///
    /// The staged root is live before publication: this is what makes the
    /// additive window harmless, and it lets a caller assert that the staged
    /// generation exists beside the previous one.
    #[must_use]
    pub fn staged_root(&self, key: SceneTreeKey) -> Option<prism_ecs::entity::Entity> {
        let index = self.keys.iter().position(|staged| *staged == key)?;
        self.stages
            .get(index)
            .and_then(NestedTreeStage::staged_root)
    }

    /// Publishes this tree batch and retires the generation it replaces.
    ///
    /// This is the tree half's publication point, and the caller must run it
    /// **after** the cell half published its ownership: see the module
    /// documentation for why "new cells, then retire old trees" is the only
    /// ordering whose observable intermediate state keeps every previous tree
    /// resolvable.
    ///
    /// The call cannot fail. Trees publish in ascending [`SceneTreeKey`] order;
    /// for each one `NestedTreeStage::commit` installs the staged generation and
    /// then despawns the previous one, so no tree ever has zero generations.
    /// `prism_scene` fuses those two steps — `commit` is the only call that hands
    /// over a staged [`SceneTreeSpawn`] — which is why the tree half cannot be
    /// split into two separately observable swaps the way the cell half is.
    ///
    /// The pending invalidation closure is cleared last, once every tree of the
    /// batch is authoritative.
    pub fn publish(self, world: &mut World, ledger: &mut SceneTreeLedger) -> Vec<SceneTreeKey> {
        let Self {
            keys,
            previous,
            stages,
            cleared,
        } = self;
        // The batch's own handle to each previous generation is only a token; the
        // stage holds an equivalent clone and despawns those entities on commit,
        // so this handle is stale from then on and must be dropped, not despawned.
        drop(previous);
        for (key, stage) in keys.iter().copied().zip(stages) {
            let staged = stage.commit(world);
            ledger.insert(key, staged);
        }
        for template in cleared {
            ledger.pending_invalidations.remove(&template);
        }
        keys
    }

    /// Destroys every staged generation and returns the previous ones to the
    /// ledger, leaving the world exactly as it was before staging.
    ///
    /// `NestedTreeStage::discard` is called for each stage in reverse order, so
    /// no staged entity survives and `abandoned_nested_stage_leaks()` does not
    /// grow. Every previous tree is re-registered under its original key and
    /// every pending invalidation is left pending.
    ///
    /// Returns the number of despawned staged entities.
    pub fn discard(self, world: &mut World, ledger: &mut SceneTreeLedger) -> usize {
        let Self {
            keys,
            previous,
            stages,
            cleared: _,
        } = self;
        let mut despawned = 0usize;
        for stage in stages.into_iter().rev() {
            despawned = despawned.saturating_add(stage.discard(world));
        }
        for (key, tree) in keys.into_iter().zip(previous) {
            ledger.insert(key, tree);
        }
        despawned
    }
}

impl<'world, P: SceneEcsProvider> SceneEcsHost<'world, P> {
    /// Reloads world cells and nested scene trees as one atomic transaction.
    ///
    /// Phases, in order: validate the tree candidates, stage the cell batch
    /// against one optional persistence snapshot, stage every tree candidate
    /// additively beside its previous generation, then publish cell ownership
    /// followed by the tree batch. Any failure before the publish phase restores
    /// every previous tree, despawns every staged cell replacement and every
    /// staged tree, keeps every pending invalidation and leaves every previous
    /// cell authoritative.
    ///
    /// The publish phase is ordered "cells first, trees second" on purpose: cell
    /// ownership switches while every previous tree is still alive, and the old
    /// trees retire only after the ownership that could still name them has been
    /// replaced. See the module documentation for the full argument.
    ///
    /// `candidates` is already the intersection of the invalidated template
    /// closure and the registered trees, so the transaction derives the
    /// invalidation closure from it: passing a candidate is the request to
    /// regenerate it. Candidates are sorted by stable key, so caller order never
    /// influences the commit order or the failure point.
    ///
    /// # Errors
    ///
    /// Returns [`SceneReloadError::Cell`] when the cell half fails to stage and
    /// [`SceneReloadError::Tree`] when the tree half fails to validate or stage.
    /// Both cases leave every published token untouched.
    pub fn reload_cells_and_trees_atomic<T: NestedSceneProvider>(
        &mut self,
        sectors: &[SectorId],
        trees: &mut SceneTreeLedger,
        candidates: &[SceneTreeKey],
        tree_provider: &T,
        limits: NestedSpawnLimits,
        log: Option<&AppendOnlyLog>,
    ) -> Result<SceneReloadOutcome, SceneReloadError<P::Error>> {
        let ordered = trees
            .validate(self.world(), candidates)
            .map_err(SceneReloadError::Tree)?;
        let invalidated: Vec<StableGuid> = ordered
            .iter()
            .map(|key| key.template)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let cells: StagedCellBatch = self
            .stage_cell_batch(sectors, log)
            .map_err(SceneReloadError::Cell)?;
        let staged_trees = {
            let world = self.world_mut();
            trees.stage_trees(world, &ordered, &invalidated, tree_provider, limits)
        };
        let staged_trees = match staged_trees {
            Ok(staged) => staged,
            Err(error) => {
                self.discard_staged_cell_batch(cells);
                return Err(SceneReloadError::Tree(error));
            }
        };
        let outcome = SceneReloadOutcome {
            cells: cells.sectors(),
            trees: ordered,
            persistence_snapshot: cells.snapshot(),
        };
        // Cell ownership publishes first: the only observable intermediate state
        // is then "new cells + previous trees", and the previous trees are still
        // complete and still resolvable. Retiring the trees first would instead
        // expose "previous cells + dead trees", where published cell ownership
        // still names entities that were already freed. Freeing an entity is the
        // one irreversible step, so it runs last.
        self.publish_staged_cell_batch(cells);
        let world = self.world_mut();
        staged_trees.publish(world, trees);
        Ok(outcome)
    }

    /// Reloads every pending invalidated tree together with a cell batch.
    ///
    /// Convenience wrapper over [`Self::reload_cells_and_trees_atomic`] that
    /// derives the candidate list from
    /// [`SceneTreeLedger::pending_invalidations`], so only trees whose template
    /// is actually invalidated are regenerated.
    ///
    /// # Errors
    ///
    /// See [`Self::reload_cells_and_trees_atomic`].
    pub fn reload_pending_cells_and_trees_atomic<T: NestedSceneProvider>(
        &mut self,
        sectors: &[SectorId],
        trees: &mut SceneTreeLedger,
        tree_provider: &T,
        limits: NestedSpawnLimits,
        log: Option<&AppendOnlyLog>,
    ) -> Result<SceneReloadOutcome, SceneReloadError<P::Error>> {
        let pending = trees.pending_invalidations();
        let candidates = trees.candidates_for(&pending);
        self.reload_cells_and_trees_atomic(sectors, trees, &candidates, tree_provider, limits, log)
    }
}
