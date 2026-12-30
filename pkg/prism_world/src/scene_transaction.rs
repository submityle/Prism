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
//!    `prism_scene` batch that stages all candidates before retiring any old
//!    tree and returns every previous tree live if any candidate fails.
//! 4. **Commit** — the tree ledger switches ownership (tree map, GUID to tree
//!    IDs reverse index, pending invalidation closure) and then cell ownership
//!    switches in one registry update. Commit cannot fail.
//!
//! Any failure before phase 4 despawns every staged cell replacement, restores
//! every previous tree in candidate order, keeps every pending invalidation and
//! leaves all previous cell ownership tokens authoritative.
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
//! `prism_scene` exposes no stage-without-retire tree primitive, so the tree
//! batch retires previous trees at the end of phase 3 while cells are staged but
//! not yet published. Only an ECS despawn hook that re-enters the world could
//! observe that window; it cannot be observed through this host because the
//! world is exclusively borrowed for the whole transaction. See
//! `pkg/prism_world/docs/scene_unified_reload_transaction_zh.md` for the
//! alternative (a stage-only tree primitive in `prism_scene`) and the tradeoff.

use crate::scene_host::StagedCellBatch;
use crate::{SceneEcsHost, SceneEcsHostError, SceneEcsProvider};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::world::World;
use prism_scene::{
    reload_invalidated_nested_trees, NestedInstantiateError, NestedSceneProvider,
    NestedSpawnLimits, SceneInstance, SceneTreeSpawn,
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
/// reverse index and the pending invalidation closure, mirroring the batch
/// semantics of [`prism_scene::reload_invalidated_nested_trees`] but keyed by a
/// stable identity so the transaction can order candidates deterministically.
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

    /// Regenerates every candidate tree inside one atomic tree batch.
    ///
    /// `ordered` must be the validated order returned by [`Self::validate`].
    /// Candidates leave the ledger while they are regenerated (the tree handles
    /// are moved into `prism_scene`); on failure the returned previous trees are
    /// re-registered under their original keys, so the ledger and the world stay
    /// exactly as they were.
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
                replacements: Vec::new(),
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
        let trees: Vec<SceneTreeSpawn> = taken.into_iter().map(|(_, tree)| tree).collect();
        match reload_invalidated_nested_trees(world, trees, invalidated, provider, limits) {
            Ok(replacements) => {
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
                    replacements,
                    cleared,
                })
            }
            Err(error) => {
                for (key, tree) in keys.iter().zip(error.trees) {
                    self.insert(*key, tree);
                }
                Err(SceneTreeStageError::Candidate(SceneTreeReloadFailure {
                    cause: error.cause,
                    candidates: keys,
                }))
            }
        }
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
/// The batch switches ownership of every staged tree at one commit point. It
/// must be committed through [`Self::commit`]; dropping it would drop the new
/// tree ownership tokens, which the transaction never does.
#[must_use]
pub struct StagedTreeBatch {
    keys: Vec<SceneTreeKey>,
    replacements: Vec<SceneTreeSpawn>,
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

    /// Returns every staged tree key in commit order.
    #[must_use]
    pub fn keys(&self) -> &[SceneTreeKey] {
        &self.keys
    }

    /// Publishes every staged tree and clears its invalidation closure.
    ///
    /// Ownership maps, the reverse index and the pending invalidation closure
    /// switch together; the call cannot fail.
    pub fn commit(self, ledger: &mut SceneTreeLedger) {
        for (key, tree) in self.keys.into_iter().zip(self.replacements) {
            ledger.insert(key, tree);
        }
        for template in self.cleared {
            ledger.pending_invalidations.remove(&template);
        }
    }
}

impl<'world, P: SceneEcsProvider> SceneEcsHost<'world, P> {
    /// Reloads world cells and nested scene trees as one atomic transaction.
    ///
    /// Phases, in order: validate the tree candidates, stage the cell batch
    /// against one optional persistence snapshot, regenerate the tree candidates
    /// inside one tree batch, then publish tree ownership followed by cell
    /// ownership. Any failure before the publish phase restores every previous
    /// tree, despawns every staged cell replacement, keeps every pending
    /// invalidation and leaves every previous cell authoritative.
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
        staged_trees.commit(trees);
        self.publish_staged_cell_batch(cells);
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
