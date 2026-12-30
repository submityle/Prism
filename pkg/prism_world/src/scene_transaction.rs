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
//!    the expected template. A caller that supplies
//!    [`SceneTreeUpdates`] is checked here too: every update must name a
//!    candidate tree ([`SceneTreeStageError::UpdateTreeNotSelected`]) and the
//!    declared slots must fit the [`InPlaceUpdateBudget`]. Nothing is staged
//!    yet.
//! 2. **Stage cells** — sectors are sorted and staged through
//!    [`SceneEcsHost::stage_cell_batch`](crate::SceneEcsHost), optionally
//!    against one replayed persistence snapshot shared by the whole batch.
//! 3. **Stage trees** — every candidate whose request declares a rebuild (and
//!    every candidate with no request at all) is regenerated inside one
//!    `prism_scene` batch built on
//!    [`prism_scene::stage_nested_replacement`], which is additive: the staged
//!    generation is complete and live before any old entity is touched, and
//!    this phase retires nothing. The batch therefore holds one
//!    [`prism_scene::NestedTreeStage`] per candidate plus its own handle to the
//!    previous generation.
//! 4. **Prepare in place** — every candidate whose request is a pure update is
//!    planned through [`prism_scene::entity_update::prepare_scene_tree`], which
//!    resolves every slot, validates every declared layout against the live
//!    archetype and produces type-erased
//!    [`prism_scene::entity_update::ComponentWrite`]s **without touching a
//!    single column**. This is the fallible half of the in-place path and it is
//!    deliberately the last fallible phase: once it returns, nothing the
//!    transaction does can be refused.
//! 5. **Apply in place** — the prepared writes land. The plans were proven
//!    applicable in phase 4 and this phase calls no provider, so the only error
//!    left ([`prism_scene::entity_update::EntityUpdateError::LayoutNotApplied`])
//!    requires a component set to change between phase 4 and phase 5, which a
//!    caller holding `&mut World` cannot do. See "Why the in-place writes are
//!    prepared before publication".
//! 6. **Publish** — cell ownership switches first
//!    ([`SceneEcsHost::publish_staged_cell_batch`](crate::SceneEcsHost)), then
//!    [`StagedTreeBatch::publish`] installs every staged generation into the
//!    ledger (tree map, GUID to tree IDs reverse index) and retires every
//!    previous one, clearing its pending invalidation closure. Once both
//!    publish steps return, the templates reloaded in place stop being pending
//!    too (the ledger's `settle_invalidations`). Neither step can fail.
//!
//! Any failure before phase 6 despawns every staged cell replacement, discards
//! every staged tree generation, abandons every prepared in-place plan,
//! restores every previous tree in candidate order, keeps every pending
//! invalidation and leaves all previous cell ownership tokens authoritative.
//! Because phase 5 cannot fail, the transaction has no failure that leaves a
//! rewritten column behind.
//!
//! ## Why the in-place writes are prepared before publication
//!
//! The two candidate orders were:
//!
//! * **Apply after publication** — cell ownership and staged trees publish
//!   first, then the prepared writes land. This looks simpler, but it puts a
//!   fallible step after the commit point: a layout that changed between
//!   planning and apply would have to either fail (leaving a world that
//!   published and then reported an error) or silently diverge from what the
//!   caller's revision declared. Neither is acceptable for a single, unfailable
//!   commit point.
//! * **Prepare before publication, apply before publication** (chosen) —
//!   every fallible step runs while the world is still untouched, and the only
//!   step that writes columns is one that phase 4 proved cannot be refused. The
//!   publication point stays infallible and the error paths stay zero-change.
//!
//! The cost is a bounded window in which a caller observing the world between
//! phase 5 and phase 6 sees the previous cell generation paired with the *new
//! template values* of a tree that kept its identity. That is a value
//! advancement on the same entities, not a generation mismatch: no entity of
//! the previous tree is freed, and the alternative order would expose the
//! mirrored window (new cells paired with the previous values) while making the
//! commit point fallible. The window is also unobservable in practice: the
//! transaction holds `&mut World` from phase 4 through phase 6 and calls no
//! provider that could re-enter the world.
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
//!
//! A batch that mixes both classes is not atomic in the strictest sense either:
//! phase 3 stages the rebuild generations, phase 5 rewrites the in-place
//! columns, and phase 6 publishes. A failure in phase 5 therefore has to undo
//! columns that were already rewritten — which is why phase 5 is proven
//! infallible rather than made recoverable. Serialising the two classes (one
//! transaction per class) was rejected because it would reintroduce exactly the
//! mixed state this module exists to prevent: a world holding a rebuilt tree
//! beside an in-place tree from a different template revision.

use crate::scene_host::StagedCellBatch;
use crate::{SceneEcsHost, SceneEcsHostError, SceneEcsProvider};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_scene::entity_update::{
    apply_prepared_scene_tree, prepare_scene_tree, CandidateKind, EntityUpdateError,
    EntityUpdateFailure, EntityUpdateReport, PreparedSceneTree, UpdateRequest,
};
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
    /// The update set named a tree the transaction was not asked to reload.
    UpdateTreeNotSelected(SceneTreeKey),
    /// The in-place phase was rejected by its own budget before staging.
    InPlaceBudget(InPlaceBudgetExceeded),
    /// One in-place tree update was refused, so the whole transaction aborted.
    InPlace(InPlaceUpdateFailure),
}

/// Cost bound of the in-place half of a unified reload transaction.
///
/// The in-place phase rewrites one slot per declared candidate slot, so its cost
/// is counted separately from [`NestedSpawnLimits`], which bounds *instances*
/// spawned. Both bounds are checked before the first write of the transaction:
/// exceeding either one is a hard rejection with zero change, never a partial
/// in-place pass. A budget of `unlimited()` accepts every declared request, and
/// the default of [`SceneTreeUpdates::new`] is `unlimited()`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InPlaceUpdateBudget {
    max_trees: usize,
    max_slots: usize,
}

impl Default for InPlaceUpdateBudget {
    fn default() -> Self {
        Self::none()
    }
}

impl InPlaceUpdateBudget {
    /// A budget of at most `max_trees` in-place trees and `max_slots` slots
    /// across all of them.
    #[must_use]
    pub fn new(max_trees: usize, max_slots: usize) -> Self {
        Self {
            max_trees,
            max_slots,
        }
    }

    /// A budget that allows no in-place update at all.
    ///
    /// This is what a transaction without an update set uses: every candidate is
    /// regenerated through the stage/commit path.
    #[must_use]
    pub fn none() -> Self {
        Self::new(0, 0)
    }

    /// The largest number of in-place trees this budget allows.
    #[must_use]
    pub fn max_trees(self) -> usize {
        self.max_trees
    }

    /// The largest number of declared slots this budget allows.
    #[must_use]
    pub fn max_slots(self) -> usize {
        self.max_slots
    }
}

/// One rejected in-place budget check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InPlaceBudgetExceeded {
    /// Budget the transaction was given.
    pub budget: InPlaceUpdateBudget,
    /// In-place trees the update set declared.
    pub trees: usize,
    /// Slots the update set declared across those trees.
    pub slots: usize,
}

/// One failed in-place tree update inside a unified reload transaction.
///
/// Every variant means the refusing tree wrote nothing: the in-place path runs
/// its whole prepare phase — layout checks, migrations, rebuild staging —
/// against `&World` and against additive staging before a single component
/// column is rewritten.
#[derive(Debug, Eq, PartialEq)]
pub enum InPlaceUpdateFailure {
    /// The candidate batch was refused before any write.
    Refused {
        /// Tree the refused candidate belongs to.
        key: SceneTreeKey,
        /// Why the candidate batch was refused.
        cause: EntityUpdateError,
    },
    /// A declared rebuild could not be staged beside the previous generation.
    Rebuild {
        /// Tree whose rebuild could not be staged.
        key: SceneTreeKey,
        /// Reason the staging failed.
        cause: NestedInstantiateError,
    },
    /// The apply phase found a column set the prepare phase had not observed.
    ///
    /// This is the one in-place failure that can happen after a write; it is
    /// unreachable through this API because every mutation between prepare and
    /// apply belongs to the plan itself, and it is reported rather than absorbed.
    Invariant {
        /// Tree whose apply phase hit the invariant.
        key: SceneTreeKey,
        /// Invariant that fired.
        cause: EntityUpdateError,
    },
}

/// In-place update requests plus their budget for one unified reload.
///
/// A tree named here is reloaded **in place** when its request declares no
/// [`CandidateKind::Rebuild`]: its entities survive, no generation is staged and
/// nothing is retired. A tree named here whose request does declare a rebuild —
/// and every candidate not named here — takes the previous stage/commit path and
/// retires its old generation exactly as before. Both classes may appear in the
/// same transaction, and each tree reports which one it took.
#[derive(Default)]
pub struct SceneTreeUpdates {
    requests: BTreeMap<SceneTreeKey, UpdateRequest>,
    budget: InPlaceUpdateBudget,
}

impl SceneTreeUpdates {
    /// An empty update set with the given in-place budget.
    #[must_use]
    pub fn new(budget: InPlaceUpdateBudget) -> Self {
        Self {
            requests: BTreeMap::new(),
            budget,
        }
    }

    /// An empty update set that allows no in-place update.
    #[must_use]
    pub fn without_in_place() -> Self {
        Self::new(InPlaceUpdateBudget::none())
    }

    /// Declares the request of one tree, replacing an earlier one.
    #[must_use]
    pub fn with(mut self, key: SceneTreeKey, request: UpdateRequest) -> Self {
        self.requests.insert(key, request);
        self
    }

    /// Number of trees with a declared request.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Whether no tree has a declared request.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// The in-place budget this set is accounted against.
    #[must_use]
    pub fn budget(&self) -> InPlaceUpdateBudget {
        self.budget
    }

    /// The request declared for `key`, if any.
    #[must_use]
    pub fn get(&self, key: SceneTreeKey) -> Option<&UpdateRequest> {
        self.requests.get(&key)
    }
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

/// How one tree was reloaded by a unified reload transaction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneTreeReloadClass {
    /// Every declared slot kept its layout: values were rewritten in place.
    InPlace,
    /// Every entity survived, but at least one slot changed its layout.
    Migrated,
    /// The previous generation was retired and a new one took its place.
    Rebuilt,
}

impl SceneTreeReloadClass {
    /// Whether every `Entity` of the previous generation survived the reload.
    ///
    /// Only [`Self::Rebuilt`] fails this: it is the one outcome that invalidates
    /// the handles an external subsystem may hold.
    #[must_use]
    pub fn preserves_identity(self) -> bool {
        !matches!(self, Self::Rebuilt)
    }
}

/// What one tree of a unified reload transaction did.
///
/// This is the per-tree witness behind the [`SceneReloadOutcome`] counters: it
/// names the class the tree took and, for the identity-preserving classes, the
/// `Entity` values that survived the reload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeReloadDetail {
    /// Stable key of the tree.
    pub key: SceneTreeKey,
    /// How the tree was reloaded.
    pub class: SceneTreeReloadClass,
    /// Root entity after the reload; unchanged for the identity-preserving
    /// classes.
    pub root: Option<Entity>,
    /// Entities of this tree whose identity survived, in slot order.
    ///
    /// Empty for [`SceneTreeReloadClass::Rebuilt`], where every previous entity
    /// was retired.
    pub preserved: Vec<Entity>,
    /// Instances the tree owns after the reload.
    pub instances: usize,
    /// Slots rewritten without a layout change.
    pub in_place_slots: usize,
    /// Slots whose layout changed.
    pub migrated_slots: usize,
}

impl SceneTreeReloadDetail {
    /// Whether every `Entity` of the previous generation survived.
    #[must_use]
    pub fn preserves_identity(&self) -> bool {
        self.class.preserves_identity()
    }
}

/// What one committed unified reload transaction published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneReloadOutcome {
    /// Sectors whose ownership switched, in commit order.
    pub cells: Vec<SectorId>,
    /// Trees whose **generation** was replaced, in commit order.
    ///
    /// Trees reloaded in place are absent here on purpose: their ownership never
    /// switched, no generation was staged and nothing was retired. They appear in
    /// [`Self::tree_details`] with [`SceneTreeReloadClass::InPlace`] or
    /// [`SceneTreeReloadClass::Migrated`].
    pub trees: Vec<SceneTreeKey>,
    /// Authoritative persistence snapshot the cell batch replayed, if any.
    pub persistence_snapshot: Option<u64>,
    /// Trees reloaded in place with every slot keeping its layout.
    pub in_place: usize,
    /// Trees reloaded with at least one migrated slot, keeping every entity.
    pub migrated: usize,
    /// Trees whose previous generation was retired.
    pub rebuilt: usize,
    /// Per-tree detail, in candidate order.
    pub tree_details: Vec<SceneTreeReloadDetail>,
}

impl SceneReloadOutcome {
    /// The detail of one reloaded tree.
    #[must_use]
    pub fn detail(&self, key: SceneTreeKey) -> Option<&SceneTreeReloadDetail> {
        self.tree_details.iter().find(|detail| detail.key == key)
    }

    /// Every entity whose identity survived this transaction, in candidate
    /// order.
    #[must_use]
    pub fn preserved_entities(&self) -> Vec<Entity> {
        self.tree_details
            .iter()
            .flat_map(|detail| detail.preserved.iter().copied())
            .collect()
    }

    /// Whether the transaction retired no generation at all.
    #[must_use]
    pub fn kept_every_identity(&self) -> bool {
        self.rebuilt == 0
    }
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
    pub fn root(&self, key: SceneTreeKey) -> Option<Entity> {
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

    /// Settles the pending invalidation of templates reloaded outside the tree
    /// batch.
    ///
    /// [`StagedTreeBatch::publish`] clears the templates it regenerated; a tree
    /// reloaded in place was reloaded just as authoritatively, so its template
    /// must stop being pending too — otherwise the same closure would be
    /// replayed forever.
    fn settle_invalidations(&mut self, templates: &[StableGuid]) {
        for template in templates {
            self.pending_invalidations.remove(template);
        }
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
    pub fn staged_root(&self, key: SceneTreeKey) -> Option<Entity> {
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
        self.reload_cells_and_trees_with_updates_atomic(
            sectors,
            trees,
            candidates,
            SceneTreeUpdates::without_in_place(),
            tree_provider,
            limits,
            log,
        )
    }

    /// Reloads cells and nested scene trees as one atomic transaction, reloading
    /// every tree whose request allows it **in place**.
    ///
    /// A candidate named in `updates` whose request declares no
    /// [`CandidateKind::Rebuild`] is reloaded through
    /// [`prism_scene::entity_update::prepare_scene_tree`] /
    /// [`prism_scene::entity_update::apply_prepared_scene_tree`]: every slot
    /// keeps its `Entity` identity, no generation is staged and no previous tree
    /// is retired. Every other candidate — unnamed, or named with a request that
    /// declares a rebuild — takes the previous stage/commit path and retires its
    /// old generation. Both classes may appear in one transaction.
    ///
    /// The phases are, in order:
    ///
    /// 1. **validate** (no side effects): the candidate list, the update set
    ///    (every named key must be a candidate of this transaction) and the
    ///    in-place budget are checked. A budget rejection therefore happens
    ///    before any staging.
    /// 2. **cell staging** (the host's staged cell batch, fallible).
    /// 3. **additive tree staging** for the regenerated candidates, which
    ///    retires nothing (fallible).
    /// 4. **in-place prepare** for every in-place tree, in ascending key order
    ///    (fallible, **zero writes**): layouts are compared, migrations run and
    ///    rebuilds would be staged, but every write is only *recorded*.
    /// 5. **in-place apply**: the prepared writes land. Nothing is published
    ///    yet, and the plan was proven acceptable in phase 4.
    /// 6. **publication**, in a single point: cell ownership first, then the
    ///    tree batch. Neither step can fail.
    ///
    /// Phase order is the whole argument for "a failed transaction changed
    /// nothing": the only fallible in-place step is phase 4, which writes no
    /// column, and phase 5 only runs once *every* tree of the batch has passed
    /// it. A refusal in phase 4 therefore leaves the world bit-identical,
    /// including the columns of trees whose plan had already been prepared.
    ///
    /// # Errors
    ///
    /// Returns [`SceneReloadError::Cell`] when the cell half fails to stage, and
    /// [`SceneReloadError::Tree`] when validation, the in-place budget, tree
    /// staging or an in-place prepare fails. Every case restores all previous
    /// cells, all previous trees and the whole pending invalidation closure.
    pub fn reload_cells_and_trees_with_updates_atomic<T: NestedSceneProvider>(
        &mut self,
        sectors: &[SectorId],
        trees: &mut SceneTreeLedger,
        candidates: &[SceneTreeKey],
        updates: SceneTreeUpdates,
        tree_provider: &T,
        limits: NestedSpawnLimits,
        log: Option<&AppendOnlyLog>,
    ) -> Result<SceneReloadOutcome, SceneReloadError<P::Error>> {
        // Phase 1: validation. No world mutation, no cell staging.
        let ordered = trees
            .validate(self.world(), candidates)
            .map_err(SceneReloadError::Tree)?;
        let SceneTreeUpdates {
            mut requests,
            budget,
        } = updates;
        for &key in requests.keys() {
            if ordered.binary_search(&key).is_err() {
                return Err(SceneReloadError::Tree(
                    SceneTreeStageError::UpdateTreeNotSelected(key),
                ));
            }
        }
        let mut in_place: Vec<(SceneTreeKey, UpdateRequest)> = Vec::new();
        let mut regenerated: Vec<SceneTreeKey> = Vec::new();
        for &key in &ordered {
            match requests.remove(&key) {
                Some(request) if !declares_rebuild(&request) => in_place.push((key, request)),
                _ => regenerated.push(key),
            }
        }
        let declared: usize = in_place
            .iter()
            .map(|(_, request)| declared_slots(request))
            .sum();
        if in_place.len() > budget.max_trees() || declared > budget.max_slots() {
            return Err(SceneReloadError::Tree(SceneTreeStageError::InPlaceBudget(
                InPlaceBudgetExceeded {
                    budget,
                    trees: in_place.len(),
                    slots: declared,
                },
            )));
        }
        let in_place_templates: Vec<StableGuid> = in_place
            .iter()
            .map(|(key, _)| key.template)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let invalidated: Vec<StableGuid> = ordered
            .iter()
            .map(|key| key.template)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        // Phase 2: cell staging.
        let cells: StagedCellBatch = self
            .stage_cell_batch(sectors, log)
            .map_err(SceneReloadError::Cell)?;

        // Phase 3: additive tree staging for the regenerated candidates only.
        let staged_trees = {
            let world = self.world_mut();
            trees.stage_trees(world, &regenerated, &invalidated, tree_provider, limits)
        };
        let staged_trees = match staged_trees {
            Ok(staged) => staged,
            Err(error) => {
                self.discard_staged_cell_batch(cells);
                return Err(SceneReloadError::Tree(error));
            }
        };

        // Phase 4: in-place prepare. Fallible and, by construction, write-free.
        let prepared = {
            let world = self.world_mut();
            prepare_in_place(world, trees, in_place, tree_provider, limits)
        };
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                let world = self.world_mut();
                staged_trees.discard(world, trees);
                self.discard_staged_cell_batch(cells);
                return Err(SceneReloadError::Tree(error));
            }
        };

        // Phase 5: in-place apply. Every rejectable check already passed.
        let reports = {
            let world = self.world_mut();
            apply_in_place(world, trees, prepared)
        };
        let reports = match reports {
            Ok(reports) => reports,
            Err(error) => {
                let world = self.world_mut();
                staged_trees.discard(world, trees);
                self.discard_staged_cell_batch(cells);
                return Err(SceneReloadError::Tree(error));
            }
        };

        // Phase 6: single publication point, cells first, trees second.
        let outcome_cells = cells.sectors();
        let persistence_snapshot = cells.snapshot();
        self.publish_staged_cell_batch(cells);
        let world = self.world_mut();
        let published = staged_trees.publish(world, trees);
        // The tree batch only clears the templates it regenerated; the in-place
        // half reloaded its templates too, so their pending invalidation is
        // settled here instead of being replayed forever.
        trees.settle_invalidations(&in_place_templates);
        Ok(build_outcome(
            outcome_cells,
            published,
            persistence_snapshot,
            &ordered,
            &reports,
            trees,
        ))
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

/// Whether a request declares a rebuild.
///
/// A request that declares one takes the stage/commit path for the whole tree:
/// the in-place path is only chosen when the caller asked for identity
/// preservation everywhere in that tree.
fn declares_rebuild(request: &UpdateRequest) -> bool {
    request
        .candidates()
        .iter()
        .any(|candidate| matches!(candidate.kind(), CandidateKind::Rebuild { .. }))
}

/// Slots a request declares, which is what the in-place budget is charged for.
fn declared_slots(request: &UpdateRequest) -> usize {
    request
        .candidates()
        .iter()
        .map(|candidate| match candidate.kind() {
            CandidateKind::Update { update, .. } => update.len(),
            CandidateKind::Rebuild { .. } => 0,
        })
        .sum()
}

/// Splits an in-place failure into the untouched previous tree and the reported
/// cause.
fn split_in_place_failure(
    key: SceneTreeKey,
    failure: EntityUpdateFailure,
) -> (SceneTreeSpawn, InPlaceUpdateFailure) {
    match failure {
        EntityUpdateFailure::Refused { cause, previous } => {
            (*previous, InPlaceUpdateFailure::Refused { key, cause })
        }
        EntityUpdateFailure::Rebuild { cause, previous } => {
            (*previous, InPlaceUpdateFailure::Rebuild { key, cause })
        }
        EntityUpdateFailure::Invariant { cause, previous } => {
            (*previous, InPlaceUpdateFailure::Invariant { key, cause })
        }
    }
}

/// Hands every prepared-but-abandoned tree back to the ledger, discarding any
/// generation it staged and leaving every live column as it was.
fn discard_prepared(
    world: &mut World,
    ledger: &mut SceneTreeLedger,
    prepared: Vec<(SceneTreeKey, PreparedSceneTree)>,
) {
    for (key, plan) in prepared.into_iter().rev() {
        let previous = plan.discard(world);
        ledger.insert(key, previous);
    }
}

/// Runs the write-free prepare phase of the in-place half.
///
/// Prepares every tree before the caller applies any of them, so a refused
/// candidate cannot leave a sibling tree's columns rewritten. On failure every
/// prepared plan is discarded in reverse order and the previous trees return to
/// the ledger.
fn prepare_in_place<T: NestedSceneProvider>(
    world: &mut World,
    ledger: &mut SceneTreeLedger,
    in_place: Vec<(SceneTreeKey, UpdateRequest)>,
    provider: &T,
    limits: NestedSpawnLimits,
) -> Result<Vec<(SceneTreeKey, PreparedSceneTree)>, SceneTreeStageError> {
    let mut prepared: Vec<(SceneTreeKey, PreparedSceneTree)> = Vec::with_capacity(in_place.len());
    for (key, request) in in_place {
        let Some(previous) = ledger.take(key) else {
            discard_prepared(world, ledger, prepared);
            return Err(SceneTreeStageError::TreeNotRegistered(key));
        };
        match prepare_scene_tree(world, previous, request, provider, limits) {
            Ok(plan) => prepared.push((key, plan)),
            Err(failure) => {
                let (previous, cause) = split_in_place_failure(key, failure);
                ledger.insert(key, previous);
                discard_prepared(world, ledger, prepared);
                return Err(SceneTreeStageError::InPlace(cause));
            }
        }
    }
    Ok(prepared)
}

/// Applies every prepared tree and re-registers it under its own key.
///
/// The plans were proven acceptable by [`prepare_in_place`], so the only error
/// left is the apply-time invariant documented on
/// [`InPlaceUpdateFailure::Invariant`]; when it fires every remaining plan is
/// discarded and the ledger is restored.
fn apply_in_place(
    world: &mut World,
    ledger: &mut SceneTreeLedger,
    prepared: Vec<(SceneTreeKey, PreparedSceneTree)>,
) -> Result<BTreeMap<SceneTreeKey, EntityUpdateReport>, SceneTreeStageError> {
    let mut reports: BTreeMap<SceneTreeKey, EntityUpdateReport> = BTreeMap::new();
    let mut remaining = prepared.into_iter();
    while let Some((key, plan)) = remaining.next() {
        match apply_prepared_scene_tree(world, plan) {
            Ok((tree, report)) => {
                ledger.insert(key, tree);
                reports.insert(key, report);
            }
            Err(failure) => {
                let (previous, cause) = split_in_place_failure(key, failure);
                ledger.insert(key, previous);
                for (rest_key, rest) in remaining.rev() {
                    let previous = rest.discard(world);
                    ledger.insert(rest_key, previous);
                }
                return Err(SceneTreeStageError::InPlace(cause));
            }
        }
    }
    Ok(reports)
}

/// Assembles the outcome from the published keys and the in-place reports.
fn build_outcome(
    cells: Vec<SectorId>,
    published: Vec<SceneTreeKey>,
    persistence_snapshot: Option<u64>,
    ordered: &[SceneTreeKey],
    reports: &BTreeMap<SceneTreeKey, EntityUpdateReport>,
    trees: &SceneTreeLedger,
) -> SceneReloadOutcome {
    let mut in_place = 0usize;
    let mut migrated = 0usize;
    let mut rebuilt = 0usize;
    let mut tree_details: Vec<SceneTreeReloadDetail> = Vec::with_capacity(ordered.len());
    for &key in ordered {
        let instances = trees.get(key).map_or(0, SceneTreeSpawn::instance_count);
        let root = trees.root(key);
        if let Some(report) = reports.get(&key) {
            let class = if report.rebuilt > 0 {
                SceneTreeReloadClass::Rebuilt
            } else if report.migrated > 0 {
                SceneTreeReloadClass::Migrated
            } else {
                SceneTreeReloadClass::InPlace
            };
            let mut preserved: Vec<Entity> = Vec::new();
            for detail in &report.trees {
                for slot in &detail.slots {
                    if !preserved.contains(&slot.entity) {
                        preserved.push(slot.entity);
                    }
                }
            }
            match class {
                SceneTreeReloadClass::InPlace => in_place = in_place.saturating_add(1),
                SceneTreeReloadClass::Migrated => migrated = migrated.saturating_add(1),
                SceneTreeReloadClass::Rebuilt => rebuilt = rebuilt.saturating_add(1),
            }
            tree_details.push(SceneTreeReloadDetail {
                key,
                class,
                root,
                preserved,
                instances,
                in_place_slots: report.in_place_slots,
                migrated_slots: report.migrated_slots,
            });
        } else {
            rebuilt = rebuilt.saturating_add(1);
            tree_details.push(SceneTreeReloadDetail {
                key,
                class: SceneTreeReloadClass::Rebuilt,
                root,
                preserved: Vec::new(),
                instances,
                in_place_slots: 0,
                migrated_slots: 0,
            });
        }
    }
    SceneReloadOutcome {
        cells,
        trees: published,
        persistence_snapshot,
        in_place,
        migrated,
        rebuilt,
        tree_details,
    }
}
