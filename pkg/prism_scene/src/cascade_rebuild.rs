//! Cascade rebuild: one nested template change, one deterministic transaction.
//!
//! A live tree that nests a template transitively *depends* on it: changing the
//! nested descriptor invalidates every instance above it, not only the tree
//! whose root is that template. [`plan_cascade_rebuild`] computes that dependent
//! set from the live [`SceneInstance`] anchors and the descriptor graph, assigns
//! each affected tree a **dependency depth** (how many nesting hops separate its
//! root from the changed template) and sorts the batch by
//! `(dependency_depth, key)`.
//!
//! The order is total and content-derived:
//!
//! - dependency depth ascending, because a leaf-most rewrite is a pure function
//!   of the descriptor graph and must be settled before its parents are rebuilt;
//! - [`CascadeKey`] = `(root template, caller ordinal)` ascending inside one
//!   depth, so equal-depth trees never depend on iteration order, hash seeds or
//!   address identity.
//!
//! # One transaction
//!
//! Nothing here adds a world write primitive. Staging and the single retirement
//! point stay in [`nested_runtime`](crate::nested_runtime): every affected tree
//! is staged through a [`NestedTreeStage`] (purely additive — no old entity is
//! touched), and only after the **last** candidate is staged does the batch
//! commit, in plan order. A failure therefore has exactly two shapes, and both
//! leave the world unchanged:
//!
//! - [`CascadeCause::Budget`] / [`CascadeCause::Rejected`] /
//!   [`CascadeCause::StalePlan`] — detected before the first stage: zero writes.
//! - [`CascadeCause::Aborted`] — a stage failed after at least one sibling was
//!   already staged; every completed candidate is discarded in reverse order and
//!   every old tree is still live.
//!
//! [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
//! stays flat across both paths because each staged candidate is consumed by
//! either `commit` or `discard`.
//!
//! # Variants
//!
//! A rebuild preserves the instance state that is still *meaningful* for the new
//! descriptor: the persistent id and the residency tier always carry, and the
//! editor's [`OverrideSet`] carries when it validates against the new plan
//! ([`OverrideSet::validate_for_plan`]). When it does not — the local it targets
//! no longer exists — the instance is explicitly degraded to a freshly built
//! variant: the whole set is dropped and the loss is counted
//! ([`VariantDisposition::Dropped`]). The set is dropped whole rather than
//! filtered because an override set is authored against one plan; silently
//! keeping a subset would change the authoring semantics, and the caller (e.g.
//! [`edit_history`](crate::edit_history)) still holds the originals.
//!
//! Identity is not preserved across a rebuild — a rebuild is a respawn — but it
//! is *reported*: every [`CascadeInstanceDetail`] carries the retired
//! `previous` entity and its `rebuilt` replacement, which is what an editor
//! needs to remap its own handles.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::instance::SceneInstance;
use crate::instantiate::{
    despawn_instance, spawn_typed_plan, would_create_child_cycle, SceneSpawn, TypedSpawnPlan,
};
use crate::nested_cascade::{NestedResolver, ResolvedTemplate};
use crate::nested_runtime::{
    clone_tree_handle, NestedInstantiateError, NestedSceneProvider, NestedSpawnLimits,
    NestedTreeStage, SceneTreeChild, SceneTreeSpawn,
};
use crate::residency::ResidencyTier;
use prism_asset::StableGuid;
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

/// Cascade-wide fail-closed bounds, checked before the first stage.
///
/// The four scopes are independent, and each one answers a different question:
/// is the invalidation closure too deep to reason about ([`depth`]), does it
/// touch too many trees ([`trees`]), does it respawn too many instances
/// ([`instances`]), does it cost too much materialization work ([`work`])?
///
/// [`depth`]: CascadeBudgetScope::Depth
/// [`trees`]: CascadeBudgetScope::Trees
/// [`instances`]: CascadeBudgetScope::Instances
/// [`work`]: CascadeBudgetScope::Work
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CascadeBudget {
    /// Largest dependency depth the cascade may span (`0` = only trees whose
    /// own root is the changed template).
    pub max_depth: usize,
    /// Largest number of affected trees.
    pub max_trees: usize,
    /// Largest number of rebuilt instances, summed over the closure.
    pub max_instances: usize,
    /// Largest work amount, see [`CascadeCost::work`].
    pub max_work: usize,
}

impl CascadeBudget {
    /// Builds a budget from the four limits.
    #[must_use]
    pub const fn new(
        max_depth: usize,
        max_trees: usize,
        max_instances: usize,
        max_work: usize,
    ) -> Self {
        Self {
            max_depth,
            max_trees,
            max_instances,
            max_work,
        }
    }
}

impl Default for CascadeBudget {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_trees: 256,
            max_instances: 4096,
            max_work: 65536,
        }
    }
}

/// One of the four cascade bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CascadeBudgetScope {
    /// Dependency depth of the invalidation closure.
    Depth,
    /// Number of affected live trees.
    Trees,
    /// Number of rebuilt instances.
    Instances,
    /// Materialization work.
    Work,
}

impl CascadeBudgetScope {
    /// The budget limit for this scope.
    #[must_use]
    pub const fn limit(self, budget: CascadeBudget) -> usize {
        match self {
            Self::Depth => budget.max_depth,
            Self::Trees => budget.max_trees,
            Self::Instances => budget.max_instances,
            Self::Work => budget.max_work,
        }
    }

    /// The measured value for this scope.
    #[must_use]
    pub const fn used(self, cost: CascadeCost) -> usize {
        match self {
            Self::Depth => cost.depth,
            Self::Trees => cost.trees,
            Self::Instances => cost.instances,
            Self::Work => cost.work,
        }
    }
}

/// Measured cost of one cascade batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CascadeCost {
    /// Largest dependency depth in the closure (`0` for an empty plan).
    pub depth: usize,
    /// Affected live trees.
    pub trees: usize,
    /// Instances respawned across all affected trees.
    pub instances: usize,
    /// One work unit per rebuilt instance plus one per materialized local
    /// entity: `sum over instances of (1 + entity_count(template))` — the same
    /// accounting [`ReloadBudget::max_work`](crate::template_hot_reload::ReloadBudget::max_work)
    /// uses, so a reload and the cascade it triggers are priced alike.
    pub work: usize,
}

impl CascadeCost {
    /// True when the batch is empty: no tree is affected.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.trees == 0
    }
}

/// A bound that the batch exceeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CascadeBudgetReject {
    scope: CascadeBudgetScope,
    limit: usize,
    used: usize,
}

impl CascadeBudgetReject {
    /// Which bound was exceeded.
    #[must_use]
    pub const fn scope(&self) -> CascadeBudgetScope {
        self.scope
    }

    /// The configured limit.
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// The measured value.
    #[must_use]
    pub const fn used(&self) -> usize {
        self.used
    }
}

/// How a plan did not fit the trees handed to
/// [`apply_cascade_rebuild`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StalePlanCause {
    /// The plan references a tree index that does not exist.
    UnknownTarget,
    /// The tree at that index is no longer the planned template: the plan was
    /// made against another world or another batch.
    IdentityMismatch {
        /// Identity the plan was computed for.
        planned: StableGuid,
        /// Identity the tree carries now, `None` when it has no live anchor.
        live: Option<StableGuid>,
    },
}

/// A plan that does not fit the trees it is applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StalePlan {
    index: usize,
    cause: StalePlanCause,
}

impl StalePlan {
    /// The offending tree index.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Why the plan does not fit.
    #[must_use]
    pub const fn cause(&self) -> StalePlanCause {
        self.cause
    }
}

/// Why a cascade batch failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CascadeCause {
    /// A [`CascadeBudget`] bound was exceeded; measured and rejected before the
    /// first world write.
    Budget(CascadeBudgetReject),
    /// The dependency closure could not be resolved (nested cycle, missing
    /// descriptor, invalid descriptor, or the per-tree nesting bounds of
    /// [`NestedSpawnLimits`]), or the first stage failed. Nothing was written.
    Rejected(NestedInstantiateError),
    /// The plan does not fit the trees at publication time. Nothing was written.
    StalePlan(StalePlan),
    /// A stage failed after at least one candidate had been staged. Every
    /// candidate was discarded; the world is unchanged.
    Aborted(NestedInstantiateError),
}

impl CascadeCause {
    /// True when the failure happened before any staging, so there was nothing
    /// to undo.
    #[must_use]
    pub const fn is_before_write(&self) -> bool {
        matches!(
            self,
            Self::Budget(_) | Self::Rejected(_) | Self::StalePlan(_)
        )
    }

    /// The instantiation error behind this cause, when there is one.
    #[must_use]
    pub fn instantiate_error(&self) -> Option<&NestedInstantiateError> {
        match self {
            Self::Rejected(error) | Self::Aborted(error) => Some(error),
            Self::Budget(_) | Self::StalePlan(_) => None,
        }
    }

    /// The budget rejection behind this cause, when there is one.
    #[must_use]
    pub const fn budget(&self) -> Option<CascadeBudgetReject> {
        match self {
            Self::Budget(reject) => Some(*reject),
            _ => None,
        }
    }
}

/// A failed cascade batch, with the trees handed back unchanged.
#[derive(Debug)]
pub struct CascadeFailure {
    cause: CascadeCause,
    trees: Vec<SceneTreeSpawn>,
}

impl CascadeFailure {
    /// Why the batch failed.
    #[must_use]
    pub const fn cause(&self) -> &CascadeCause {
        &self.cause
    }

    /// The live trees, in caller order, untouched.
    #[must_use]
    pub fn trees(&self) -> &[SceneTreeSpawn] {
        &self.trees
    }

    /// Splits the failure into its cause and the untouched trees.
    #[must_use]
    pub fn into_parts(self) -> (CascadeCause, Vec<SceneTreeSpawn>) {
        (self.cause, self.trees)
    }
}

/// Deterministic ordering key of one affected tree.
///
/// `(template, ordinal)` where `ordinal` is the tree's index in the caller's
/// slice. Template identity alone is not enough: several live trees may be
/// instances of the same template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CascadeKey {
    template: StableGuid,
    ordinal: usize,
}

impl CascadeKey {
    /// Builds a key from a root template identity and the caller ordinal.
    #[must_use]
    pub const fn new(template: StableGuid, ordinal: usize) -> Self {
        Self { template, ordinal }
    }

    /// The tree's root template identity.
    #[must_use]
    pub const fn template(&self) -> StableGuid {
        self.template
    }

    /// The tree's index in the caller's slice.
    #[must_use]
    pub const fn ordinal(&self) -> usize {
        self.ordinal
    }
}

/// One affected tree in a [`CascadePlan`].
#[derive(Clone, Debug)]
pub struct CascadeTarget {
    index: usize,
    key: CascadeKey,
    dependency_depth: usize,
    resolved: Arc<ResolvedTemplate>,
}

impl CascadeTarget {
    /// Index of this tree in the caller's slice.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Deterministic ordering key.
    #[must_use]
    pub const fn key(&self) -> CascadeKey {
        self.key
    }

    /// Nesting hops from this tree's root to the changed template: `0` means the
    /// root itself is the changed template.
    #[must_use]
    pub const fn dependency_depth(&self) -> usize {
        self.dependency_depth
    }

    /// The root's resolution artifact, reused from the shared resolver cache.
    #[must_use]
    pub fn resolved(&self) -> &ResolvedTemplate {
        &self.resolved
    }

    /// Instances this tree will respawn.
    #[must_use]
    pub fn instance_cost(&self) -> usize {
        self.resolved.instance_cost()
    }
}

/// A read-only cascade plan: which trees are affected, in which order, at what
/// cost.
///
/// Produced by [`plan_cascade_rebuild`] and consumed by
/// [`apply_cascade_rebuild`]. The plan is a value, not a capability: applying it
/// re-checks that the trees still carry the planned identity, and rejects with
/// [`CascadeCause::StalePlan`] otherwise.
#[derive(Clone, Debug)]
pub struct CascadePlan {
    targets: Vec<CascadeTarget>,
    cost: CascadeCost,
    changed: BTreeSet<StableGuid>,
}

impl CascadePlan {
    /// Affected trees in **commit order**: dependency depth ascending, then
    /// [`CascadeKey`] ascending.
    #[must_use]
    pub fn targets(&self) -> &[CascadeTarget] {
        &self.targets
    }

    /// Measured cost of the whole batch.
    #[must_use]
    pub const fn cost(&self) -> CascadeCost {
        self.cost
    }

    /// Number of affected trees.
    #[must_use]
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// True when no live tree depends on any changed template.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// The changed template identities this plan was computed for.
    #[must_use]
    pub fn changed(&self) -> &BTreeSet<StableGuid> {
        &self.changed
    }

    /// The commit order as keys.
    #[must_use]
    pub fn commit_order(&self) -> Vec<CascadeKey> {
        self.targets.iter().map(|target| target.key).collect()
    }
}

/// Why one instance was rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RebuildReason {
    /// The instance's own template changed and its editor variant could not be
    /// carried onto the new descriptor, so the instance degraded to a freshly
    /// built variant.
    OwnShapeChanged,
    /// The instance's own template changed; the variant carried.
    OwnContentChanged,
    /// The instance's own template did not change: it was rebuilt because a
    /// template it nests did.
    NestedDependencyChanged,
}

/// What happened to one instance's editor variant across the rebuild.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantDisposition {
    /// The override set, the persistent id and the tier all carried.
    Preserved,
    /// The override set no longer validated against the new descriptor and was
    /// dropped whole. The persistent id and tier still carried.
    Dropped {
        /// Property overrides lost.
        properties: usize,
        /// Structural operations lost.
        structural: usize,
    },
}

impl VariantDisposition {
    /// True when the editor variant survived intact.
    #[must_use]
    pub const fn is_preserved(self) -> bool {
        matches!(self, Self::Preserved)
    }

    /// Property overrides lost by this rebuild.
    #[must_use]
    pub const fn dropped_properties(self) -> usize {
        match self {
            Self::Preserved => 0,
            Self::Dropped { properties, .. } => properties,
        }
    }

    /// Structural operations lost by this rebuild.
    #[must_use]
    pub const fn dropped_structural(self) -> usize {
        match self {
            Self::Preserved => 0,
            Self::Dropped { structural, .. } => structural,
        }
    }
}

/// One rebuilt instance in the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CascadeInstanceDetail {
    template: StableGuid,
    depth: usize,
    previous: Option<Entity>,
    rebuilt: Option<Entity>,
    reason: RebuildReason,
    variant: VariantDisposition,
}

impl CascadeInstanceDetail {
    /// The instance's template identity.
    #[must_use]
    pub const fn template(&self) -> StableGuid {
        self.template
    }

    /// Nesting depth inside its own tree; the tree root is `0`.
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// The retired entity of the previous instance, when there was one.
    #[must_use]
    pub const fn previous(&self) -> Option<Entity> {
        self.previous
    }

    /// The new instance's root entity.
    #[must_use]
    pub const fn rebuilt(&self) -> Option<Entity> {
        self.rebuilt
    }

    /// Why this instance was rebuilt.
    #[must_use]
    pub const fn reason(&self) -> RebuildReason {
        self.reason
    }

    /// What happened to the editor variant.
    #[must_use]
    pub const fn variant(&self) -> VariantDisposition {
        self.variant
    }
}

/// One rebuilt tree in the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CascadeTreeDetail {
    key: CascadeKey,
    dependency_depth: usize,
    previous_root: Option<Entity>,
    rebuilt_root: Option<Entity>,
    instances: Vec<CascadeInstanceDetail>,
}

impl CascadeTreeDetail {
    /// Deterministic ordering key.
    #[must_use]
    pub const fn key(&self) -> CascadeKey {
        self.key
    }

    /// Nesting hops from this tree's root to the changed template.
    #[must_use]
    pub const fn dependency_depth(&self) -> usize {
        self.dependency_depth
    }

    /// The retired root entity.
    #[must_use]
    pub const fn previous_root(&self) -> Option<Entity> {
        self.previous_root
    }

    /// The new root entity.
    #[must_use]
    pub const fn rebuilt_root(&self) -> Option<Entity> {
        self.rebuilt_root
    }

    /// Every rebuilt instance of this tree, in pre-order (root first).
    #[must_use]
    pub fn instances(&self) -> &[CascadeInstanceDetail] {
        &self.instances
    }
}

/// What one cascade batch did.
///
/// Trees are listed in commit order, and the per-instance counting makes the
/// "degraded rebuild" outcome of [`VariantDisposition::Dropped`] auditable
/// instead of silent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CascadeReport {
    trees: Vec<CascadeTreeDetail>,
    cost: CascadeCost,
}

impl CascadeReport {
    /// The rebuilt trees, in commit order.
    #[must_use]
    pub fn trees(&self) -> &[CascadeTreeDetail] {
        &self.trees
    }

    /// Measured cost of the batch that ran.
    #[must_use]
    pub const fn cost(&self) -> CascadeCost {
        self.cost
    }

    /// Total instances rebuilt.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.trees
            .iter()
            .map(|tree| tree.instances.len())
            .sum::<usize>()
    }

    /// Instances rebuilt for one reason.
    #[must_use]
    pub fn counted(&self, reason: RebuildReason) -> usize {
        self.trees
            .iter()
            .flat_map(|tree| tree.instances.iter())
            .filter(|detail| detail.reason == reason)
            .count()
    }

    /// Instances whose editor variant survived.
    #[must_use]
    pub fn preserved_variants(&self) -> usize {
        self.trees
            .iter()
            .flat_map(|tree| tree.instances.iter())
            .filter(|detail| detail.variant.is_preserved())
            .count()
    }

    /// Instances degraded to a freshly built variant.
    #[must_use]
    pub fn dropped_variants(&self) -> usize {
        self.trees
            .iter()
            .flat_map(|tree| tree.instances.iter())
            .filter(|detail| !detail.variant.is_preserved())
            .count()
    }

    /// Property overrides lost across the whole batch.
    #[must_use]
    pub fn dropped_properties(&self) -> usize {
        self.trees
            .iter()
            .flat_map(|tree| tree.instances.iter())
            .map(|detail| detail.variant.dropped_properties())
            .sum::<usize>()
    }

    /// Structural operations lost across the whole batch.
    #[must_use]
    pub fn dropped_structural(&self) -> usize {
        self.trees
            .iter()
            .flat_map(|tree| tree.instances.iter())
            .map(|detail| detail.variant.dropped_structural())
            .sum::<usize>()
    }

    /// The commit order as keys.
    #[must_use]
    pub fn commit_order(&self) -> Vec<CascadeKey> {
        self.trees.iter().map(|tree| tree.key).collect()
    }
}

/// A committed cascade batch.
#[derive(Debug)]
pub struct CascadeOutcome {
    trees: Vec<SceneTreeSpawn>,
    report: CascadeReport,
}

impl CascadeOutcome {
    /// The live trees after the batch, in caller order.
    #[must_use]
    pub fn trees(&self) -> &[SceneTreeSpawn] {
        &self.trees
    }

    /// What the batch did.
    #[must_use]
    pub const fn report(&self) -> &CascadeReport {
        &self.report
    }

    /// Splits the outcome into the live trees and the report.
    #[must_use]
    pub fn into_parts(self) -> (Vec<SceneTreeSpawn>, CascadeReport) {
        (self.trees, self.report)
    }
}

/// Plans the cascade for a set of changed template identities.
///
/// Read-only: the whole closure is resolved and priced against `budget` before
/// anything is staged. The four bounds are checked in a fixed order — depth,
/// trees, instances, work — so a batch that violates several of them always
/// reports the same one.
///
/// A live tree without a [`SceneInstance`] anchor cannot be shown to reference
/// anything and is skipped; a live tree whose closure fails to resolve is a
/// hard [`CascadeCause::Rejected`], because it cannot be *proven* independent of
/// the change. Both are deliberate fail-closed choices.
pub fn plan_cascade_rebuild<P: NestedSceneProvider>(
    world: &World,
    trees: &[SceneTreeSpawn],
    changed: &[StableGuid],
    provider: &P,
    budget: CascadeBudget,
    limits: NestedSpawnLimits,
) -> Result<CascadePlan, CascadeCause> {
    let changed: BTreeSet<StableGuid> = changed.iter().copied().collect();
    if changed.is_empty() {
        return Ok(CascadePlan {
            targets: Vec::new(),
            cost: CascadeCost::default(),
            changed,
        });
    }
    let mut resolver = NestedResolver::new(provider, limits);
    let mut targets: Vec<CascadeTarget> = Vec::new();
    let mut cost = CascadeCost::default();
    for (index, tree) in trees.iter().enumerate() {
        let Some(instance) = live_instance(world, tree) else {
            continue;
        };
        let template = instance.template;
        let resolved = resolver.resolve(template).map_err(CascadeCause::Rejected)?;
        let Some(dependency_depth) = changed_depth(&resolved, &changed, 0) else {
            continue;
        };
        cost.trees = cost.trees.saturating_add(1);
        cost.instances = cost.instances.saturating_add(resolved.instance_cost());
        cost.work = cost.work.saturating_add(closure_work(&resolved));
        cost.depth = cost.depth.max(dependency_depth);
        targets.push(CascadeTarget {
            index,
            key: CascadeKey::new(template, index),
            dependency_depth,
            resolved,
        });
    }
    check_budget(cost, budget)?;
    targets.sort_by(|left, right| {
        left.dependency_depth
            .cmp(&right.dependency_depth)
            .then(left.key.cmp(&right.key))
    });
    Ok(CascadePlan {
        targets,
        cost,
        changed,
    })
}

/// Applies a plan: stage every affected tree in plan order, then commit them
/// all in the same order.
///
/// Never stages and commits in an interleaved way — the world flips from "all
/// old" to "all new" at the commit loop, and a failure anywhere before it leaves
/// every old tree live.
pub fn apply_cascade_rebuild<P: NestedSceneProvider>(
    world: &mut World,
    mut trees: Vec<SceneTreeSpawn>,
    plan: &CascadePlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<CascadeOutcome, CascadeFailure> {
    let cost = plan.cost();
    if plan.is_empty() {
        return Ok(CascadeOutcome {
            trees,
            report: CascadeReport {
                trees: Vec::new(),
                cost,
            },
        });
    }
    if let Err(stale) = check_plan_fits(world, &trees, plan) {
        return Err(CascadeFailure {
            cause: CascadeCause::StalePlan(stale),
            trees,
        });
    }

    let mut staged: Vec<(usize, NestedTreeStage, CascadeTreeDetail)> = Vec::new();
    for target in plan.targets() {
        let Some(tree) = trees.get(target.index()) else {
            return Err(abort(
                world,
                staged,
                trees,
                CascadeCause::StalePlan(StalePlan {
                    index: target.index(),
                    cause: StalePlanCause::UnknownTarget,
                }),
            ));
        };
        let previous = clone_tree_handle(tree);
        let previous_root = previous.root.root;
        let root_plan = match provider.typed_plan(target.key().template()) {
            Ok(plan) => plan,
            Err(error) => {
                let completed = staged.len();
                return Err(abort(
                    world,
                    staged,
                    trees,
                    staging_cause(completed, NestedInstantiateError::Provider(error)),
                ));
            }
        };
        let (staged_root, details) = {
            let mut stage = CascadeStage {
                world: &mut *world,
                provider,
                limits,
                changed: plan.changed(),
                active: alloc::vec![target.key().template()],
                count: 0,
                details: Vec::new(),
            };
            let result = stage.stage_node(target.resolved(), root_plan, 0, Some(&previous));
            (result, stage.details)
        };
        let staged_root = match staged_root {
            Ok(tree) => tree,
            Err(error) => {
                let completed = staged.len();
                return Err(abort(world, staged, trees, staging_cause(completed, error)));
            }
        };
        let key = target.key();
        let dependency_depth = target.dependency_depth();
        staged.push((
            target.index(),
            NestedTreeStage::new(staged_root, Some(previous)),
            CascadeTreeDetail {
                key,
                dependency_depth,
                previous_root,
                rebuilt_root: None,
                instances: details,
            },
        ));
    }

    let mut report = CascadeReport {
        trees: Vec::with_capacity(staged.len()),
        cost,
    };
    for (index, stage, mut detail) in staged {
        let committed = stage.commit(world);
        detail.rebuilt_root = committed.root.root;
        if let Some(slot) = trees.get_mut(index) {
            *slot = committed;
        }
        report.trees.push(detail);
    }
    Ok(CascadeOutcome { trees, report })
}

/// Plans and applies in one call.
///
/// Equivalent to [`plan_cascade_rebuild`] followed by
/// [`apply_cascade_rebuild`]; a planning failure is returned as a
/// [`CascadeFailure`] with the trees untouched, so callers only handle one
/// error type.
pub fn cascade_rebuild<P: NestedSceneProvider>(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    changed: &[StableGuid],
    provider: &P,
    budget: CascadeBudget,
    limits: NestedSpawnLimits,
) -> Result<CascadeOutcome, CascadeFailure> {
    let plan = match plan_cascade_rebuild(world, &trees, changed, provider, budget, limits) {
        Ok(plan) => plan,
        Err(cause) => return Err(CascadeFailure { cause, trees }),
    };
    apply_cascade_rebuild(world, trees, &plan, provider, limits)
}

/// The nesting hops from `resolved` down to the shallowest changed identity.
fn changed_depth(
    resolved: &ResolvedTemplate,
    changed: &BTreeSet<StableGuid>,
    depth: usize,
) -> Option<usize> {
    if changed.contains(&resolved.guid()) {
        return Some(depth);
    }
    let mut best: Option<usize> = None;
    for child in resolved.nested() {
        let nested = changed_depth(child.resolved(), changed, depth + 1);
        best = match (best, nested) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (None, found) | (found, None) => found,
        };
    }
    best
}

/// Work units of one instance plus its whole nested closure.
fn closure_work(resolved: &ResolvedTemplate) -> usize {
    let children = resolved
        .nested()
        .iter()
        .map(|child| closure_work(child.resolved()))
        .fold(0usize, usize::saturating_add);
    (resolved.entity_count() as usize)
        .saturating_add(1)
        .saturating_add(children)
}

fn check_budget(cost: CascadeCost, budget: CascadeBudget) -> Result<(), CascadeCause> {
    for scope in [
        CascadeBudgetScope::Depth,
        CascadeBudgetScope::Trees,
        CascadeBudgetScope::Instances,
        CascadeBudgetScope::Work,
    ] {
        let limit = scope.limit(budget);
        let used = scope.used(cost);
        if used > limit {
            return Err(CascadeCause::Budget(CascadeBudgetReject {
                scope,
                limit,
                used,
            }));
        }
    }
    Ok(())
}

fn check_plan_fits(
    world: &World,
    trees: &[SceneTreeSpawn],
    plan: &CascadePlan,
) -> Result<(), StalePlan> {
    for target in plan.targets() {
        let Some(tree) = trees.get(target.index()) else {
            return Err(StalePlan {
                index: target.index(),
                cause: StalePlanCause::UnknownTarget,
            });
        };
        let live = live_instance(world, tree).map(|instance| instance.template);
        let planned = target.key().template();
        if live != Some(planned) {
            return Err(StalePlan {
                index: target.index(),
                cause: StalePlanCause::IdentityMismatch { planned, live },
            });
        }
    }
    Ok(())
}

fn live_instance<'w>(world: &'w World, tree: &SceneTreeSpawn) -> Option<&'w SceneInstance> {
    tree.root
        .root
        .and_then(|root| world.get::<SceneInstance>(root))
}

/// A staging failure that never reached the staging loop is a rejection; one
/// that interrupted an existing batch is an abort which still has to discard
/// the completed candidates.
fn staging_cause(staged: usize, error: NestedInstantiateError) -> CascadeCause {
    if staged == 0 {
        CascadeCause::Rejected(error)
    } else {
        CascadeCause::Aborted(error)
    }
}

fn abort(
    world: &mut World,
    mut staged: Vec<(usize, NestedTreeStage, CascadeTreeDetail)>,
    trees: Vec<SceneTreeSpawn>,
    cause: CascadeCause,
) -> CascadeFailure {
    while let Some((_, stage, _)) = staged.pop() {
        stage.discard(world);
    }
    CascadeFailure { cause, trees }
}

/// One cascade staging pass: world, provider, shared bounds, the changed set and
/// the per-instance report being built.
struct CascadeStage<'a, P: NestedSceneProvider> {
    world: &'a mut World,
    provider: &'a P,
    limits: NestedSpawnLimits,
    changed: &'a BTreeSet<StableGuid>,
    active: Vec<StableGuid>,
    count: usize,
    details: Vec<CascadeInstanceDetail>,
}

impl<P: NestedSceneProvider> CascadeStage<'_, P> {
    fn stage_node(
        &mut self,
        resolved: &ResolvedTemplate,
        typed: TypedSpawnPlan,
        depth: usize,
        previous: Option<&SceneTreeSpawn>,
    ) -> Result<SceneTreeSpawn, NestedInstantiateError> {
        if self.count >= self.limits.max_instances {
            return Err(NestedInstantiateError::InstanceLimit);
        }
        let provider = self.provider;
        let template = resolved.descriptor();
        let spawn = spawn_typed_plan(self.world, &template.plan, typed)
            .map_err(NestedInstantiateError::Spawn)?;
        self.count += 1;
        if let Err(error) =
            spawn.attach_instance(self.world, template.guid, ResidencyTier::Interactive)
        {
            despawn_instance(self.world, &spawn);
            return Err(NestedInstantiateError::Attach(error));
        }
        let previous_instance = previous
            .and_then(|old| old.root.root)
            .and_then(|old_root| self.world.get::<SceneInstance>(old_root).cloned())
            .filter(|old| old.template == template.guid);
        let mut variant = VariantDisposition::Preserved;
        if let Some(old_instance) = previous_instance.as_ref() {
            if let Err(error) =
                provider.replay_instance_overrides(self.world, template.guid, old_instance, &spawn)
            {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::Provider(error));
            }
            if let Some(set) = old_instance
                .overrides
                .as_deref()
                .filter(|set| set.validate_for_plan(&template.plan).is_err())
            {
                // The local layout no longer supports the authored override
                // set: degrade explicitly instead of keeping a set that
                // silently means something else.
                variant = VariantDisposition::Dropped {
                    properties: set.property_count(),
                    structural: set.structural_count(),
                };
            }
            let Some(root) = spawn.root else {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            let Some(mut new_instance) = self.world.get_mut::<SceneInstance>(root) else {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            new_instance.overrides = if variant.is_preserved() {
                old_instance.overrides.clone()
            } else {
                None
            };
            new_instance.persistent = old_instance.persistent;
            new_instance.tier = old_instance.tier;
        }
        let reason = if self.changed.contains(&template.guid) {
            if variant.is_preserved() {
                RebuildReason::OwnContentChanged
            } else {
                RebuildReason::OwnShapeChanged
            }
        } else {
            RebuildReason::NestedDependencyChanged
        };
        self.details.push(CascadeInstanceDetail {
            template: template.guid,
            depth,
            previous: if previous_instance.is_some() {
                previous.and_then(|old| old.root.root)
            } else {
                None
            },
            rebuilt: spawn.root,
            reason,
            variant,
        });

        let mut children: Vec<SceneTreeChild> = Vec::new();
        let previous_children: BTreeMap<_, _> = previous
            .into_iter()
            .flat_map(|tree| tree.children.iter())
            .map(|child| ((child.slot_root, child.template), &child.tree))
            .collect();
        for child in resolved.nested().iter() {
            if depth >= self.limits.max_depth {
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::DepthLimit {
                    guid: child.template(),
                    depth: depth + 1,
                });
            }
            if self.active.contains(&child.template()) {
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::Cycle(child.template()));
            }
            let typed_child = match provider.typed_plan(child.template()) {
                Ok(plan) => plan,
                Err(error) => {
                    unwind(self.world, &mut children, &spawn);
                    return Err(NestedInstantiateError::Provider(error));
                }
            };
            self.active.push(child.template());
            let staged_child = self.stage_node(
                child.resolved(),
                typed_child,
                depth + 1,
                previous_children
                    .get(&(child.slot_root(), child.template()))
                    .copied(),
            );
            self.active.pop();
            let staged_child = match staged_child {
                Ok(tree) => tree,
                Err(error) => {
                    unwind(self.world, &mut children, &spawn);
                    return Err(error);
                }
            };
            let Some(parent) = spawn.resolve(child.slot_root()) else {
                staged_child.despawn_tree(self.world);
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            let Some(child_root) = staged_child.root.root else {
                staged_child.despawn_tree(self.world);
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            self.world.register_child_of();
            if would_create_child_cycle(self.world, child_root, parent) {
                staged_child.despawn_tree(self.world);
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::RelationRejected);
            }
            self.world.add_relation::<ChildOf>(child_root, parent);
            children.push(SceneTreeChild {
                slot_root: child.slot_root(),
                template: child.template(),
                tree: staged_child,
            });
        }
        Ok(SceneTreeSpawn {
            root: spawn,
            children,
        })
    }
}

/// Destroys every staged child and the staged root of a failed node.
fn unwind(world: &mut World, children: &mut Vec<SceneTreeChild>, spawn: &SceneSpawn) {
    for prior in children.drain(..).rev() {
        prior.tree.despawn_tree(world);
    }
    despawn_instance(world, spawn);
}
