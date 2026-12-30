//! Cascade refresh: one resolution artifact, many same-template trees.
//!
//! Every live tree of one template materializes the same instance-independent
//! descriptor: the flattened plan, its column directory, the nested slots and
//! the dependency closure do not depend on which instance is being refreshed.
//! [`ResolvedTemplate`] is that resolution product. A [`NestedResolver`] builds
//! it once per template identity and hands out cheap [`Arc`] clones, so
//! refreshing N same-template trees reads each descriptor once instead of N
//! times.
//!
//! Refresh is split by what actually changed ([`CascadeScope`]):
//!
//! - [`CascadeScope::Instance`] — the descriptor is unchanged and only
//!   instance-level state moved (a rewritten [`SceneInstance`], an added,
//!   removed or changed override, or a different persistent id / tier). The
//!   resolution artifact is reused as-is and only the affected trees are
//!   rebuilt. Selecting another thin template — the scene model's variant
//!   vocabulary — changes the template identity instead, so it is not an
//!   instance-level move and cannot be replaced in place.
//! - [`CascadeScope::Descriptor`] — the descriptor itself changed (plan,
//!   columns, nested slots, names, tiers or dependency closure). That node must
//!   be re-resolved, and every live tree that *nests* it joins the invalidation
//!   closure that has to be refreshed.
//! - [`CascadeScope::Identity`] — the template identity changed. No artifact can
//!   be reused, and an in-place replacement is rejected with
//!   [`NestedInstantiateError::TemplateIdentityMismatch`].
//!
//! # Staging contract
//!
//! The cascade reuses the stage-only primitives of
//! [`nested_runtime`](crate::nested_runtime): staging is purely additive, no old
//! entity is touched, and the single retirement point is
//! [`NestedTreeStage::commit`]. A batch stages every candidate first and commits
//! only after the last candidate, so the world flips from "all old" to "all
//! new". Any failure discards the completed candidates and returns every old tree
//! live, with
//! [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
//! unchanged.
//!
//! Budgets are checked before the first stage. A tree's exact instance cost is
//! fixed by its descriptor ([`ResolvedTemplate::instance_cost`]), so a batch can
//! prove `cost × targets ≤ max_instances` up front and fail closed instead of
//! discovering the overflow half-way through the candidate list.
//!
//! # Reuse boundary
//!
//! Resolution covers the template-level work: descriptor validation, the
//! precomputed local and column layout, nested slot resolution, dependency
//! closure validation and the instance accounting. It deliberately does **not**
//! cover the per-instance instantiation guard: the spawn boundary still validates
//! the plan it is handed, because the constructor context is crate-private to
//! [`instantiate`](crate::instantiate). A caller therefore gets one descriptor
//! read, one descriptor validation and one nested-graph traversal per batch,
//! while plan-level validation stays once per spawned instance.
//!
//! [`ResolvedTemplate`] is a snapshot. When a descriptor changes, the artifact
//! and every artifact that nests it are stale: callers must re-resolve (see
//! [`CascadeScope::Descriptor`]) or drop the resolver through
//! [`NestedResolver::invalidate_all`].

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::identity::{LocalEntityId, PersistentId};
use crate::instance::SceneInstance;
use crate::instantiate::{despawn_instance, spawn_typed_plan, SceneSpawn, TypedSpawnPlan};
use crate::nested_runtime::{
    clone_tree_handle, NestedInstantiateError, NestedReplaceError, NestedSceneProvider,
    NestedSpawnLimits, NestedTreeStage, SceneTreeChild, SceneTreeSpawn,
};
use crate::overrides::OverrideSet;
use crate::residency::ResidencyTier;
use crate::template::SceneTemplate;
use prism_asset::StableGuid;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

/// Which rebuild level an instance-level change requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CascadeScope {
    /// The descriptor is identical: reuse the artifact and rebuild only the
    /// affected trees.
    Instance,
    /// This descriptor changed: re-resolve it, and refresh every live tree whose
    /// nested closure contains this identity.
    Descriptor,
    /// The template identity changed: nothing is reusable and the previous tree
    /// cannot be replaced in place.
    Identity,
}

/// One resolved nested child slot.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedChild {
    slot_root: LocalEntityId,
    template: StableGuid,
    resolved: Arc<ResolvedTemplate>,
}

impl ResolvedChild {
    /// Parent local entity this child root attaches to.
    #[must_use]
    pub fn slot_root(&self) -> LocalEntityId {
        self.slot_root
    }

    /// Child template identity.
    #[must_use]
    pub fn template(&self) -> StableGuid {
        self.template
    }

    /// The child's own resolution artifact, shared with every instance that
    /// nests this slot.
    #[must_use]
    pub fn resolved(&self) -> &ResolvedTemplate {
        &self.resolved
    }
}

/// The instance-independent resolution product of one template descriptor.
///
/// One artifact serves every live tree of a template identity. Its fields are
/// exactly the work a per-tree rebuild would otherwise repeat: the validated
/// descriptor, the local/column layout, the resolved nested children and the
/// instance accounting used for budget checks.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTemplate {
    descriptor: Arc<SceneTemplate>,
    locals: Box<[LocalEntityId]>,
    columns: usize,
    children: Box<[ResolvedChild]>,
    instance_cost: usize,
    max_child_depth: usize,
}

impl ResolvedTemplate {
    /// The validated descriptor this artifact was built from.
    #[must_use]
    pub fn descriptor(&self) -> &SceneTemplate {
        &self.descriptor
    }

    /// Template identity.
    #[must_use]
    pub fn guid(&self) -> StableGuid {
        self.descriptor.guid
    }

    /// Number of base-segment entities this template instantiates.
    #[must_use]
    pub fn entity_count(&self) -> u32 {
        self.descriptor.entity_count()
    }

    /// Local entities in plan group order, the layout every instance shares.
    #[must_use]
    pub fn locals(&self) -> &[LocalEntityId] {
        &self.locals
    }

    /// Total number of plan columns across all archetype groups.
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.columns
    }

    /// Resolved nested slots in author order.
    #[must_use]
    pub fn nested(&self) -> &[ResolvedChild] {
        &self.children
    }

    /// Scene instances one tree of this template owns, including every nested
    /// occurrence. Repeated slots count once per occurrence, exactly like
    /// spawning.
    #[must_use]
    pub fn instance_cost(&self) -> usize {
        self.instance_cost
    }

    /// Deepest nested edge below this template. A leaf is `0`.
    #[must_use]
    pub fn max_child_depth(&self) -> usize {
        self.max_child_depth
    }

    /// Classifies a descriptor change against this artifact.
    ///
    /// Equality is structural: [`SceneTemplate`] compares its plan, column
    /// directory, names, nested slots, tiers and dependency closure. A caller
    /// that stores the artifact alongside the descriptor it resolved can decide
    /// with this method whether the next refresh may reuse it.
    #[must_use]
    pub fn classify(&self, next: &SceneTemplate) -> CascadeScope {
        if next.guid != self.descriptor.guid {
            return CascadeScope::Identity;
        }
        if *self.descriptor != *next {
            return CascadeScope::Descriptor;
        }
        CascadeScope::Instance
    }

    /// First slot, in author order, whose entry depth exceeds `max_depth`.
    ///
    /// Mirrors the recursion gate: entering a slot at depth `d` requires
    /// `d <= max_depth`.
    #[must_use]
    pub fn depth_violation(&self, max_depth: usize) -> Option<(StableGuid, usize)> {
        self.depth_offense(0, max_depth)
    }

    fn depth_offense(&self, depth: usize, max_depth: usize) -> Option<(StableGuid, usize)> {
        for child in self.children.iter() {
            if depth + 1 > max_depth {
                return Some((child.template, depth + 1));
            }
            if let Some(found) = child.resolved.depth_offense(depth + 1, max_depth) {
                return Some(found);
            }
        }
        None
    }
}

/// Builds and caches [`ResolvedTemplate`] artifacts for one provider.
///
/// The resolver is the "resolve once" half of a cascade: every call for an
/// already-resolved identity returns the cached [`Arc`], so a batch of N trees
/// performs one descriptor read and one nested traversal per unique identity.
///
/// A failed resolution clears the memo. Descriptors that were already cached are
/// dropped as well, so a caller never observes a graph that is half old and half
/// new; re-resolving rebuilds everything from the provider.
pub struct NestedResolver<'a, P: NestedSceneProvider> {
    provider: &'a P,
    limits: NestedSpawnLimits,
    cache: BTreeMap<StableGuid, Arc<ResolvedTemplate>>,
}

impl<'a, P: NestedSceneProvider> NestedResolver<'a, P> {
    /// Creates an empty resolver whose artifacts are bounded by `limits`.
    #[must_use]
    pub fn new(provider: &'a P, limits: NestedSpawnLimits) -> Self {
        Self {
            provider,
            limits,
            cache: BTreeMap::new(),
        }
    }

    /// The bounds every resolved artifact is checked against.
    #[must_use]
    pub fn limits(&self) -> NestedSpawnLimits {
        self.limits
    }

    /// Number of identities currently resolved and reusable.
    #[must_use]
    pub fn resolved_count(&self) -> usize {
        self.cache.len()
    }

    /// Whether `guid` is resolved and reusable.
    #[must_use]
    pub fn is_resolved(&self, guid: StableGuid) -> bool {
        self.cache.contains_key(&guid)
    }

    /// Drops every cached artifact, returning how many were discarded.
    ///
    /// Call this when descriptors changed: an artifact that was resolved before
    /// the change would otherwise be handed out again.
    pub fn invalidate_all(&mut self) -> usize {
        let dropped = self.cache.len();
        self.cache.clear();
        dropped
    }

    /// Resolves `guid` and its transitive nested closure, reusing cached nodes.
    ///
    /// # Errors
    ///
    /// Returns [`NestedInstantiateError::MissingTemplate`] when the provider has
    /// no descriptor, [`NestedInstantiateError::InvalidTemplate`] when one fails
    /// validation, [`NestedInstantiateError::Cycle`] when the nested closure
    /// revisits an identity on the active path,
    /// [`NestedInstantiateError::DepthLimit`] when the closure is deeper than
    /// [`NestedSpawnLimits::max_depth`], and
    /// [`NestedInstantiateError::InstanceLimit`] when one tree would exceed
    /// [`NestedSpawnLimits::max_instances`].
    pub fn resolve(
        &mut self,
        guid: StableGuid,
    ) -> Result<Arc<ResolvedTemplate>, NestedInstantiateError> {
        if let Some(cached) = self.cache.get(&guid) {
            return Ok(Arc::clone(cached));
        }
        let mut active = Vec::new();
        self.resolve_node(guid, 0, &mut active)
    }

    fn resolve_node(
        &mut self,
        guid: StableGuid,
        depth: usize,
        active: &mut Vec<StableGuid>,
    ) -> Result<Arc<ResolvedTemplate>, NestedInstantiateError> {
        if active.contains(&guid) {
            self.cache.clear();
            return Err(NestedInstantiateError::Cycle(guid));
        }
        if let Some(cached) = self.cache.get(&guid) {
            return Ok(Arc::clone(cached));
        }
        let Some(template) = self.provider.template(guid) else {
            self.cache.clear();
            return Err(NestedInstantiateError::MissingTemplate(guid));
        };
        if let Err(error) = template.validate() {
            self.cache.clear();
            return Err(NestedInstantiateError::InvalidTemplate(error));
        }
        if self.limits.max_instances == 0 {
            self.cache.clear();
            return Err(NestedInstantiateError::InstanceLimit);
        }
        let descriptor = Arc::new(template.clone());
        let locals = descriptor
            .plan
            .groups
            .iter()
            .flat_map(|group| group.locals.iter().copied())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let columns = descriptor
            .plan
            .groups
            .iter()
            .map(|group| group.columns.len())
            .sum();
        let mut children: Vec<ResolvedChild> = Vec::with_capacity(descriptor.nested.len());
        let mut instance_cost = 1usize;
        let mut max_child_depth = 0usize;
        active.push(guid);
        for slot in descriptor.nested.iter().copied() {
            if depth + 1 > self.limits.max_depth {
                active.pop();
                self.cache.clear();
                return Err(NestedInstantiateError::DepthLimit {
                    guid: slot.template,
                    depth: depth + 1,
                });
            }
            let child = match self.resolve_node(slot.template, depth + 1, active) {
                Ok(resolved) => resolved,
                Err(error) => {
                    active.pop();
                    return Err(error);
                }
            };
            instance_cost = instance_cost.saturating_add(child.instance_cost);
            max_child_depth = max_child_depth.max(child.max_child_depth.saturating_add(1));
            children.push(ResolvedChild {
                slot_root: slot.root,
                template: slot.template,
                resolved: child,
            });
        }
        active.pop();
        if instance_cost > self.limits.max_instances {
            self.cache.clear();
            return Err(NestedInstantiateError::InstanceLimit);
        }
        let resolved = Arc::new(ResolvedTemplate {
            descriptor,
            locals,
            columns,
            children: children.into_boxed_slice(),
            instance_cost,
            max_child_depth,
        });
        self.cache.insert(guid, Arc::clone(&resolved));
        Ok(resolved)
    }
}

/// The instance-level state a live tree's root should carry.
///
/// This is the "variant" vocabulary the cascade reasons about: the scene model
/// stores a variant as instance overrides plus residency and persistence, so a
/// variant change is exactly a change of these fields on the live
/// [`SceneInstance`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceVariant {
    /// Instance overrides, `None` for an unmodified template.
    pub overrides: Option<Box<OverrideSet>>,
    /// Persistent identity, if the tree is persistent.
    pub persistent: Option<PersistentId>,
    /// Residency tier carried by the live root.
    pub tier: ResidencyTier,
}

impl InstanceVariant {
    /// Captures the current variant of a live instance.
    #[must_use]
    pub fn of(instance: &SceneInstance) -> Self {
        Self {
            overrides: instance.overrides().cloned().map(Box::new),
            persistent: instance.persistent,
            tier: instance.tier,
        }
    }

    /// Whether `instance` already carries exactly this variant.
    ///
    /// An unmodified template has no override slot at all, while an empty
    /// override set is a materialized-but-empty slot; both describe the same
    /// variant, so the comparison treats them as equal.
    #[must_use]
    pub fn matches(&self, instance: &SceneInstance) -> bool {
        let same_overrides = match (self.overrides.as_deref(), instance.overrides()) {
            (None, None) => true,
            (Some(expected), Some(live)) => expected == live,
            (Some(expected), None) => expected.is_empty(),
            (None, Some(live)) => live.is_empty(),
        };
        same_overrides && self.persistent == instance.persistent && self.tier == instance.tier
    }
}

/// Indices of trees whose live root instance state diverges from `desired`.
///
/// `desired` is indexed like `trees`: a tree whose entry already matches needs
/// no refresh, so a cascade that only changes instance state leaves every
/// matching tree's entities untouched. Trees without a live root instance always
/// diverge, because their currency cannot be proven. Indices past the end of
/// `desired` are ignored.
#[must_use]
pub fn variant_targets(
    world: &World,
    trees: &[SceneTreeSpawn],
    desired: &[InstanceVariant],
) -> Vec<usize> {
    let mut targets = Vec::new();
    for (index, tree) in trees.iter().enumerate() {
        let Some(expected) = desired.get(index) else {
            continue;
        };
        let matches = live_instance(world, tree).is_some_and(|live| expected.matches(live));
        if !matches {
            targets.push(index);
        }
    }
    targets
}

/// Why a cascade refresh was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NestedCascadeError {
    /// A target index is out of range for the live tree list.
    UnknownTarget(usize),
    /// A tree index appeared twice, so it would be replaced twice in one batch.
    DuplicateTarget(usize),
    /// The refresh was rejected before the first stage.
    Rejected(NestedInstantiateError),
}

/// A cascade batch that failed before its publication point.
///
/// Every live tree is returned in caller order and is still authoritative: the
/// candidates that had already staged were discarded, so the caller can retry
/// with the same handles.
#[derive(Debug)]
pub struct NestedCascadeBatchError {
    /// Reason the batch was rejected.
    pub cause: NestedCascadeError,
    /// All original live trees, still authoritative.
    pub trees: Vec<SceneTreeSpawn>,
}

/// Builds a complete replacement generation for one live tree from a shared
/// resolution artifact.
///
/// The descriptor, its nested closure and the instance accounting come from
/// `resolved`, so nothing is re-resolved and no provider descriptor is read.
/// Only typed constructors are requested per instance. Staging is additive: the
/// returned stage owns its own handle to `previous`, which stays authoritative
/// until [`NestedTreeStage::commit`].
///
/// # Errors
///
/// Returns [`NestedInstantiateError::TemplateIdentityMismatch`] when the live
/// root no longer carries `resolved.guid()`, and the same staging errors as the
/// stage-only primitives. Every failure leaves the world exactly as it was.
pub fn stage_cascade_replacement<P: NestedSceneProvider>(
    world: &mut World,
    previous: &SceneTreeSpawn,
    resolved: &ResolvedTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<NestedTreeStage, NestedInstantiateError> {
    let previous_guid = live_instance(world, previous).map(|instance| instance.template);
    if previous_guid != Some(resolved.guid()) {
        return Err(NestedInstantiateError::TemplateIdentityMismatch {
            previous: previous_guid,
            replacement: resolved.guid(),
        });
    }
    precheck_limits(resolved, limits)?;
    let mut stage = CascadeStage {
        world,
        provider,
        limits,
        active: Vec::new(),
        count: 0,
    };
    stage.active.push(resolved.guid());
    let staged = stage.stage_node(resolved, root_plan, 0, Some(previous))?;
    Ok(NestedTreeStage::new(
        staged,
        Some(clone_tree_handle(previous)),
    ))
}

/// Replaces one live tree from a shared resolution artifact.
///
/// This is [`stage_cascade_replacement`] followed by an immediate
/// [`NestedTreeStage::commit`]. On failure the previous tree is returned live in
/// the error, so the caller keeps ownership.
///
/// # Errors
///
/// Returns [`NestedReplaceError`] with the staging cause and the still-live prior
/// generation.
pub fn refresh_cascade_tree<P: NestedSceneProvider>(
    world: &mut World,
    previous: SceneTreeSpawn,
    resolved: &ResolvedTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<SceneTreeSpawn, NestedReplaceError> {
    match stage_cascade_replacement(world, &previous, resolved, root_plan, provider, limits) {
        Ok(stage) => Ok(stage.commit(world)),
        Err(cause) => Err(NestedReplaceError {
            cause,
            previous: Box::new(previous),
        }),
    }
}

/// Refreshes a batch of same-template trees from one shared resolution artifact.
///
/// # Two-phase staging
///
/// The batch stages every target first and commits only after the last one, so
/// the world flips from "all old" to "all new". A failure at any target discards
/// the completed candidates in reverse order and returns every original tree
/// live and in caller order, which leaves [`World::entity_count`] unchanged and
/// [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
/// at its previous value.
///
/// # Budget
///
/// `max_instances` bounds the total candidate instances across the batch. A
/// tree's cost is fixed by `resolved`, so the batch proves the whole request
/// before the first stage and fails closed with
/// [`NestedInstantiateError::InstanceLimit`] instead of overflowing half-way
/// through. The same pre-pass checks template identity and the depth bound, so a
/// rejected request never creates an entity.
///
/// # Errors
///
/// Returns [`NestedCascadeBatchError`] when a target index is unknown or
/// repeated, when a target's live root no longer carries the resolved identity,
/// when the batch exceeds its budget, or when any candidate fails to stage.
pub fn refresh_cascade_trees<P: NestedSceneProvider>(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    targets: &[usize],
    resolved: &ResolvedTemplate,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<Vec<SceneTreeSpawn>, NestedCascadeBatchError> {
    if targets.is_empty() {
        return Ok(trees);
    }
    if let Err(cause) = validate_targets(&trees, targets) {
        return Err(NestedCascadeBatchError { cause, trees });
    }
    for &index in targets {
        let previous_guid = live_instance(world, &trees[index]).map(|instance| instance.template);
        if previous_guid != Some(resolved.guid()) {
            return Err(NestedCascadeBatchError {
                cause: NestedCascadeError::Rejected(
                    NestedInstantiateError::TemplateIdentityMismatch {
                        previous: previous_guid,
                        replacement: resolved.guid(),
                    },
                ),
                trees,
            });
        }
    }
    if let Err(cause) = precheck_batch(resolved, targets.len(), limits) {
        return Err(NestedCascadeBatchError {
            cause: NestedCascadeError::Rejected(cause),
            trees,
        });
    }

    let mut trees = trees;
    let mut remaining = limits.max_instances;
    let mut staged: Vec<(usize, NestedTreeStage)> = Vec::with_capacity(targets.len());
    for &index in targets {
        let plan = match provider.typed_plan(resolved.guid()) {
            Ok(plan) => plan,
            Err(error) => {
                return Err(abort_batch(
                    world,
                    staged,
                    NestedCascadeError::Rejected(NestedInstantiateError::Provider(error)),
                    trees,
                ));
            }
        };
        let tree_limits = NestedSpawnLimits {
            max_depth: limits.max_depth,
            max_instances: remaining,
        };
        match stage_cascade_replacement(world, &trees[index], resolved, plan, provider, tree_limits)
        {
            Ok(stage) => {
                remaining = remaining.saturating_sub(stage.instance_count());
                staged.push((index, stage));
            }
            Err(cause) => {
                return Err(abort_batch(
                    world,
                    staged,
                    NestedCascadeError::Rejected(cause),
                    trees,
                ));
            }
        }
    }

    for (index, stage) in staged {
        trees[index] = stage.commit(world);
    }
    Ok(trees)
}

/// Discards completed candidates in reverse order and returns every old tree.
fn abort_batch(
    world: &mut World,
    mut staged: Vec<(usize, NestedTreeStage)>,
    cause: NestedCascadeError,
    trees: Vec<SceneTreeSpawn>,
) -> NestedCascadeBatchError {
    while let Some((_, stage)) = staged.pop() {
        stage.discard(world);
    }
    NestedCascadeBatchError { cause, trees }
}

fn validate_targets(trees: &[SceneTreeSpawn], targets: &[usize]) -> Result<(), NestedCascadeError> {
    let mut seen = BTreeSet::new();
    for &index in targets {
        if index >= trees.len() {
            return Err(NestedCascadeError::UnknownTarget(index));
        }
        if !seen.insert(index) {
            return Err(NestedCascadeError::DuplicateTarget(index));
        }
    }
    Ok(())
}

fn precheck_limits(
    resolved: &ResolvedTemplate,
    limits: NestedSpawnLimits,
) -> Result<(), NestedInstantiateError> {
    if limits.max_instances == 0 || resolved.instance_cost() > limits.max_instances {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    if let Some((guid, depth)) = resolved.depth_violation(limits.max_depth) {
        return Err(NestedInstantiateError::DepthLimit { guid, depth });
    }
    Ok(())
}

fn precheck_batch(
    resolved: &ResolvedTemplate,
    trees: usize,
    limits: NestedSpawnLimits,
) -> Result<(), NestedInstantiateError> {
    if limits.max_instances == 0 {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    if resolved.instance_cost().saturating_mul(trees) > limits.max_instances {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    if let Some((guid, depth)) = resolved.depth_violation(limits.max_depth) {
        return Err(NestedInstantiateError::DepthLimit { guid, depth });
    }
    Ok(())
}

/// One cascade staging pass: world, provider, shared bounds and the active path.
struct CascadeStage<'a, P: NestedSceneProvider> {
    world: &'a mut World,
    provider: &'a P,
    limits: NestedSpawnLimits,
    active: Vec<StableGuid>,
    count: usize,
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
        let template = resolved.descriptor.as_ref();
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
        if let Some(old_instance) = previous_instance {
            if let Err(error) =
                provider.replay_instance_overrides(self.world, template.guid, &old_instance, &spawn)
            {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::Provider(error));
            }
            let Some(root) = spawn.root else {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            let Some(mut new_instance) = self.world.get_mut::<SceneInstance>(root) else {
                despawn_instance(self.world, &spawn);
                return Err(NestedInstantiateError::MissingAttachmentEntity);
            };
            new_instance.overrides = old_instance.overrides;
            new_instance.persistent = old_instance.persistent;
            new_instance.tier = old_instance.tier;
        }

        let mut children: Vec<SceneTreeChild> = Vec::new();
        let previous_children: BTreeMap<_, _> = previous
            .into_iter()
            .flat_map(|tree| tree.children.iter())
            .map(|child| ((child.slot_root, child.template), &child.tree))
            .collect();
        for child in resolved.children.iter() {
            if depth >= self.limits.max_depth {
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::DepthLimit {
                    guid: child.template,
                    depth: depth + 1,
                });
            }
            if self.active.contains(&child.template) {
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::Cycle(child.template));
            }
            let typed_child = match provider.typed_plan(child.template) {
                Ok(plan) => plan,
                Err(error) => {
                    unwind(self.world, &mut children, &spawn);
                    return Err(NestedInstantiateError::Provider(error));
                }
            };
            self.active.push(child.template);
            let staged_child = self.stage_node(
                child.resolved.as_ref(),
                typed_child,
                depth + 1,
                previous_children
                    .get(&(child.slot_root, child.template))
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
            let Some(parent) = spawn.resolve(child.slot_root) else {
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
            if crate::instantiate::would_create_child_cycle(self.world, child_root, parent) {
                staged_child.despawn_tree(self.world);
                unwind(self.world, &mut children, &spawn);
                return Err(NestedInstantiateError::RelationRejected);
            }
            self.world.add_relation::<ChildOf>(child_root, parent);
            children.push(SceneTreeChild {
                slot_root: child.slot_root,
                template: child.template,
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

fn live_instance<'w>(world: &'w World, tree: &SceneTreeSpawn) -> Option<&'w SceneInstance> {
    tree.root
        .root
        .and_then(|root| world.get::<SceneInstance>(root))
}
