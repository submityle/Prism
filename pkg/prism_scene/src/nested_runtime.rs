//! Bounded recursive runtime instantiation for typed nested scenes.
//!
//! This module deliberately accepts typed constructors rather than decoding
//! opaque plan columns. It provides bounded nested-tree ownership, replacement,
//! and rollback; callers that start from baked opaque columns must first use the
//! scene materializer registry to produce typed constructors.
//!
//! Replacement is split into two primitives so a caller controls the exact
//! point at which the old generation stops being authoritative:
//!
//! - [`stage_nested_tree`] / [`stage_nested_replacement`] build a complete new
//!   tree and touch no old entity — staging is purely additive.
//! - [`NestedTreeStage::commit`] is the single, infallible retirement point;
//!   [`NestedTreeStage::discard`] unwinds the staged tree instead.
//!
//! [`replace_nested_typed`] and [`reload_invalidated_nested_trees`] are the
//! ready-made compositions of those two steps.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::instance::SceneInstance;
use crate::instantiate::{
    despawn_instance, spawn_typed_plan, InstantiateError, SceneAttachError, SceneSpawn,
    TypedSpawnPlan,
};
use crate::template::SceneTemplate;
use prism_asset::StableGuid;
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

/// Supplies validated descriptors and typed constructors for nested templates.
pub trait NestedSceneProvider {
    /// Resolves a child descriptor by stable identity.
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate>;
    /// Creates a fresh typed constructor set for one child instance.
    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError>;

    /// Replays provider-owned component overrides from a previous live node
    /// onto a staged replacement node. This callback is invoked only when the
    /// old and new nodes have the same template identity. It must not mutate
    /// the previous instance; on error the replacement tree is discarded.
    fn replay_instance_overrides(
        &self,
        world: &mut World,
        template: StableGuid,
        previous: &SceneInstance,
        replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError>;
}

/// Provider failure while preparing a child instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NestedProviderError {
    /// The provider could not prepare a constructor set.
    Unavailable,
    /// The provider rejected the requested constructor set with an opaque code.
    Invalid(u32),
}

/// Resource bounds for recursive nested spawning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NestedSpawnLimits {
    /// Maximum template edges below the root. A root with children has depth 1.
    pub max_depth: usize,
    /// Maximum number of scene instances, including the root.
    pub max_instances: usize,
}

impl Default for NestedSpawnLimits {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_instances: 4096,
        }
    }
}

/// A live scene tree with explicit ownership of every nested instance.
#[derive(Debug)]
pub struct SceneTreeSpawn {
    /// The root instance and its local remap.
    pub root: SceneSpawn,
    /// Child trees in template slot order.
    pub children: Vec<SceneTreeChild>,
}

/// Failed atomic tree replacement. The previous live tree remains owned and
/// is returned so the caller can retry or explicitly tear it down.
#[derive(Debug)]
pub struct NestedReplaceError {
    /// Reason the candidate generation was rejected.
    pub cause: NestedInstantiateError,
    /// Still-live prior generation.
    pub previous: Box<SceneTreeSpawn>,
}

/// A dependent-tree reload batch failed before its publication point. Every
/// previous tree is returned live and in caller order.
#[derive(Debug)]
pub struct NestedReloadBatchError {
    /// Reason the candidate generation was rejected.
    pub cause: NestedInstantiateError,
    /// All original live trees, still authoritative.
    pub trees: Vec<SceneTreeSpawn>,
}

/// One nested child and the parent local slot it occupies.
#[derive(Debug)]
pub struct SceneTreeChild {
    /// Parent local entity used as the attachment point.
    pub slot_root: crate::identity::LocalEntityId,
    /// Child template identity.
    pub template: StableGuid,
    /// Recursively owned child tree.
    pub tree: SceneTreeSpawn,
}

impl SceneTreeSpawn {
    /// Detaches and despawns the complete tree, children before parents.
    pub fn despawn_tree(self, world: &mut World) -> usize {
        let mut removed = 0;
        for child in self.children.into_iter().rev() {
            removed += child.tree.despawn_tree(world);
        }
        removed + despawn_instance(world, &self.root)
    }

    /// Counts the scene instances this tree owns, its root included.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        1usize.saturating_add(
            self.children
                .iter()
                .map(|child| child.tree.instance_count())
                .fold(0usize, usize::saturating_add),
        )
    }
}

/// Failure while building a nested scene tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NestedInstantiateError {
    /// A descriptor failed its semantic validation.
    InvalidTemplate(crate::template::TemplateError),
    /// The prior live root does not belong to the template being replaced.
    TemplateIdentityMismatch {
        /// Template recorded by the existing live tree.
        previous: Option<StableGuid>,
        /// Template selected for the replacement.
        replacement: StableGuid,
    },
    /// The provider has no descriptor for a slot.
    MissingTemplate(StableGuid),
    /// The provider could not create a typed constructor set.
    Provider(NestedProviderError),
    /// A template identity was encountered twice on the active recursion path.
    Cycle(StableGuid),
    /// The configured recursion bound was exceeded.
    DepthLimit {
        /// Template that could not be entered.
        guid: StableGuid,
        /// Requested depth, measured in child edges from the root.
        depth: usize,
    },
    /// The configured instance bound was exceeded.
    InstanceLimit,
    /// The typed plan failed to instantiate.
    Spawn(InstantiateError),
    /// The root could not receive its scene anchor.
    Attach(SceneAttachError),
    /// A child root or parent slot was not materialized.
    MissingAttachmentEntity,
    /// The ECS rejected the child relation.
    RelationRejected,
}

/// Spawns a validated root and all typed nested children transactionally.
pub fn spawn_nested_typed<P: NestedSceneProvider>(
    world: &mut World,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<SceneTreeSpawn, NestedInstantiateError> {
    template
        .validate()
        .map_err(NestedInstantiateError::InvalidTemplate)?;
    if limits.max_instances == 0 {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    let mut active = Vec::new();
    active.push(template.guid);
    let mut count = 0;
    spawn_tree(
        world,
        template,
        root_plan,
        provider,
        limits,
        0,
        &mut active,
        &mut count,
        None,
    )
}

/// Diagnostic counters for staged trees that were never committed or discarded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NestedStageLeaks {
    /// Stages dropped without [`NestedTreeStage::commit`] or
    /// [`NestedTreeStage::discard`].
    pub stages: usize,
    /// Scene instances those abandoned stages left live in the world.
    pub instances: usize,
}

static ABANDONED_STAGES: AtomicUsize = AtomicUsize::new(0);
static ABANDONED_INSTANCES: AtomicUsize = AtomicUsize::new(0);

/// Returns the monotonic abandoned-stage counters.
///
/// `Drop` cannot reach a [`World`], so an abandoned [`NestedTreeStage`] cannot
/// despawn its own instances. Instead it records itself here, which turns a
/// silent leak into a countable one: a non-zero delta between two snapshots
/// names a staged generation that no owner handle can reach any more. The
/// counters are process-wide and never reset, so callers compare two snapshots
/// instead of reading an absolute value.
#[must_use]
pub fn abandoned_nested_stage_leaks() -> NestedStageLeaks {
    NestedStageLeaks {
        stages: ABANDONED_STAGES.load(Ordering::Relaxed),
        instances: ABANDONED_INSTANCES.load(Ordering::Relaxed),
    }
}

/// Leak accounting for one stage that is neither committed nor discarded.
#[derive(Debug)]
struct StageLeakGuard {
    instances: usize,
    armed: bool,
}

impl StageLeakGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StageLeakGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        ABANDONED_STAGES.fetch_add(1, Ordering::Relaxed);
        ABANDONED_INSTANCES.fetch_add(self.instances, Ordering::Relaxed);
    }
}

/// One complete nested generation that is live but not yet authoritative.
///
/// Staging is additive: every staged entity exists before any old entity is
/// touched, and no old entity is touched before [`Self::commit`]. A caller that
/// can re-enter [`World`] during staging — a component or despawn hook, an
/// observer, or a [`NestedSceneProvider`] callback — therefore always resolves
/// the previous generation, never a half-retired one.
///
/// A replacement stage owns its own handle to the previous generation, so
/// [`Self::commit`] is the only place where retirement happens and it cannot
/// fail. A stage must end in exactly one of [`Self::commit`] or
/// [`Self::discard`]; both consume it. Dropping it instead leaks the staged
/// instances, which [`abandoned_nested_stage_leaks`] counts.
#[derive(Debug)]
#[must_use = "a staged generation must be committed or discarded; dropping it leaks its instances"]
pub struct NestedTreeStage {
    staged: SceneTreeSpawn,
    previous: Option<SceneTreeSpawn>,
    guard: StageLeakGuard,
}

impl NestedTreeStage {
    pub(crate) fn new(staged: SceneTreeSpawn, previous: Option<SceneTreeSpawn>) -> Self {
        let guard = StageLeakGuard {
            instances: staged.instance_count(),
            armed: true,
        };
        Self {
            staged,
            previous,
            guard,
        }
    }

    /// The live root entity of the staged generation.
    ///
    /// This is `None` only for the empty plan shape that a [`SceneTreeSpawn`]
    /// also represents without a root; every successfully staged tree attaches
    /// one.
    #[must_use]
    pub fn staged_root(&self) -> Option<Entity> {
        self.staged.root.root
    }

    /// The generation this stage would retire, for replacement stages.
    #[must_use]
    pub fn previous(&self) -> Option<&SceneTreeSpawn> {
        self.previous.as_ref()
    }

    /// Number of scene instances owned by the staged generation, root included.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.staged.instance_count()
    }

    /// Retires the previous generation and hands over the staged one.
    ///
    /// This is the only retirement point and it cannot fail: the staged
    /// generation is complete and live before the first old entity is
    /// despawned, so a re-entrant observer never sees a world that has lost both
    /// generations. Despawn hooks still observe the old generation progressing
    /// to death, which is the same exposure as any single-generation teardown.
    ///
    /// The caller's own handle to the previous tree, if it kept one, is stale
    /// after this call and must not be despawned again.
    pub fn commit(mut self, world: &mut World) -> SceneTreeSpawn {
        self.guard.disarm();
        let previous = self.previous.take();
        let staged = self.staged;
        if let Some(previous) = previous {
            previous.despawn_tree(world);
        }
        staged
    }

    /// Destroys the staged generation and leaves the previous one authoritative.
    ///
    /// Returns the number of despawned staged entities.
    pub fn discard(mut self, world: &mut World) -> usize {
        self.guard.disarm();
        self.previous = None;
        self.staged.despawn_tree(world)
    }
}

/// Builds a complete nested tree without touching any existing generation.
///
/// The returned stage is live but unowned: commit it to make it authoritative,
/// or discard it to return the world to its previous state. Every failure is
/// rolled back inside the call, so a returned [`Err`] leaves the world exactly
/// as it was.
pub fn stage_nested_tree<P: NestedSceneProvider>(
    world: &mut World,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<NestedTreeStage, NestedInstantiateError> {
    template
        .validate()
        .map_err(NestedInstantiateError::InvalidTemplate)?;
    if limits.max_instances == 0 {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    let mut active = vec![template.guid];
    let mut count = 0;
    let staged = spawn_tree(
        world,
        template,
        root_plan,
        provider,
        limits,
        0,
        &mut active,
        &mut count,
        None,
    )?;
    Ok(NestedTreeStage::new(staged, None))
}

/// Builds a complete replacement tree while `previous` stays authoritative.
///
/// `previous` is only read, so no old entity is despawned and the caller keeps a
/// usable generation until it commits. The stage takes its own handle to the
/// previous tree, which is retired by [`NestedTreeStage::commit`]; a caller that
/// also holds the borrowed handle must treat it as stale from then on.
pub fn stage_nested_replacement<P: NestedSceneProvider>(
    world: &mut World,
    previous: &SceneTreeSpawn,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<NestedTreeStage, NestedInstantiateError> {
    let old_guid = previous
        .root
        .root
        .and_then(|root| world.get::<SceneInstance>(root))
        .map(|instance| instance.template);
    if old_guid != Some(template.guid) {
        return Err(NestedInstantiateError::TemplateIdentityMismatch {
            previous: old_guid,
            replacement: template.guid,
        });
    }
    template
        .validate()
        .map_err(NestedInstantiateError::InvalidTemplate)?;
    if limits.max_instances == 0 {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    let mut active = vec![template.guid];
    let mut count = 0;
    let staged = spawn_tree(
        world,
        template,
        root_plan,
        provider,
        limits,
        0,
        &mut active,
        &mut count,
        Some(previous),
    )?;
    Ok(NestedTreeStage::new(
        staged,
        Some(clone_tree_handle(previous)),
    ))
}

/// Rebuilds a live nested tree beside the old tree, then swaps ownership only
/// after every replacement node and typed override replay succeeds. The world
/// is exclusively borrowed throughout, so no observer can resolve a partial
/// generation through this API. On failure, the old tree remains live and the
/// completed staged replacement is destroyed.
///
/// This is [`stage_nested_replacement`] followed by an immediate
/// [`NestedTreeStage::commit`]. Callers that must keep the window between
/// "complete" and "authoritative" open — for example to publish the new trees in
/// the same step as another subsystem — use the two primitives directly.
pub fn replace_nested_typed<P: NestedSceneProvider>(
    world: &mut World,
    previous: SceneTreeSpawn,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<SceneTreeSpawn, NestedReplaceError> {
    match stage_nested_replacement(world, &previous, template, root_plan, provider, limits) {
        Ok(stage) => Ok(stage.commit(world)),
        Err(cause) => Err(NestedReplaceError {
            cause,
            previous: Box::new(previous),
        }),
    }
}

/// Reloads every live tree whose root template is in the invalidated GUID set.
///
/// # Two-phase staging
///
/// A batch still needs both phases, and the stage primitive is what makes them
/// sound rather than incidental:
///
/// 1. every candidate is staged additively, so the whole batch can still be
///    abandoned — a later failure discards the completed stages and returns
///    every old tree live;
/// 2. only after the last candidate stages does the batch commit each stage,
///    which is infallible and is the single point where old trees die.
///
/// Committing each tree as it is staged would make a mid-batch failure
/// unrecoverable, because a committed generation has no rollback. The batch
/// therefore keeps "stage all, then retire all", with the retire step reduced to
/// a sequence of infallible commits. Callers that need the retirement to land in
/// their own publication point — for example together with a cell ownership
/// swap — drive [`stage_nested_replacement`] and [`NestedTreeStage::commit`]
/// directly instead of calling this batch helper.
///
/// `max_instances` bounds the total candidate instances across the batch. A
/// failure destroys completed candidates and returns every old tree to the
/// caller. The invalidation set should contain the cache's complete transitive
/// `dependent` closure so a changed nested template reloads its live roots.
pub fn reload_invalidated_nested_trees<P: NestedSceneProvider>(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    invalidated: &[StableGuid],
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<Vec<SceneTreeSpawn>, NestedReloadBatchError> {
    if invalidated.is_empty() {
        return Ok(trees);
    }
    let invalidated: BTreeSet<_> = invalidated.iter().copied().collect();
    let mut previous = trees.into_iter();
    let mut staged: Vec<(SceneTreeSpawn, Option<NestedTreeStage>)> = Vec::new();
    let mut staged_instances = 0usize;
    while let Some(tree) = previous.next() {
        let root_guid = tree
            .root
            .root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template);
        let Some(guid) = root_guid.filter(|guid| invalidated.contains(guid)) else {
            staged.push((tree, None));
            continue;
        };
        let Some(template) = provider.template(guid) else {
            return Err(abort_batch(
                world,
                staged,
                NestedInstantiateError::MissingTemplate(guid),
                tree,
                previous,
            ));
        };
        let plan = match provider.typed_plan(guid) {
            Ok(plan) => plan,
            Err(cause) => {
                return Err(abort_batch(
                    world,
                    staged,
                    NestedInstantiateError::Provider(cause),
                    tree,
                    previous,
                ));
            }
        };
        let remaining = limits.max_instances.saturating_sub(staged_instances);
        let tree_limits = NestedSpawnLimits {
            max_depth: limits.max_depth,
            max_instances: remaining,
        };
        match stage_nested_replacement(world, &tree, template, plan, provider, tree_limits) {
            Ok(stage) => {
                staged_instances = staged_instances.saturating_add(stage.instance_count());
                staged.push((tree, Some(stage)));
            }
            Err(cause) => return Err(abort_batch(world, staged, cause, tree, previous)),
        }
    }

    let mut replacements = Vec::with_capacity(staged.len());
    for (old, candidate) in staged {
        match candidate {
            Some(candidate) => replacements.push(candidate.commit(world)),
            None => replacements.push(old),
        }
    }
    Ok(replacements)
}

/// Discards every completed candidate and returns the whole batch live, in
/// caller order.
fn abort_batch(
    world: &mut World,
    mut staged: Vec<(SceneTreeSpawn, Option<NestedTreeStage>)>,
    cause: NestedInstantiateError,
    current: SceneTreeSpawn,
    rest: impl Iterator<Item = SceneTreeSpawn>,
) -> NestedReloadBatchError {
    for (_, candidate) in staged.iter_mut().rev() {
        if let Some(candidate) = candidate.take() {
            candidate.discard(world);
        }
    }
    let mut trees = staged.into_iter().map(|(old, _)| old).collect::<Vec<_>>();
    trees.push(current);
    trees.extend(rest);
    NestedReloadBatchError { cause, trees }
}

pub(crate) fn clone_tree_handle(tree: &SceneTreeSpawn) -> SceneTreeSpawn {
    SceneTreeSpawn {
        root: tree.root.clone(),
        children: tree
            .children
            .iter()
            .map(|child| SceneTreeChild {
                slot_root: child.slot_root,
                template: child.template,
                tree: clone_tree_handle(&child.tree),
            })
            .collect(),
    }
}

fn spawn_tree<P: NestedSceneProvider>(
    world: &mut World,
    template: &SceneTemplate,
    typed: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
    depth: usize,
    active: &mut Vec<StableGuid>,
    count: &mut usize,
    previous: Option<&SceneTreeSpawn>,
) -> Result<SceneTreeSpawn, NestedInstantiateError> {
    if *count >= limits.max_instances {
        return Err(NestedInstantiateError::InstanceLimit);
    }
    let spawn =
        spawn_typed_plan(world, &template.plan, typed).map_err(NestedInstantiateError::Spawn)?;
    *count += 1;
    if let Err(error) = spawn.attach_instance(
        world,
        template.guid,
        crate::residency::ResidencyTier::Interactive,
    ) {
        despawn_instance(world, &spawn);
        return Err(NestedInstantiateError::Attach(error));
    }
    if let Some(previous) = previous.filter(|old| old.root.root.is_some())
        && let Some(old_root) = previous.root.root
        && let Some(old_instance) = world.get::<SceneInstance>(old_root).cloned()
        && old_instance.template == template.guid
    {
        if let Err(error) =
            provider.replay_instance_overrides(world, template.guid, &old_instance, &spawn)
        {
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::Provider(error));
        }
        if let Some(mut new_instance) = world.get_mut::<SceneInstance>(spawn.root.unwrap()) {
            new_instance.overrides = old_instance.overrides.clone();
            new_instance.persistent = old_instance.persistent;
            new_instance.tier = old_instance.tier;
        } else {
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::MissingAttachmentEntity);
        }
    }
    let mut children: Vec<SceneTreeChild> = Vec::new();
    let previous_children: BTreeMap<_, _> = previous
        .into_iter()
        .flat_map(|tree| tree.children.iter())
        .map(|child| ((child.slot_root, child.template), &child.tree))
        .collect();
    for slot in template.nested.iter().copied() {
        if depth >= limits.max_depth {
            for child in children.into_iter().rev() {
                child.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::DepthLimit {
                guid: slot.template,
                depth: depth + 1,
            });
        }
        if active.contains(&slot.template) {
            for child in children.into_iter().rev() {
                child.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::Cycle(slot.template));
        }
        let Some(child_template) = provider.template(slot.template) else {
            for child in children.into_iter().rev() {
                child.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::MissingTemplate(slot.template));
        };
        if let Err(error) = child_template.validate() {
            for child in children.drain(..).rev() {
                child.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::InvalidTemplate(error));
        }
        let typed_child = match provider.typed_plan(slot.template) {
            Ok(value) => value,
            Err(error) => {
                for child in children.drain(..).rev() {
                    child.tree.despawn_tree(world);
                }
                despawn_instance(world, &spawn);
                return Err(NestedInstantiateError::Provider(error));
            }
        };
        active.push(slot.template);
        let previous_child = previous_children.get(&(slot.root, slot.template)).copied();
        let child = spawn_tree(
            world,
            child_template,
            typed_child,
            provider,
            limits,
            depth + 1,
            active,
            count,
            previous_child,
        );
        active.pop();
        let child = match child {
            Ok(value) => value,
            Err(error) => {
                for prior in children.into_iter().rev() {
                    prior.tree.despawn_tree(world);
                }
                despawn_instance(world, &spawn);
                return Err(error);
            }
        };
        let Some(parent) = spawn.resolve(slot.root) else {
            child.despawn_tree(world);
            for prior in children.into_iter().rev() {
                prior.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::MissingAttachmentEntity);
        };
        let Some(child_root) = child.root.root else {
            child.despawn_tree(world);
            for prior in children.into_iter().rev() {
                prior.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::MissingAttachmentEntity);
        };
        world.register_child_of();
        if crate::instantiate::would_create_child_cycle(world, child_root, parent) {
            child.despawn_tree(world);
            for prior in children.into_iter().rev() {
                prior.tree.despawn_tree(world);
            }
            despawn_instance(world, &spawn);
            return Err(NestedInstantiateError::RelationRejected);
        }
        world.add_relation::<ChildOf>(child_root, parent);
        children.push(SceneTreeChild {
            slot_root: slot.root,
            template: slot.template,
            tree: child,
        });
    }
    Ok(SceneTreeSpawn {
        root: spawn,
        children,
    })
}
