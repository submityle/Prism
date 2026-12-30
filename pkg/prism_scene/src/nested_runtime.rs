//! Bounded recursive runtime instantiation for typed nested scenes.
//!
//! This module deliberately accepts typed constructors rather than decoding
//! opaque plan columns. It provides bounded nested-tree ownership, replacement,
//! and rollback; callers that start from baked opaque columns must first use the
//! scene materializer registry to produce typed constructors.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use crate::instance::SceneInstance;
use crate::instantiate::{
    despawn_instance, spawn_typed_plan, InstantiateError, SceneAttachError, SceneSpawn,
    TypedSpawnPlan,
};
use crate::template::SceneTemplate;
use prism_asset::StableGuid;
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

/// Rebuilds a live nested tree beside the old tree, then swaps ownership only
/// after every replacement node and typed override replay succeeds. The world
/// is exclusively borrowed throughout, so no observer can resolve a partial
/// generation through this API. On failure, the old tree remains live and the
/// completed staged replacement is destroyed.
pub fn replace_nested_typed<P: NestedSceneProvider>(
    world: &mut World,
    previous: SceneTreeSpawn,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<SceneTreeSpawn, NestedReplaceError> {
    let replacement =
        stage_nested_replacement(world, &previous, template, root_plan, provider, limits)?;
    previous.despawn_tree(world);
    Ok(replacement)
}

/// Reloads every live tree whose root template is in the invalidated GUID set.
/// All replacements are staged before any old tree is retired. `max_instances`
/// bounds the total candidate instances across the batch. A failure destroys
/// completed candidates and returns every old tree to the caller. The
/// invalidation set should contain the cache's complete transitive `dependent`
/// closure so a changed nested template reloads its live roots.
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
    let mut staged: Vec<(SceneTreeSpawn, Option<SceneTreeSpawn>)> = Vec::new();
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
            for (_, candidate) in staged.iter_mut().rev() {
                if let Some(candidate) = candidate.take() {
                    candidate.despawn_tree(world);
                }
            }
            let mut old = staged.into_iter().map(|(old, _)| old).collect::<Vec<_>>();
            old.push(tree);
            old.extend(previous);
            return Err(NestedReloadBatchError {
                cause: NestedInstantiateError::MissingTemplate(guid),
                trees: old,
            });
        };
        let plan = match provider.typed_plan(guid) {
            Ok(plan) => plan,
            Err(cause) => {
                for (_, candidate) in staged.iter_mut().rev() {
                    if let Some(candidate) = candidate.take() {
                        candidate.despawn_tree(world);
                    }
                }
                let mut old = staged.into_iter().map(|(old, _)| old).collect::<Vec<_>>();
                old.push(tree);
                old.extend(previous);
                return Err(NestedReloadBatchError {
                    cause: NestedInstantiateError::Provider(cause),
                    trees: old,
                });
            }
        };
        let remaining = limits.max_instances.saturating_sub(staged_instances);
        let tree_limits = NestedSpawnLimits {
            max_depth: limits.max_depth,
            max_instances: remaining,
        };
        match stage_nested_replacement(world, &tree, template, plan, provider, tree_limits) {
            Ok(candidate) => {
                staged_instances = staged_instances.saturating_add(tree_instance_count(&candidate));
                staged.push((tree, Some(candidate)));
            }
            Err(error) => {
                for (_, candidate) in staged.iter_mut().rev() {
                    if let Some(candidate) = candidate.take() {
                        candidate.despawn_tree(world);
                    }
                }
                let mut old = staged.into_iter().map(|(old, _)| old).collect::<Vec<_>>();
                old.push(*error.previous);
                old.extend(previous);
                return Err(NestedReloadBatchError {
                    cause: error.cause,
                    trees: old,
                });
            }
        }
    }

    let mut replacements = Vec::with_capacity(staged.len());
    for (old, candidate) in staged {
        if let Some(candidate) = candidate {
            old.despawn_tree(world);
            replacements.push(candidate);
        } else {
            replacements.push(old);
        }
    }
    Ok(replacements)
}

fn tree_instance_count(tree: &SceneTreeSpawn) -> usize {
    1usize.saturating_add(
        tree.children
            .iter()
            .map(|child| tree_instance_count(&child.tree))
            .fold(0usize, usize::saturating_add),
    )
}

fn stage_nested_replacement<P: NestedSceneProvider>(
    world: &mut World,
    previous: &SceneTreeSpawn,
    template: &SceneTemplate,
    root_plan: TypedSpawnPlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<SceneTreeSpawn, NestedReplaceError> {
    let old_guid = previous
        .root
        .root
        .and_then(|root| world.get::<SceneInstance>(root))
        .map(|instance| instance.template);
    if old_guid != Some(template.guid) {
        return Err(NestedReplaceError {
            cause: NestedInstantiateError::TemplateIdentityMismatch {
                previous: old_guid,
                replacement: template.guid,
            },
            previous: Box::new(clone_tree_handle(previous)),
        });
    }
    if let Err(error) = template.validate() {
        return Err(NestedReplaceError {
            cause: NestedInstantiateError::InvalidTemplate(error),
            previous: Box::new(clone_tree_handle(previous)),
        });
    }
    if limits.max_instances == 0 {
        return Err(NestedReplaceError {
            cause: NestedInstantiateError::InstanceLimit,
            previous: Box::new(clone_tree_handle(previous)),
        });
    }
    let mut active = vec![template.guid];
    let mut count = 0;
    let replacement = match spawn_tree(
        world,
        template,
        root_plan,
        provider,
        limits,
        0,
        &mut active,
        &mut count,
        Some(previous),
    ) {
        Ok(replacement) => replacement,
        Err(cause) => {
            return Err(NestedReplaceError {
                cause,
                previous: Box::new(clone_tree_handle(previous)),
            })
        }
    };
    Ok(replacement)
}

fn clone_tree_handle(tree: &SceneTreeSpawn) -> SceneTreeSpawn {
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
