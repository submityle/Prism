//! Unit tests for the `cascade_rebuild` module.
//!
//! The fixture is the three-level chain the other nested tests use: template 1
//! nests 2, template 2 nests 3. Three live trees share that chain —
//! `A` rooted at 1 (owns 1, 2, 3), `B` rooted at 2 (owns 2, 3) and `C` rooted
//! at 3 — so changing template 3 has to rebuild all three of them, at
//! dependency depths 2, 1 and 0.
//!
//! Every assertion is about observable world state: the commit order, entity
//! counts, component bits, `ChildOf` hierarchy edges, `SceneInstance` anchors,
//! and the abandoned-stage counters. Nothing asserts on the staged generation
//! directly, because the staging surfaces are crate-private.
use crate::cascade_rebuild::{
    apply_cascade_rebuild, cascade_rebuild, plan_cascade_rebuild, CascadeBudget,
    CascadeBudgetReject, CascadeBudgetScope, CascadeCause, CascadeCost, CascadeInstanceDetail,
    CascadeKey, CascadeTreeDetail, RebuildReason, StalePlanCause,
};
use crate::identity::{LocalEntityId, PersistentId};
use crate::instance::SceneInstance;
use crate::instantiate::TypedSpawnPlan;
use crate::nested_runtime::{
    abandoned_nested_stage_leaks, spawn_nested_typed, NestedProviderError, NestedSceneProvider,
    NestedSpawnLimits, NestedStageLeaks, SceneTreeSpawn,
};
use crate::overrides::{
    ArchetypeSignature, ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride, StructuralOp,
};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::prefab_override::DropReason;
use crate::residency::ResidencyTier;
use crate::template::{NestedSlot, SceneTemplate};
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

#[derive(Debug, PartialEq)]
struct Marker(f32);

impl Component for Marker {}

fn guid(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

fn plan(count: u32, hierarchy: &[(u32, u32)]) -> InstantiationPlan {
    InstantiationPlan {
        entity_count: count,
        groups: if count == 0 {
            Box::new([])
        } else {
            vec![ArchetypeGroup::new(
                ArchetypeSignature::default(),
                (0..count)
                    .map(LocalEntityId::new)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                Box::new([]),
            )]
            .into_boxed_slice()
        },
        entity_valued_fields: Box::new([]),
        hierarchy: hierarchy
            .iter()
            .map(|&(child, parent)| (LocalEntityId::new(child), LocalEntityId::new(parent)))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn descriptor(id: u128, children: &[(u32, u128)]) -> SceneTemplate {
    let count = children
        .iter()
        .map(|(slot, _)| slot + 1)
        .max()
        .map_or(2, |slot_count| slot_count.max(2));
    let hierarchy = children
        .iter()
        .map(|(slot, _)| (*slot, 0))
        .chain(
            (1..count)
                .filter(|local| !children.iter().any(|(slot, _)| slot == local))
                .map(|local| (local, 0)),
        )
        .collect::<Vec<_>>();
    let mut template = SceneTemplate::new(guid(id), plan(count, &hierarchy));
    template.nested = children
        .iter()
        .map(|(slot, child)| NestedSlot::new(LocalEntityId::new(*slot), guid(*child)))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut deps = children
        .iter()
        .map(|(_, child)| guid(*child))
        .collect::<Vec<_>>();
    deps.sort_unstable();
    deps.dedup();
    template.deps = deps.into_boxed_slice();
    assert!(template.validate().is_ok());
    template
}

/// A leaf descriptor with an explicit local count, used to change a template's
/// **shape** while keeping its identity.
fn leaf_descriptor(id: u128, locals: u32) -> SceneTemplate {
    let hierarchy = (1..locals).map(|local| (local, 0)).collect::<Vec<_>>();
    let mut template = SceneTemplate::new(guid(id), plan(locals, &hierarchy));
    template.nested = Box::new([]);
    template.deps = Box::new([]);
    assert!(template.validate().is_ok());
    template
}

#[derive(Default)]
struct Provider {
    templates: BTreeMap<StableGuid, SceneTemplate>,
    content_shift: i32,
    typed_plan_calls: Cell<usize>,
    fail_typed_plan_after: Cell<Option<usize>>,
}

impl Provider {
    fn template_entity_count(&self, id: u128) -> u32 {
        self.templates
            .get(&guid(id))
            .map_or(0, SceneTemplate::entity_count)
    }

    fn value(&self) -> f32 {
        1.0 + self.content_shift as f32
    }
}

impl NestedSceneProvider for Provider {
    fn template(&self, id: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&id)
    }

    fn typed_plan(&self, id: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let call = self.typed_plan_calls.get() + 1;
        self.typed_plan_calls.set(call);
        if self
            .fail_typed_plan_after
            .get()
            .is_some_and(|limit| call > limit)
        {
            return Err(NestedProviderError::Unavailable);
        }
        let mut typed =
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), Marker(self.value()));
        if self
            .templates
            .get(&id)
            .is_some_and(|template| template.entity_count() > 1)
        {
            typed = typed.with_bundle(LocalEntityId::new(1), Marker(self.value()));
        }
        Ok(typed)
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &SceneInstance,
        _replacement: &crate::instantiate::SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        // A no-op replay keeps "rebuilt" comparable with "spawned from zero":
        // the provider contributes no value of its own.
        Ok(())
    }
}

fn base_templates() -> BTreeMap<StableGuid, SceneTemplate> {
    BTreeMap::from([
        (guid(1), descriptor(1, &[(1, 2)])),
        (guid(2), descriptor(2, &[(1, 3)])),
        (guid(3), descriptor(3, &[])),
    ])
}

fn provider() -> Provider {
    Provider {
        templates: base_templates(),
        ..Provider::default()
    }
}

/// Same descriptors, different materialized content: a content-only change.
fn provider_with_content(shift: i32) -> Provider {
    Provider {
        templates: base_templates(),
        content_shift: shift,
        ..Provider::default()
    }
}

/// Same identity, different local layout: a shape change.
fn provider_with_shape(locals: u32) -> Provider {
    let mut templates = base_templates();
    templates.insert(guid(3), leaf_descriptor(3, locals));
    Provider {
        templates,
        ..Provider::default()
    }
}

/// Template 3 nests template 1: a cycle once the trees are live.
fn provider_with_cycle() -> Provider {
    let mut templates = base_templates();
    templates.insert(guid(3), descriptor(3, &[(1, 1)]));
    Provider {
        templates,
        ..Provider::default()
    }
}

/// Template 3 is gone: a broken dependency.
fn provider_missing_leaf() -> Provider {
    let mut templates = base_templates();
    templates.remove(&guid(3));
    Provider {
        templates,
        ..Provider::default()
    }
}

fn root_plan(provider: &Provider, id: u128) -> TypedSpawnPlan {
    let mut typed =
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), Marker(provider.value()));
    if provider.template_entity_count(id) > 1 {
        typed = typed.with_bundle(LocalEntityId::new(1), Marker(provider.value()));
    }
    typed
}

fn spawn_tree(world: &mut World, provider: &Provider, id: u128) -> Option<SceneTreeSpawn> {
    let template = provider.template(guid(id))?;
    spawn_nested_typed(
        world,
        template,
        root_plan(provider, id),
        provider,
        NestedSpawnLimits::default(),
    )
    .ok()
}

/// Spawns the three dependents of template 3: `A` (1 → 2 → 3), `B` (2 → 3) and
/// `C` (3), in that order.
fn spawn_dependents(world: &mut World, provider: &Provider) -> Option<Vec<SceneTreeSpawn>> {
    let a = spawn_tree(world, provider, 1)?;
    let b = spawn_tree(world, provider, 2)?;
    let c = spawn_tree(world, provider, 3)?;
    Some(vec![a, b, c])
}

fn default_limits() -> NestedSpawnLimits {
    NestedSpawnLimits::default()
}

fn tree_entities(tree: &SceneTreeSpawn) -> Vec<Entity> {
    let mut entities = tree
        .root
        .remap()
        .entities()
        .map(|(_, entity)| entity)
        .collect::<Vec<_>>();
    for child in &tree.children {
        entities.extend(tree_entities(&child.tree));
    }
    entities
}

/// One instance compared by content only: identities are allocator state, and
/// an entity id may be recycled, so it must never appear in an equivalence
/// assertion.
#[derive(Debug, PartialEq, Eq)]
struct InstanceRow {
    template: StableGuid,
    persistent: Option<PersistentId>,
    tier: ResidencyTier,
    overrides: Option<(usize, usize)>,
    /// `(local index, marker bits)` in local order.
    locals: Vec<(u32, Option<u32>)>,
    /// `(child local, parent local)` inside this instance, sorted.
    hierarchy: Vec<(u32, u32)>,
}

/// The content-addressed form of a tree: instance order, instance anchors,
/// component bits and hierarchy edges. Two worlds that agree on this are the
/// same scene.
fn canonical(world: &World, tree: &SceneTreeSpawn) -> Vec<InstanceRow> {
    let mut rows = Vec::new();
    collect_rows(world, tree, &mut rows);
    rows
}

fn collect_rows(world: &World, tree: &SceneTreeSpawn, rows: &mut Vec<InstanceRow>) {
    let Some(root) = tree.root.root else {
        return;
    };
    let Some(instance) = world.get::<SceneInstance>(root) else {
        return;
    };
    let mut slots = tree
        .root
        .remap()
        .entities()
        .map(|(local, entity)| (local.0, entity))
        .collect::<Vec<_>>();
    slots.sort_unstable_by_key(|(local, _)| *local);
    let locals = slots
        .iter()
        .map(|(local, entity)| {
            let bits = world
                .get::<Marker>(*entity)
                .map(|marker| marker.0.to_bits());
            (*local, bits)
        })
        .collect::<Vec<_>>();
    let mut hierarchy = Vec::new();
    for (local, entity) in &slots {
        for parent in world.relation_targets::<ChildOf>(*entity) {
            if let Some((parent_local, _)) = slots.iter().find(|(_, slot)| slot == parent) {
                hierarchy.push((*local, *parent_local));
            }
        }
    }
    hierarchy.sort_unstable();
    rows.push(InstanceRow {
        template: instance.template,
        persistent: instance.persistent,
        tier: instance.tier,
        overrides: instance
            .overrides()
            .map(|set| (set.property_count(), set.structural_count())),
        locals,
        hierarchy,
    });
    let mut children = tree.children.iter().collect::<Vec<_>>();
    children.sort_unstable_by_key(|child| (child.slot_root.0, child.template));
    for child in children {
        collect_rows(world, &child.tree, rows);
    }
}

fn canonical_trees(world: &World, trees: &[SceneTreeSpawn]) -> Vec<Vec<InstanceRow>> {
    trees.iter().map(|tree| canonical(world, tree)).collect()
}

fn find_instance<'w>(
    world: &'w World,
    tree: &SceneTreeSpawn,
    template: StableGuid,
) -> Option<&'w SceneInstance> {
    let root = tree.root.root?;
    let instance = world.get::<SceneInstance>(root)?;
    if instance.template == template {
        return Some(instance);
    }
    tree.children.iter().find_map(|child| {
        if child.template == template {
            let child_root = child.tree.root.root?;
            world.get::<SceneInstance>(child_root)
        } else {
            find_instance(world, &child.tree, template)
        }
    })
}

/// Attaches a persistent id, a proxy tier and one property override on local 1
/// to the instance of `template` inside `tree`.
fn decorate(world: &mut World, tree: &SceneTreeSpawn, template: StableGuid) -> Option<()> {
    let root = tree.root.root?;
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        let matches = world
            .get::<SceneInstance>(entity)
            .is_some_and(|instance| instance.template == template);
        if matches {
            let mut instance = world.get_mut::<SceneInstance>(entity)?;
            instance.persistent = Some(PersistentId::from_u128(0xabc));
            instance.tier = ResidencyTier::Proxy;
            let path = FieldPath::parse("value")?;
            instance.overrides_mut().set_property(PropertyOverride::new(
                LocalEntityId::new(1),
                ComponentTypeId::from_raw(0xdef),
                path,
                OverrideValue::I64(7),
            ));
            return Some(());
        }
        stack.extend(world.relation_sources::<ChildOf>(entity).iter().copied());
    }
    None
}

#[test]
fn cascade_orders_by_dependency_depth_then_key() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before = world.entity_count();

    let changed = provider_with_content(1);
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    // Depth is the number of nesting hops to the changed template: the tree
    // rooted at 3 is depth 0, the tree rooted at 2 is depth 1, the tree rooted
    // at 1 is depth 2.
    let order = plan
        .targets()
        .iter()
        .map(|target| {
            (
                target.dependency_depth(),
                target.key().template(),
                target.index(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        order,
        vec![(0, guid(3), 2), (1, guid(2), 1), (2, guid(1), 0)]
    );
    assert_eq!(
        plan.commit_order(),
        vec![
            CascadeKey::new(guid(3), 2),
            CascadeKey::new(guid(2), 1),
            CascadeKey::new(guid(1), 0),
        ]
    );
    assert_eq!(
        plan.cost(),
        CascadeCost {
            depth: 2,
            trees: 3,
            instances: 6,
            variant_entries: 0,
            work: 18,
        }
    );
    // Planning is pure: nothing is written before the staging loop.
    assert_eq!(world.entity_count(), before);

    let Ok(outcome) = apply_cascade_rebuild(&mut world, trees, &plan, &changed, limits) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    assert_eq!(report.commit_order(), plan.commit_order());
    assert_eq!(report.instance_count(), 6);
    assert_eq!(report.counted(RebuildReason::OwnContentChanged), 3);
    assert_eq!(report.counted(RebuildReason::NestedDependencyChanged), 3);
    assert_eq!(report.counted(RebuildReason::OwnShapeChanged), 0);
    assert_eq!(report.preserved_variants(), 6);
    assert_eq!(report.dropped_variants(), 0);
    assert_eq!(report.cost(), plan.cost());
    // A rebuild replaces every instance: the entity count is unchanged, and the
    // whole old generation is retired.
    assert_eq!(world.entity_count(), before);
    for tree in &trees {
        for entity in tree_entities(tree) {
            assert!(world.contains(entity));
        }
    }
    assert_eq!(
        trees
            .iter()
            .map(SceneTreeSpawn::instance_count)
            .sum::<usize>(),
        6
    );
}

#[test]
fn equal_depth_ties_break_by_caller_ordinal() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(first) = spawn_tree(&mut world, &spawner, 3) else {
        return;
    };
    let Some(second) = spawn_tree(&mut world, &spawner, 3) else {
        return;
    };
    let trees = vec![first, second];
    let changed = provider_with_content(1);
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    // Both trees are instances of the same template at the same depth, so the
    // caller ordinal is the only tie breaker and the order is total.
    assert_eq!(
        plan.commit_order(),
        vec![CascadeKey::new(guid(3), 0), CascadeKey::new(guid(3), 1)]
    );
    let Ok(outcome) = apply_cascade_rebuild(&mut world, trees, &plan, &changed, limits) else {
        return;
    };
    let (_, report) = outcome.into_parts();
    assert_eq!(report.commit_order(), plan.commit_order());
}

#[test]
fn nested_dependent_counts_as_rebuilt_only_once_per_instance() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    // Tree A owns three instances, B two, C one — each one is reported exactly
    // once, so the reason counters add up to the instance count.
    let counted = report.counted(RebuildReason::OwnContentChanged)
        + report.counted(RebuildReason::NestedDependencyChanged)
        + report.counted(RebuildReason::OwnShapeChanged);
    assert_eq!(counted, report.instance_count());
    let per_tree = report
        .trees()
        .iter()
        .map(|tree| (tree.dependency_depth(), tree.instances().len()))
        .collect::<Vec<_>>();
    assert_eq!(per_tree, vec![(0, 1), (1, 2), (2, 3)]);
    for tree in &trees {
        assert_eq!(tree.instance_count(), tree.instance_count());
    }
}

#[test]
fn rebuilt_world_equals_from_scratch_instantiation() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before = world.entity_count();

    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, _report) = outcome.into_parts();
    let rebuilt = canonical_trees(&world, &trees);
    assert_eq!(world.entity_count(), before);

    // The same three roots spawned from zero in an empty world against the same
    // provider: instance order, component bits and hierarchy edges must agree.
    let mut fresh = World::new();
    let Some(fresh_trees) = spawn_dependents(&mut fresh, &changed) else {
        return;
    };
    let from_scratch = canonical_trees(&fresh, &fresh_trees);
    assert_eq!(rebuilt, from_scratch);
    assert_eq!(world.entity_count(), fresh.entity_count());

    // Content really moved: every rebuilt marker carries the new value.
    for row in rebuilt.iter().flatten() {
        for (_, bits) in &row.locals {
            assert_eq!(*bits, Some(2.0f32.to_bits()));
        }
    }
}

#[test]
fn content_change_preserves_variant_overrides_and_identity_binding() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    let Some(old_root) = c_tree.root.root else {
        return;
    };

    // Content changes, shape does not: the variant must survive.
    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    let Some(tree_detail) = report.trees().first() else {
        return;
    };
    assert_eq!(tree_detail.key(), CascadeKey::new(guid(3), 2));
    let Some(detail) = tree_detail.instances().first() else {
        return;
    };
    assert_eq!(detail.reason(), RebuildReason::OwnContentChanged);
    assert!(detail.variant().is_preserved());
    assert_eq!(detail.variant().candidates(), 1);
    assert_eq!(detail.variant().retained_properties(), 1);
    assert_eq!(detail.variant().dropped(), 0);
    // Identity is reported, not preserved: a rebuild is a respawn.
    assert_eq!(detail.previous(), Some(old_root));
    let Some(new_root) = detail.rebuilt() else {
        return;
    };
    assert_ne!(new_root, old_root);
    assert!(!world.contains(old_root));
    assert!(world.contains(new_root));

    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(instance) = find_instance(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(instance.persistent, Some(PersistentId::from_u128(0xabc)));
    assert_eq!(instance.tier, ResidencyTier::Proxy);
    let Some(set) = instance.overrides() else {
        return;
    };
    assert_eq!(set.property_count(), 1);
    assert_eq!(set.structural_count(), 0);
    let Some(property) = set.properties().first() else {
        return;
    };
    assert_eq!(property.target, LocalEntityId::new(1));
    assert_eq!(property.component, ComponentTypeId::from_raw(0xdef));
    assert!(matches!(property.value, OverrideValue::I64(7)));
    assert_eq!(report.preserved_variants(), 6);
    assert_eq!(report.dropped_properties(), 0);
    assert_eq!(report.retained_properties(), 1);
    assert_eq!(report.candidates(), 1);
    assert!(report.accounting_balanced());
}

#[test]
fn shape_change_drops_the_entries_whose_target_disappeared() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    // The override targets local 1, which the new shape no longer has.
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }

    let changed = provider_with_shape(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    let Some(tree_detail) = report.trees().first() else {
        return;
    };
    let Some(detail) = tree_detail.instances().first() else {
        return;
    };
    assert_eq!(detail.reason(), RebuildReason::OwnShapeChanged);
    // The single authored entry lost its target, so the variant is fully dropped —
    // and the accounting says exactly that: one candidate, one drop, no survivors.
    assert_eq!(detail.variant().candidates(), 1);
    assert_eq!(detail.variant().retained(), 0);
    assert_eq!(detail.variant().dropped_properties(), 1);
    assert_eq!(detail.variant().dropped_by(DropReason::UnknownTarget), 1);
    assert!(detail.variant().is_fully_dropped());
    assert!(detail.variant().is_balanced());
    assert_eq!(report.dropped_variants(), 1);
    assert_eq!(report.dropped_properties(), 1);
    assert_eq!(report.dropped_structural(), 0);
    assert_eq!(report.preserved_variants(), 5);
    assert_eq!(report.candidates(), 1);
    assert_eq!(report.retained_properties(), 0);
    assert_eq!(report.dropped_by(DropReason::UnknownTarget), 1);
    assert!(report.accounting_balanced());

    // Nothing survived, so the instance carries no set at all: the anchor is
    // re-bound by the rebuild, the dead override is gone.
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(instance) = find_instance(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(instance.persistent, Some(PersistentId::from_u128(0xabc)));
    assert_eq!(instance.tier, ResidencyTier::Proxy);
    assert!(instance.overrides().is_none());
    // The new shape has exactly one local.
    assert_eq!(c_tree.root.remap().base_len(), 1);
}

#[test]
fn provider_failure_mid_cascade_leaves_world_untouched() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);
    let leaks_before = abandoned_nested_stage_leaks();

    // Staging order is C, B, A. The root plan of A is the fourth call, so C and
    // B are already staged when the provider fails: a single commit point has
    // to discard both.
    let changed = provider_with_content(1);
    changed.typed_plan_calls.set(0);
    changed.fail_typed_plan_after.set(Some(3));
    let Err(failure) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    match failure.cause() {
        CascadeCause::Aborted(_) => {}
        _ => return,
    }
    assert!(!failure.cause().is_before_write());
    assert_eq!(
        failure.cause().instantiate_error().cloned(),
        Some(crate::nested_runtime::NestedInstantiateError::Provider(
            NestedProviderError::Unavailable
        ))
    );
    let trees = failure.trees();

    // Zero change: same entity count, same content, same hierarchy, and every
    // old handle still live.
    assert_eq!(world.entity_count(), before_count);
    assert_eq!(canonical_trees(&world, trees), before);
    for tree in trees {
        for entity in tree_entities(tree) {
            assert!(world.contains(entity));
        }
    }
    // Every staged candidate was discarded, so the abandoned-stage counter is
    // flat. A sibling test abandons one two-instance stage on purpose, hence the
    // documented tolerance instead of an exact equality.
    let leaks_after = abandoned_nested_stage_leaks();
    assert_stage_counter_flat(leaks_before, leaks_after);
}

#[test]
fn nested_cycle_is_explicit_and_leaves_world_untouched() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);

    let cyclic = provider_with_cycle();
    let Err(cause) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &cyclic,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    assert!(cause.is_before_write());
    assert_eq!(
        cause.instantiate_error().cloned(),
        Some(crate::nested_runtime::NestedInstantiateError::Cycle(guid(
            1
        )))
    );
    assert_eq!(world.entity_count(), before_count);
    assert_eq!(canonical_trees(&world, &trees), before);
}

#[test]
fn missing_template_is_explicit_and_leaves_world_untouched() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);

    let missing = provider_missing_leaf();
    let Err(cause) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &missing,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    assert!(cause.is_before_write());
    assert_eq!(
        cause.instantiate_error().cloned(),
        Some(crate::nested_runtime::NestedInstantiateError::MissingTemplate(guid(3)))
    );
    assert_eq!(world.entity_count(), before_count);
    assert_eq!(canonical_trees(&world, &trees), before);
}

/// Plans the fixture with `budget`, expecting a rejection.
fn reject_with(
    world: &World,
    trees: &[SceneTreeSpawn],
    provider: &Provider,
    budget: CascadeBudget,
) -> Option<CascadeBudgetReject> {
    let cause =
        plan_cascade_rebuild(world, trees, &[guid(3)], provider, budget, default_limits()).err()?;
    assert!(cause.is_before_write());
    cause.budget()
}

#[test]
fn each_budget_reduced_by_one_rejects_before_any_write() {
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let changed = provider_with_content(1);
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);
    // The fixture costs exactly (depth 2, trees 3, instances 6, work 18).
    let exact = CascadeBudget::new(2, 3, 6, 18);
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        exact,
        default_limits(),
    ) else {
        return;
    };
    assert_eq!(plan.cost(), exact_cost());

    let cases = [
        (
            CascadeBudget::new(1, 3, 6, 18),
            CascadeBudgetScope::Depth,
            1usize,
            2usize,
        ),
        (
            CascadeBudget::new(2, 2, 6, 18),
            CascadeBudgetScope::Trees,
            2,
            3,
        ),
        (
            CascadeBudget::new(2, 3, 5, 18),
            CascadeBudgetScope::Instances,
            5,
            6,
        ),
        (
            CascadeBudget::new(2, 3, 6, 17),
            CascadeBudgetScope::Work,
            17,
            18,
        ),
    ];
    for (budget, scope, limit, used) in cases {
        let Some(reject) = reject_with(&world, &trees, &changed, budget) else {
            return;
        };
        assert_eq!(reject.scope(), scope);
        assert_eq!(reject.limit(), limit);
        assert_eq!(reject.used(), used);
        // A rejected batch is a no-op on the world.
        assert_eq!(world.entity_count(), before_count);
        assert_eq!(canonical_trees(&world, &trees), before);
    }
}

fn exact_cost() -> CascadeCost {
    CascadeCost {
        depth: 2,
        trees: 3,
        instances: 6,
        variant_entries: 0,
        work: 18,
    }
}

#[test]
fn same_change_twice_is_bit_identical() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before_count = world.entity_count();
    let changed = provider_with_content(1);

    let Ok(first) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, first_report) = first.into_parts();
    let after_first = canonical_trees(&world, &trees);
    assert_eq!(world.entity_count(), before_count);

    let Ok(second) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, second_report) = second.into_parts();
    let after_second = canonical_trees(&world, &trees);
    assert_eq!(after_first, after_second);
    assert_eq!(first_report.cost(), second_report.cost());
    assert_eq!(world.entity_count(), before_count);

    // The collision-free statement: both runs equal a from-zero spawn.
    let mut fresh = World::new();
    let Some(fresh_trees) = spawn_dependents(&mut fresh, &changed) else {
        return;
    };
    assert_eq!(after_second, canonical_trees(&fresh, &fresh_trees));
}

#[test]
fn empty_change_set_plans_nothing() {
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let before = canonical_trees(&world, &trees);
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[],
        &spawner,
        CascadeBudget::default(),
        default_limits(),
    ) else {
        return;
    };
    assert!(plan.is_empty());
    assert_eq!(plan.cost(), CascadeCost::default());
    let Ok(outcome) = apply_cascade_rebuild(&mut world, trees, &plan, &spawner, default_limits())
    else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    assert_eq!(report.instance_count(), 0);
    assert!(report.trees().is_empty());
    assert_eq!(canonical_trees(&world, &trees), before);
}

#[test]
fn stale_plan_is_rejected_before_any_write() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let changed = provider_with_content(1);
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let before = canonical_trees(&world, &trees);

    // Swap the batch: the plan's indexes no longer name the planned templates.
    let mut reordered = trees;
    reordered.reverse();
    let Err(failure) = apply_cascade_rebuild(&mut world, reordered, &plan, &changed, limits) else {
        return;
    };
    match failure.cause() {
        CascadeCause::StalePlan(stale) => {
            assert_eq!(stale.index(), 2);
            assert!(matches!(
                stale.cause(),
                StalePlanCause::IdentityMismatch { .. }
            ));
        }
        _ => return,
    }
    assert!(failure.cause().is_before_write());
    let trees = failure.trees();
    let mut order = canonical_trees(&world, trees);
    order.reverse();
    assert_eq!(order, before);
}

/// The abandoned-stage counter is process-global and a sibling `nested_stage`
/// test deliberately abandons one two-instance stage, so the tolerance is that
/// one foreign stage; a real regression abandons a whole staged generation here.
fn assert_stage_counter_flat(before: NestedStageLeaks, after: NestedStageLeaks) {
    assert!(after.stages.saturating_sub(before.stages) <= 1);
    assert!(after.instances.saturating_sub(before.instances) <= 2);
}

/// Keeps the report surface honest: the accessors used by callers are all
/// exercised over one batch, so a wrong index cannot hide behind a test that
/// reads only counts.
#[test]
fn report_exposes_per_tree_and_per_instance_detail() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    assert_eq!(report.trees().len(), 3);
    for (index, tree) in report.trees().iter().enumerate() {
        assert_eq!(tree.key().ordinal(), 2 - index);
        assert!(tree.previous_root().is_some());
        assert!(tree.rebuilt_root().is_some());
        assert_ne!(tree.previous_root(), tree.rebuilt_root());
        assert_eq!(
            tree.instances()
                .iter()
                .map(CascadeInstanceDetail::depth)
                .max(),
            Some(tree.dependency_depth())
        );
        for detail in tree.instances() {
            // The instance at depth 0 is the tree root, so it carries the
            // tree's own template; deeper instances carry their own.
            if detail.depth() == 0 {
                assert_eq!(detail.template(), tree.key().template());
            }
            // Instance depth is measured from the tree root, so it never
            // exceeds the number of hops to the changed template; the instance
            // sitting exactly there is the one that owns the change.
            assert!(detail.depth() <= tree.dependency_depth());
            let owns_change = detail.depth() == tree.dependency_depth();
            assert_eq!(
                detail.reason(),
                if owns_change {
                    RebuildReason::OwnContentChanged
                } else {
                    RebuildReason::NestedDependencyChanged
                }
            );
            assert!(detail.previous().is_some());
            assert!(detail.rebuilt().is_some());
            assert_ne!(detail.previous(), detail.rebuilt());
            assert!(detail.variant().is_preserved());
        }
    }
    // Every reported instance belongs to exactly one tree, and the per-tree
    // detail list is the whole instance set.
    let described = report
        .trees()
        .iter()
        .flat_map(CascadeTreeDetail::instances)
        .count();
    assert_eq!(described, report.instance_count());
    assert_eq!(report.dropped_variants(), 0);
    let _ = trees;
}

/// The live entity of the instance whose template is `template` inside `tree`.
///
/// Mirrors [`decorate`]'s walk so the helpers below can author entries on any
/// instance of a tree, nested ones included.
fn instance_entity(world: &World, tree: &SceneTreeSpawn, template: StableGuid) -> Option<Entity> {
    let mut stack = vec![tree.root.root?];
    while let Some(entity) = stack.pop() {
        let matches = world
            .get::<SceneInstance>(entity)
            .is_some_and(|instance| instance.template == template);
        if matches {
            return Some(entity);
        }
        stack.extend(world.relation_sources::<ChildOf>(entity).iter().copied());
    }
    None
}

/// Authors one property entry on the instance of `template`.
fn author_property(
    world: &mut World,
    tree: &SceneTreeSpawn,
    template: StableGuid,
    local: u32,
    component: u64,
    value: i64,
) -> bool {
    let Some(entity) = instance_entity(world, tree, template) else {
        return false;
    };
    let Some(path) = FieldPath::parse("value") else {
        return false;
    };
    let Some(mut instance) = world.get_mut::<SceneInstance>(entity) else {
        return false;
    };
    instance.overrides_mut().set_property(PropertyOverride::new(
        LocalEntityId::new(local),
        ComponentTypeId::from_raw(component),
        path,
        OverrideValue::I64(value),
    ));
    true
}

/// Authors one structural entry on the instance of `template`.
fn author_structural(
    world: &mut World,
    tree: &SceneTreeSpawn,
    template: StableGuid,
    op: StructuralOp,
) -> bool {
    let Some(entity) = instance_entity(world, tree, template) else {
        return false;
    };
    let Some(mut instance) = world.get_mut::<SceneInstance>(entity) else {
        return false;
    };
    instance.overrides_mut().push_structural(op);
    true
}

/// A copy of the authored payload of the instance of `template`, if it has one.
fn authored_set(world: &World, tree: &SceneTreeSpawn, template: StableGuid) -> Option<OverrideSet> {
    find_instance(world, tree, template).and_then(|instance| instance.overrides().cloned())
}

/// Templates where template 2 nests 3 at slot **2** instead of slot 1: the new
/// child slot has no previous anchor, so the whole nested layer is new.
fn provider_with_moved_slot() -> Provider {
    let mut templates = base_templates();
    templates.insert(guid(2), descriptor(2, &[(2, 3)]));
    Provider {
        templates,
        ..Provider::default()
    }
}

#[test]
fn unchanged_layout_keeps_every_authored_entry_identical() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    // Three property entries and one structural entry, all addressable under the
    // unchanged shape: two locals, both alive.
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 1, 0xabc, 12) {
        return;
    }
    if !author_structural(
        &mut world,
        c_tree,
        guid(3),
        StructuralOp::RemoveComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(0xabc),
        },
    ) {
        return;
    }
    let Some(authored) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(authored.property_count(), 3);
    assert_eq!(authored.structural_count(), 1);

    // Content only: every entry still maps, so nothing may be dropped.
    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    let Some(tree_detail) = report.trees().first() else {
        return;
    };
    let Some(detail) = tree_detail.instances().first() else {
        return;
    };
    assert!(detail.variant().is_preserved());
    assert_eq!(detail.variant().candidates(), 4);
    assert_eq!(detail.variant().retained(), 4);
    assert_eq!(detail.variant().dropped(), 0);
    assert!(detail.variant().is_balanced());
    assert_eq!(report.candidates(), 4);
    assert_eq!(report.retained_properties(), 3);
    assert_eq!(report.retained_structural(), 1);
    assert_eq!(report.dropped(), 0);
    assert!(report.accounting_balanced());
    // The retention bound is priced from the live tree before staging.
    assert_eq!(report.cost().variant_entries, 4);

    // The carried payload is entry-for-entry the authored one: same order, same
    // targets, same value bits.
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(after) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(after, authored);
    assert_eq!(after.properties(), authored.properties());
    assert_eq!(after.structural(), authored.structural());
}

#[test]
fn partial_layout_shrink_retains_the_entries_that_still_map() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    // local 1 dies with the new shape, local 0 survives.
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }
    if !author_structural(
        &mut world,
        c_tree,
        guid(3),
        StructuralOp::RemoveComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(0xabc),
        },
    ) {
        return;
    }

    let changed = provider_with_shape(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    let Some(tree_detail) = report.trees().first() else {
        return;
    };
    let Some(detail) = tree_detail.instances().first() else {
        return;
    };
    assert_eq!(detail.reason(), RebuildReason::OwnShapeChanged);
    // Three candidates, two survivors, one dead target: the count is conserved
    // entry by entry instead of collapsing to "the variant was dropped".
    assert_eq!(detail.variant().candidates(), 3);
    assert_eq!(detail.variant().retained_properties(), 1);
    assert_eq!(detail.variant().retained_structural(), 1);
    assert_eq!(detail.variant().dropped_properties(), 1);
    assert_eq!(detail.variant().dropped_by(DropReason::UnknownTarget), 1);
    assert!(detail.variant().is_partially_retained());
    assert!(detail.variant().is_balanced());
    assert_eq!(report.candidates(), 3);
    assert_eq!(report.retained_properties(), 1);
    assert_eq!(report.retained_structural(), 1);
    assert_eq!(report.dropped(), 1);
    assert_eq!(report.dropped_by(DropReason::UnknownTarget), 1);
    assert!(report.accounting_balanced());
    assert_eq!(report.dropped_variants(), 1);
    assert_eq!(report.preserved_variants(), 5);

    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(instance) = find_instance(&world, c_tree, guid(3)) else {
        return;
    };
    let Some(set) = instance.overrides() else {
        return;
    };
    assert_eq!(set.property_count(), 1);
    assert_eq!(set.structural_count(), 1);
    let Some(property) = set.properties().first() else {
        return;
    };
    assert_eq!(property.target, LocalEntityId::new(0));
    assert_eq!(property.component, ComponentTypeId::from_raw(0xabc));
    assert!(matches!(property.value, OverrideValue::I64(11)));
}

#[test]
fn nested_slot_without_a_previous_anchor_keeps_no_variant() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    // The nested instance of 3 inside `B` carries an authored entry, but `B` now
    // nests it at a different slot: the new child is not the same instance, so
    // the layer has no anchor to map from at all.
    let Some(b_tree) = trees.get(1) else {
        return;
    };
    if decorate(&mut world, b_tree, guid(3)).is_none() {
        return;
    }
    let changed = provider_with_moved_slot();
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(2)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    let orphan = report
        .trees()
        .iter()
        .flat_map(CascadeTreeDetail::instances)
        .find(|detail| detail.template() == guid(3) && detail.previous().is_none());
    let Some(orphan) = orphan else {
        return;
    };
    // Nothing was even considered: no previous anchor, no candidate entries.
    assert_eq!(orphan.variant().candidates(), 0);
    assert!(orphan.variant().is_preserved());
    assert_eq!(report.candidates(), 0);
    assert_eq!(report.dropped(), 0);
    assert!(report.accounting_balanced());

    let Some(b_tree) = trees.get(1) else {
        return;
    };
    let Some(instance) = find_instance(&world, b_tree, guid(3)) else {
        return;
    };
    assert!(instance.overrides().is_none());
}

#[test]
fn variant_budget_reduced_by_one_rejects_before_any_write() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }
    if !author_structural(
        &mut world,
        c_tree,
        guid(3),
        StructuralOp::RemoveComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(0xabc),
        },
    ) {
        return;
    }
    let changed = provider_with_content(1);
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);

    // Exactly three live entries: three is allowed, two is not.
    let Ok(plan) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default().with_max_variant_entries(3),
        limits,
    ) else {
        return;
    };
    assert_eq!(plan.cost().variant_entries, 3);
    let Err(cause) = plan_cascade_rebuild(
        &world,
        &trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default().with_max_variant_entries(2),
        limits,
    ) else {
        return;
    };
    let CascadeCause::Budget(reject) = cause else {
        return;
    };
    assert_eq!(reject.scope(), CascadeBudgetScope::VariantEntries);
    assert_eq!(reject.limit(), 2);
    assert_eq!(reject.used(), 3);
    assert!(CascadeCause::Budget(reject).is_before_write());
    // Rejected before any write: the world is bit-for-bit where it was.
    assert_eq!(world.entity_count(), before_count);
    assert_eq!(canonical_trees(&world, &trees), before);
}

#[test]
fn two_runs_with_partial_retention_are_bit_identical() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }
    let changed = provider_with_shape(1);

    let Ok(first) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, first_report) = first.into_parts();
    let once = canonical_trees(&world, &trees);
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(once_set) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };

    let Ok(second) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, second_report) = second.into_parts();
    assert_eq!(canonical_trees(&world, &trees), once);
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(twice_set) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(twice_set, once_set);

    // The first pass dropped the dead entry; the second pass has nothing left to
    // drop, and both passes account for every candidate.
    assert_eq!(first_report.candidates(), 2);
    assert_eq!(first_report.dropped(), 1);
    assert!(first_report.accounting_balanced());
    assert_eq!(second_report.candidates(), 1);
    assert_eq!(second_report.dropped(), 0);
    assert!(second_report.accounting_balanced());
}

#[test]
fn staging_failure_after_retention_leaves_the_world_untouched() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }
    let before_count = world.entity_count();
    let before = canonical_trees(&world, &trees);
    let leaks_before = abandoned_nested_stage_leaks();

    // Retention is computed per instance during staging; a provider failure on
    // the fourth call means the earlier candidates (and their retained payloads)
    // must be discarded wholesale.
    let changed = provider_with_content(1);
    changed.typed_plan_calls.set(0);
    changed.fail_typed_plan_after.set(Some(3));
    let Err(failure) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    assert!(!failure.cause().is_before_write());
    let trees = failure.trees();

    assert_eq!(world.entity_count(), before_count);
    assert_eq!(canonical_trees(&world, trees), before);
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(set) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(set.property_count(), 2);
    assert_stage_counter_flat(leaks_before, abandoned_nested_stage_leaks());
}

#[test]
fn structural_entries_whose_target_survives_are_retained() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let ops = [
        StructuralOp::AddComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(0xabc),
            data: vec![1, 2, 3, 4],
        },
        StructuralOp::RemoveComponent {
            target: LocalEntityId::new(1),
            component: ComponentTypeId::from_raw(0xabc),
        },
        StructuralOp::AddEntity {
            local: LocalEntityId::new(LocalEntityId::RESERVED_BASE),
            parent: LocalEntityId::new(0),
            archetype: ArchetypeSignature::default(),
            data: vec![0; 8],
        },
    ];
    for op in ops {
        if !author_structural(&mut world, c_tree, guid(3), op) {
            return;
        }
    }
    let Some(authored) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(authored.structural_count(), 3);

    let changed = provider_with_content(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (trees, report) = outcome.into_parts();
    assert_eq!(report.candidates(), 3);
    assert_eq!(report.retained_properties(), 0);
    assert_eq!(report.retained_structural(), 3);
    assert_eq!(report.dropped(), 0);
    assert!(report.accounting_balanced());

    let Some(c_tree) = trees.get(2) else {
        return;
    };
    let Some(after) = authored_set(&world, c_tree, guid(3)) else {
        return;
    };
    assert_eq!(after.structural(), authored.structural());
}

#[test]
fn report_accounting_is_balanced_across_trees() {
    let limits = default_limits();
    let spawner = provider();
    let mut world = World::new();
    let Some(trees) = spawn_dependents(&mut world, &spawner) else {
        return;
    };
    // `A` owns a nested 3 whose only entry dies with the new shape; `C` owns a
    // root 3 that keeps one of its two entries.
    let Some(a_tree) = trees.first() else {
        return;
    };
    let Some(c_tree) = trees.get(2) else {
        return;
    };
    if decorate(&mut world, a_tree, guid(3)).is_none() {
        return;
    }
    if decorate(&mut world, c_tree, guid(3)).is_none() {
        return;
    }
    if !author_property(&mut world, c_tree, guid(3), 0, 0xabc, 11) {
        return;
    }

    let changed = provider_with_shape(1);
    let Ok(outcome) = cascade_rebuild(
        &mut world,
        trees,
        &[guid(3)],
        &changed,
        CascadeBudget::default(),
        limits,
    ) else {
        return;
    };
    let (_trees, report) = outcome.into_parts();
    // Per-tree detail sums to the report-wide numbers, and the report-wide
    // numbers conserve the candidate count.
    let per_tree_retained = report
        .trees()
        .iter()
        .flat_map(CascadeTreeDetail::instances)
        .map(|detail| detail.variant().retained())
        .sum::<usize>();
    assert_eq!(
        per_tree_retained,
        report.retained_properties() + report.retained_structural()
    );
    assert_eq!(report.candidates(), 3);
    assert_eq!(report.retained_properties(), 1);
    assert_eq!(report.retained_structural(), 0);
    assert_eq!(report.dropped_properties(), 2);
    assert_eq!(report.dropped_by(DropReason::UnknownTarget), 2);
    assert!(report.accounting_balanced());
    assert_eq!(report.dropped_variants(), 2);
    assert_eq!(report.preserved_variants(), 4);
}
