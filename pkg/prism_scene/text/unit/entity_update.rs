//! Executable evidence for identity-preserving updates and typed migration.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::entity_update::{
    live_layout, migrate_instance, update_instance_in_place, update_scene_tree, ComponentWrite,
    EntityUpdateError, EntityUpdateFailure, MigrateError, SlotClass, SlotLayout, SlotUpdate,
    TypedUpdate, UpdateCandidate, UpdateClass, UpdateRequest,
};
use crate::identity::LocalEntityId;
use crate::instantiate::{spawn_typed_plan, SceneSpawn, TypedSpawnPlan};
use crate::nested_runtime::{
    abandoned_nested_stage_leaks, spawn_nested_typed, NestedProviderError, NestedSceneProvider,
    NestedSpawnLimits, SceneTreeSpawn,
};
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::template::{NestedSlot, SceneTemplate};
use prism_asset::StableGuid;
use prism_ecs::component::{Component, ComponentId};
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

/// A component whose value the fixtures rewrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

impl Component for Marker {}

/// A component a migration can introduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Health(u32);

impl Component for Health {}

fn guid(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

fn local(value: u32) -> LocalEntityId {
    LocalEntityId::new(value)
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
            .map(|&(child, parent)| (local(child), local(parent)))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn template(
    id: u128,
    count: u32,
    hierarchy: &[(u32, u32)],
    nested: &[(u32, u128)],
) -> SceneTemplate {
    let mut scene = SceneTemplate::new(guid(id), plan(count, hierarchy));
    scene.nested = nested
        .iter()
        .map(|&(slot, child)| NestedSlot::new(local(slot), guid(child)))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut deps = nested
        .iter()
        .map(|&(_, child)| guid(child))
        .collect::<Vec<_>>();
    deps.sort_unstable();
    deps.dedup();
    scene.deps = deps.into_boxed_slice();
    assert!(scene.validate().is_ok(), "fixture template {id} is invalid");
    scene
}

/// A flat two-entity instance: one root plus one child.
fn flat_template() -> SceneTemplate {
    template(10, 2, &[(1, 0)], &[])
}

#[derive(Default)]
struct Fixture {
    templates: BTreeMap<StableGuid, SceneTemplate>,
}

impl Fixture {
    fn add(&mut self, scene: SceneTemplate) {
        self.templates.insert(scene.guid, scene);
    }
}

impl NestedSceneProvider for Fixture {
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&guid)
    }

    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let Some(scene) = self.templates.get(&guid) else {
            return Err(NestedProviderError::Unavailable);
        };
        Ok(root_plan(scene.entity_count()))
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &crate::instance::SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// A typed plan that puts `Marker` on every local of a `count`-entity template.
fn root_plan(count: u32) -> TypedSpawnPlan {
    let mut plan = TypedSpawnPlan::new();
    for index in 0..count {
        plan = plan.with_bundle(local(index), Marker(index + 10));
    }
    plan
}

/// Templates 2 and 3 are the two nested children, 5 is a one-entity rebuild
/// target, and 4 is the root with both child slots.
fn fixture() -> Fixture {
    let mut fixture = Fixture::default();
    fixture.add(template(2, 2, &[(1, 0)], &[]));
    fixture.add(template(3, 2, &[(1, 0)], &[]));
    fixture.add(template(5, 1, &[], &[]));
    fixture.add(template(4, 3, &[(1, 0), (2, 0)], &[(1, 2), (2, 3)]));
    fixture.add(flat_template());
    fixture
}

/// Spawns the root tree with two nested children: seven live entities.
fn spawn_tree(world: &mut World, fixture: &Fixture) -> Option<SceneTreeSpawn> {
    let scene = fixture.template(guid(4))?;
    spawn_nested_typed(
        world,
        scene,
        root_plan(3),
        fixture,
        NestedSpawnLimits::default(),
    )
    .ok()
}

fn spawn_flat(world: &mut World, scene: &SceneTemplate) -> Option<SceneSpawn> {
    spawn_typed_plan(world, &scene.plan, root_plan(scene.entity_count())).ok()
}

fn take_ok<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "expected Ok, got {:?}", result.err());
    result.ok()
}

fn take_err<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<E> {
    assert!(result.is_err(), "expected Err, got Ok");
    result.err()
}

fn marker(world: &World, entity: Entity) -> u32 {
    world
        .get::<Marker>(entity)
        .map_or(u32::MAX, |value| value.0)
}

fn health(world: &World, entity: Entity) -> Option<u32> {
    world.get::<Health>(entity).map(|value| value.0)
}

fn id_of<T: Component>(world: &World) -> Option<ComponentId> {
    let id = world.components().id_of::<T>();
    assert!(id.is_some(), "component type must be registered");
    id
}

fn archetype_of(world: &World, entity: Entity) -> Option<prism_ecs::archetype::ArchetypeId> {
    world
        .entities()
        .location(entity)
        .map(|location| location.archetype_id)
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

/// Derives the next template revision's `Marker` from the current one.
fn bump(world: &World, entity: Entity) -> Result<Marker, MigrateError> {
    world
        .get::<Marker>(entity)
        .map(|old| Marker(old.0 + 1))
        .ok_or(MigrateError::new(1))
}

fn node(spawn: &SceneSpawn, index: u32) -> Option<Entity> {
    spawn.resolve(local(index))
}

#[test]
fn in_place_update_preserves_entity_identity() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    assert_eq!(world.entity_count(), 2);
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let Some(child) = node(&spawn, 1) else {
        return;
    };
    assert_eq!(marker(&world, root), 10);
    assert_eq!(marker(&world, child), 11);

    // An external subsystem keeps the handles in its own table.
    let external = [root, child];
    let identities = [root.to_bits(), child.to_bits()];

    let Some(root_layout) = live_layout(&world, &spawn, local(0)) else {
        return;
    };
    let Some(child_layout) = live_layout(&world, &spawn, local(1)) else {
        return;
    };
    assert_eq!(root_layout.components(), &[marker_id_or_zero(&world)]);
    assert!(child_layout.pairs().is_some_and(|pairs| !pairs.is_empty()));

    let update = TypedUpdate::new()
        .with_replace(root_layout, bump)
        .with_replace(child_layout, bump);
    let Some(outcome) = take_ok(update_instance_in_place(&mut world, &spawn, update)) else {
        return;
    };

    assert_eq!(outcome.slots.len(), 2);
    assert_eq!(outcome.archetype_moved, 0);
    for (index, detail) in outcome.slots.iter().enumerate() {
        assert_eq!(detail.class, SlotClass::InPlace);
        assert_eq!(detail.entity.to_bits(), identities[index]);
        assert_eq!(detail.archetype_before, detail.archetype_after);
        assert_eq!(detail.rewritten, 1);
    }
    // Component values follow the new revision.
    assert_eq!(marker(&world, root), 11);
    assert_eq!(marker(&world, child), 12);
    // The stored handles still address the same live entities.
    assert_eq!(marker(&world, external[0]), 11);
    assert_eq!(marker(&world, external[1]), 12);
    assert_eq!(world.entity_count(), 2);
}

fn marker_id_or_zero(world: &World) -> ComponentId {
    world
        .components()
        .id_of::<Marker>()
        .unwrap_or(ComponentId::new(0))
}

#[test]
fn in_place_update_refuses_component_set_change() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let _ = world.register_component::<Health>();
    let Some(marker_id) = id_of::<Marker>(&world) else {
        return;
    };
    let Some(health_id) = id_of::<Health>(&world) else {
        return;
    };
    let before_count = world.entity_count();
    let before_value = marker(&world, root);

    let layout = SlotLayout::new(local(0), [marker_id, health_id]);
    let update = TypedUpdate::new().with(SlotUpdate::new(layout, |_, _| Ok(Vec::new())));
    let Some(error) = take_err(update_instance_in_place(&mut world, &spawn, update)) else {
        return;
    };
    assert_eq!(
        error,
        EntityUpdateError::ComponentSetMismatch {
            local: local(0),
            missing: vec![health_id],
            unexpected: Vec::new(),
        }
    );
    assert_eq!(marker(&world, root), before_value);
    assert_eq!(health(&world, root), None);
    assert_eq!(world.entity_count(), before_count);
}

#[test]
fn in_place_update_refuses_archetype_variant_change() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let Some(child) = node(&spawn, 1) else {
        return;
    };
    assert_eq!(marker(&world, child), 11);
    let before_count = world.entity_count();
    let identity = child.to_bits();
    let Some(marker_id) = id_of::<Marker>(&world) else {
        return;
    };

    // Same component set, different archetype variant: the slot carries a
    // ChildOf pair, and pairs are part of archetype identity.
    let layout = SlotLayout::new(local(1), [marker_id]).with_pairs([]);
    let update = TypedUpdate::new().with(SlotUpdate::new(layout, |_, _| Ok(Vec::new())));
    let Some(error) = take_err(update_instance_in_place(&mut world, &spawn, update)) else {
        return;
    };
    assert!(matches!(
        &error,
        EntityUpdateError::ArchetypeMismatch { .. }
    ));
    let EntityUpdateError::ArchetypeMismatch {
        local: slot,
        expected,
        actual,
    } = error
    else {
        return;
    };
    assert_eq!(slot, local(1));
    assert!(expected.is_empty());
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].1, root);
    assert_eq!(child.to_bits(), identity);
    assert_eq!(marker(&world, child), 11);
    assert_eq!(world.entity_count(), before_count);
}

#[test]
fn migration_derives_new_component_values() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let identity = root.to_bits();
    let _ = world.register_component::<Health>();
    let Some(marker_id) = id_of::<Marker>(&world) else {
        return;
    };
    let Some(health_id) = id_of::<Health>(&world) else {
        return;
    };

    let layout = SlotLayout::new(local(0), [marker_id, health_id]);
    let prepare = |world: &World, entity: Entity| -> Result<Vec<ComponentWrite>, MigrateError> {
        let old = world
            .get::<Marker>(entity)
            .copied()
            .ok_or(MigrateError::new(1))?;
        let writes = vec![
            ComponentWrite::insert(world, Marker(old.0 + 5))
                .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?,
            ComponentWrite::insert(world, Health(old.0 * 2))
                .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?,
        ];
        Ok(writes)
    };
    let update = TypedUpdate::new().with(SlotUpdate::new(layout, prepare));
    let Some(outcome) = take_ok(migrate_instance(&mut world, &spawn, update)) else {
        return;
    };

    assert_eq!(outcome.slots.len(), 1);
    assert_eq!(outcome.archetype_moved, 1);
    let detail = &outcome.slots[0];
    assert_eq!(detail.class, SlotClass::Migrated);
    assert_eq!(detail.entity.to_bits(), identity);
    assert_ne!(detail.archetype_before, detail.archetype_after);
    assert_eq!(detail.rewritten, 2);
    // The identity survived the layout change and the derived values landed.
    assert_eq!(marker(&world, root), 15);
    assert_eq!(health(&world, root), Some(20));
    assert_eq!(world.entity_count(), 2);
}

#[test]
fn migration_failure_leaves_the_world_untouched() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let Some(child) = node(&spawn, 1) else {
        return;
    };
    let identities = [root.to_bits(), child.to_bits()];
    let _ = world.register_component::<Health>();
    let Some(root_layout) = live_layout(&world, &spawn, local(0)) else {
        return;
    };
    let Some(marker_id) = id_of::<Marker>(&world) else {
        return;
    };
    let Some(health_id) = id_of::<Health>(&world) else {
        return;
    };
    let before_count = world.entity_count();
    let before_archetypes = [archetype_of(&world, root), archetype_of(&world, child)];
    let leaks_before = abandoned_nested_stage_leaks().stages;

    // Slot 0 would succeed; slot 1 refuses, so slot 0 must not be written.
    let second = SlotLayout::new(local(1), [marker_id, health_id]);
    let update = TypedUpdate::new()
        .with_replace(root_layout, bump)
        .with(SlotUpdate::new(second, |_, _| Err(MigrateError::new(7))));
    let Some(error) = take_err(migrate_instance(&mut world, &spawn, update)) else {
        return;
    };
    assert_eq!(
        error,
        EntityUpdateError::MigrationFailed {
            local: local(1),
            code: 7,
        }
    );
    assert_eq!(marker(&world, root), 10);
    assert_eq!(marker(&world, child), 11);
    assert_eq!(health(&world, root), None);
    assert_eq!(root.to_bits(), identities[0]);
    assert_eq!(child.to_bits(), identities[1]);
    assert_eq!(world.entity_count(), before_count);
    assert_eq!(
        [archetype_of(&world, root), archetype_of(&world, child)],
        before_archetypes
    );
    assert_eq!(
        abandoned_nested_stage_leaks().stages,
        leaks_before,
        "a refused migration must not leave a stage behind"
    );
}

#[test]
fn tree_update_reports_in_place_migrated_and_rebuilt() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    assert_eq!(world.entity_count(), 7);
    assert_eq!(tree.children.len(), 2);
    assert_eq!(tree.children[0].slot_root, local(1));
    assert_eq!(tree.children[1].slot_root, local(2));

    let Some(root_zero) = node(&tree.root, 0) else {
        return;
    };
    let Some(root_two) = node(&tree.root, 2) else {
        return;
    };
    let Some(child_a) = node(&tree.children[0].tree.root, 0) else {
        return;
    };
    let Some(child_b_root) = tree.children[1].tree.root.root else {
        return;
    };
    let old_child_b_entities = tree_entities(&tree.children[1].tree);
    assert_eq!(old_child_b_entities.len(), 2);
    let identities = [root_zero.to_bits(), child_a.to_bits()];
    let leaks_before = abandoned_nested_stage_leaks();

    let _ = world.register_component::<Health>();
    let Some(root_layout) = live_layout(&world, &tree.root, local(0)) else {
        return;
    };
    let Some(child_a_layout) = live_layout(&world, &tree.children[0].tree.root, local(0)) else {
        return;
    };
    assert!(child_a_layout
        .pairs()
        .is_some_and(|pairs| !pairs.is_empty()));
    let Some(health_id) = id_of::<Health>(&world) else {
        return;
    };
    // The migration target is the live layout plus the component the new
    // template revision introduces; the pinned pairs keep the archetype
    // variant (and therefore the parent) fixed.
    let child_a_target = child_a_layout.clone().with_component(health_id);

    let request = UpdateRequest::new()
        .with(UpdateCandidate::update(
            Vec::<LocalEntityId>::new(),
            TypedUpdate::new().with_replace(root_layout, bump),
            vec![local(1), local(2)],
        ))
        .with(UpdateCandidate::update(
            vec![local(1)],
            TypedUpdate::new().with(SlotUpdate::new(
                child_a_target,
                |world: &World, entity: Entity| -> Result<Vec<ComponentWrite>, MigrateError> {
                    let old = world
                        .get::<Marker>(entity)
                        .copied()
                        .ok_or(MigrateError::new(3))?;
                    let bumped = ComponentWrite::insert(world, Marker(old.0 + 1))
                        .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?;
                    let health = ComponentWrite::insert(world, Health(old.0 + 100))
                        .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?;
                    Ok(vec![bumped, health])
                },
            )),
            Vec::<LocalEntityId>::new(),
        ))
        .with(UpdateCandidate::rebuild(vec![local(2)], guid(5)));

    let result = update_scene_tree(
        &mut world,
        tree,
        request,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some((tree, report)) = take_ok(result) else {
        return;
    };

    assert_eq!(report.trees.len(), 3);
    assert_eq!(report.in_place, 1);
    assert_eq!(report.migrated, 1);
    assert_eq!(report.rebuilt, 1);
    assert_eq!(report.counted(UpdateClass::InPlace), 1);
    assert_eq!(report.counted(UpdateClass::Migrated), 1);
    assert_eq!(report.counted(UpdateClass::Rebuilt), 1);
    assert_eq!(report.in_place_slots, 1);
    assert_eq!(report.migrated_slots, 1);
    assert_eq!(report.total_slots(), 2);
    assert!(!report.is_empty());

    let Some(root_detail) = report.detail(&[]) else {
        return;
    };
    assert_eq!(root_detail.class, UpdateClass::InPlace);
    assert!(root_detail.class.is_identity_preserving());
    assert_eq!(root_detail.slots.len(), 1);
    let Some(child_a_detail) = report.detail(&[local(1)]) else {
        return;
    };
    assert_eq!(child_a_detail.class, UpdateClass::Migrated);
    assert_eq!(child_a_detail.slots.len(), 1);
    assert_eq!(child_a_detail.slots[0].rewritten, 2);
    assert_eq!(child_a_detail.slots[0].class, SlotClass::Migrated);
    let Some(child_b_detail) = report.detail(&[local(2)]) else {
        return;
    };
    assert_eq!(child_b_detail.class, UpdateClass::Rebuilt);
    assert!(!child_b_detail.class.is_identity_preserving());
    assert!(child_b_detail.slots.is_empty());
    assert_eq!(child_b_detail.instances, 1);
    assert_eq!(child_b_detail.template, Some(guid(5)));

    // Identity survives, bit for bit, in the two updated subtrees.
    assert_eq!(tree.root.root.map(Entity::to_bits), Some(identities[0]));
    assert_eq!(
        node(&tree.root, 2).map(Entity::to_bits),
        Some(root_two.to_bits())
    );
    assert_eq!(
        node(&tree.children[0].tree.root, 0).map(Entity::to_bits),
        Some(identities[1])
    );
    assert_eq!(marker(&world, root_zero), 11);
    assert_eq!(marker(&world, child_a), 11);
    assert_eq!(health(&world, child_a), Some(110));

    // The rebuilt subtree went through the stage/commit path: its old entities
    // are retired and its new root reattaches to the surviving parent.
    for entity in old_child_b_entities {
        assert!(
            !world.contains(entity),
            "the retired subtree must be despawned"
        );
    }
    let Some(new_child_b) = tree.children[1].tree.root.root else {
        return;
    };
    assert_ne!(new_child_b.to_bits(), child_b_root.to_bits());
    assert!(world.contains(new_child_b));
    assert_eq!(
        world.relation_targets::<ChildOf>(new_child_b).to_vec(),
        vec![root_two],
        "the replacement root must hang off the surviving parent entity"
    );
    assert_eq!(marker(&world, new_child_b), 10);
    // 3 root entities + 2 migrated child entities + 1 rebuilt child entity.
    assert_eq!(world.entity_count(), 6);
    assert_eq!(tree.instance_count(), 3);
    assert_eq!(
        abandoned_nested_stage_leaks().stages,
        leaks_before.stages,
        "a committed batch must not leak a stage"
    );
    assert_eq!(
        abandoned_nested_stage_leaks().instances,
        leaks_before.instances
    );
}

#[test]
fn tree_update_refuses_a_deeper_structure_than_the_live_tree() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    assert_eq!(world.entity_count(), 7);
    let entities = tree_entities(&tree);
    assert_eq!(entities.len(), 7);
    let root_identity = tree.root.root.map(Entity::to_bits);
    let Some(root_zero) = node(&tree.root, 0) else {
        return;
    };
    let Some(root_layout) = live_layout(&world, &tree.root, local(0)) else {
        return;
    };

    // The live root owns child slots 1 and 2; declaring a third is the
    // recursive form of "this candidate expects one more level of nesting".
    let request = UpdateRequest::new().with(UpdateCandidate::update(
        Vec::<LocalEntityId>::new(),
        TypedUpdate::new().with_replace(root_layout, bump),
        vec![local(1), local(2), local(3)],
    ));
    let result = update_scene_tree(
        &mut world,
        tree,
        request,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some(failure) = take_err(result) else {
        return;
    };
    assert!(matches!(
        &failure,
        EntityUpdateFailure::Refused {
            cause: EntityUpdateError::NestedStructureMismatch { .. },
            ..
        }
    ));
    let EntityUpdateFailure::Refused { cause, previous } = failure else {
        return;
    };
    assert_eq!(
        cause,
        EntityUpdateError::NestedStructureMismatch {
            path: Vec::new(),
            expected: vec![local(1), local(2), local(3)],
            actual: vec![local(1), local(2)],
        }
    );
    // The refusal handed the untouched tree back and wrote nothing.
    assert_eq!(previous.root.root.map(Entity::to_bits), root_identity);
    assert_eq!(tree_entities(&previous), entities);
    assert_eq!(world.entity_count(), 7);
    for entity in entities {
        assert!(world.contains(entity));
    }
    assert_eq!(marker(&world, root_zero), 10);
}

#[test]
fn tree_update_refuses_a_path_below_the_live_depth() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    assert_eq!(world.entity_count(), 7);
    let entities = tree_entities(&tree);
    let Some(child_a_layout) = live_layout(&world, &tree.children[0].tree.root, local(0)) else {
        return;
    };
    assert!(child_a_layout
        .pairs()
        .is_some_and(|pairs| !pairs.is_empty()));

    // Child slot 1 holds template 2, which owns no child slots, so a candidate
    // two levels down addresses a node that does not exist.
    let request = UpdateRequest::new().with(UpdateCandidate::update(
        vec![local(1), local(1)],
        TypedUpdate::new().with_replace(child_a_layout, bump),
        Vec::<LocalEntityId>::new(),
    ));
    let result = update_scene_tree(
        &mut world,
        tree,
        request,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some(failure) = take_err(result) else {
        return;
    };
    assert!(matches!(
        &failure,
        EntityUpdateFailure::Refused {
            cause: EntityUpdateError::MissingNode { .. },
            ..
        }
    ));
    let EntityUpdateFailure::Refused { cause, previous } = failure else {
        return;
    };
    assert_eq!(
        cause,
        EntityUpdateError::MissingNode {
            path: vec![local(1), local(1)],
        }
    );
    assert_eq!(tree_entities(&previous), entities);
    assert_eq!(world.entity_count(), 7);
}

#[test]
fn tree_update_with_same_template_rebuild_uses_replacement_stage() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    assert_eq!(world.entity_count(), 7);
    let Some(parent) = node(&tree.root, 1) else {
        return;
    };
    let old_entities = tree_entities(&tree.children[0].tree);
    assert_eq!(old_entities.len(), 2);
    let leaks_before = abandoned_nested_stage_leaks();

    // Same template identity: the replacement stage replays and retires in one
    // commit, so the shape is unchanged while every entity is new.
    let request = UpdateRequest::new().with(UpdateCandidate::rebuild(vec![local(1)], guid(2)));
    let result = update_scene_tree(
        &mut world,
        tree,
        request,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some((tree, report)) = take_ok(result) else {
        return;
    };
    assert_eq!(report.rebuilt, 1);
    assert_eq!(report.in_place, 0);
    assert_eq!(report.migrated, 0);
    assert_eq!(world.entity_count(), 7);
    for entity in old_entities {
        assert!(
            !world.contains(entity),
            "the replaced subtree must be retired"
        );
    }
    let Some(new_root) = tree.children[0].tree.root.root else {
        return;
    };
    assert!(world.contains(new_root));
    assert_eq!(
        world.relation_targets::<ChildOf>(new_root).to_vec(),
        vec![parent]
    );
    assert_eq!(
        abandoned_nested_stage_leaks().stages,
        leaks_before.stages,
        "the replacement stage must be committed, not abandoned"
    );
}

#[test]
fn empty_request_returns_the_tree_unchanged() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    let entities = tree_entities(&tree);
    let request = UpdateRequest::new();
    assert!(request.is_empty());
    assert_eq!(request.len(), 0);
    let result = update_scene_tree(
        &mut world,
        tree,
        request,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some((tree, report)) = take_ok(result) else {
        return;
    };
    assert!(report.is_empty());
    assert_eq!(report.total_slots(), 0);
    assert_eq!(tree_entities(&tree), entities);
    assert_eq!(world.entity_count(), 7);
}

#[test]
fn candidate_paths_are_validated_before_any_work() {
    let mut world = World::new();
    let fixture = fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    assert_eq!(world.entity_count(), 7);
    let Some(root_layout) = live_layout(&world, &tree.root, local(0)) else {
        return;
    };
    let duplicate = UpdateRequest::new()
        .with(UpdateCandidate::update(
            Vec::<LocalEntityId>::new(),
            TypedUpdate::new().with_replace(root_layout.clone(), bump),
            vec![local(1), local(2)],
        ))
        .with(UpdateCandidate::update(
            Vec::<LocalEntityId>::new(),
            TypedUpdate::new().with_replace(root_layout, bump),
            vec![local(1), local(2)],
        ));
    let result = update_scene_tree(
        &mut world,
        tree,
        duplicate,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some(failure) = take_err(result) else {
        return;
    };
    assert!(matches!(
        &failure,
        EntityUpdateFailure::Refused {
            cause: EntityUpdateError::DuplicatePath { .. },
            ..
        }
    ));
    assert_eq!(world.entity_count(), 7);
    let EntityUpdateFailure::Refused { previous, .. } = failure else {
        return;
    };

    // A rebuild retires its whole subtree, so an update declared inside it is
    // refused before anything is staged.
    let overlapping = UpdateRequest::new()
        .with(UpdateCandidate::rebuild(
            Vec::<LocalEntityId>::new(),
            guid(4),
        ))
        .with(UpdateCandidate::update(
            vec![local(1)],
            TypedUpdate::new(),
            Vec::<LocalEntityId>::new(),
        ));
    let result = update_scene_tree(
        &mut world,
        *previous,
        overlapping,
        &fixture,
        NestedSpawnLimits::default(),
    );
    let Some(failure) = take_err(result) else {
        return;
    };
    let EntityUpdateFailure::Refused { cause, .. } = failure else {
        return;
    };
    assert_eq!(
        cause,
        EntityUpdateError::OverlappingCandidates {
            path: vec![local(1)],
        }
    );
    assert_eq!(world.entity_count(), 7);
}

#[test]
fn migration_without_a_registered_type_is_refused() {
    let mut world = World::new();
    let scene = flat_template();
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let Some(root) = node(&spawn, 0) else {
        return;
    };
    let Some(layout) = live_layout(&world, &spawn, local(0)) else {
        return;
    };
    let before_count = world.entity_count();

    // `Health` was never registered: the write cannot be matched to a
    // ComponentId, so the slot's migration reports an unregistered type.
    let update = TypedUpdate::new().with(SlotUpdate::new(
        layout,
        |world: &World, _entity: Entity| -> Result<Vec<ComponentWrite>, MigrateError> {
            let write = ComponentWrite::insert(world, Health(1))
                .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?;
            Ok(vec![write])
        },
    ));
    let Some(error) = take_err(migrate_instance(&mut world, &spawn, update)) else {
        return;
    };
    assert_eq!(
        error,
        EntityUpdateError::MigrationFailed {
            local: local(0),
            code: MigrateError::UNREGISTERED,
        }
    );
    assert_eq!(marker(&world, root), 10);
    assert_eq!(world.entity_count(), before_count);
}
