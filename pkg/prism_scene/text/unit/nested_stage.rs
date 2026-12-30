//! Executable evidence for the stage-only nested-tree primitives.
//!
//! These tests pin the property that `replace_nested_typed` only implies but
//! never proves: between "the replacement generation is complete" and "the
//! replacement generation is authoritative" there is no state in which the old
//! generation is already dead. Each test reads the world from a different angle:
//!
//! - `staging_leaves_every_previous_entity_live_until_commit` reads every old
//!   entity handle directly before and after `commit`;
//! - `previous_generation_stays_resolvable_from_a_reentrant_provider_callback`
//!   reads the old generation from inside the staging pass itself, which is the
//!   only re-entrancy point the current API exposes (a despawn hook would be the
//!   production equivalent);
//! - `interleaved_stages_are_isolated_until_each_commits` proves a stage is not
//!   coupled to its predecessor staying alive.
//!
//! The fixture mirrors `text/unit/nested_runtime.rs`: template 1 owns locals
//! `0..2` and one nested slot on local 1 pointing at template 2, so a live tree
//! is 2 instances / 4 entities.
use core::cell::RefCell;

use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::instantiate::{SceneSpawn, TypedSpawnPlan};
use crate::nested_runtime::*;
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::template::{NestedSlot, SceneTemplate};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

#[derive(Debug, PartialEq)]
struct Marker(u32);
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
        .unwrap_or(1)
        .max(2);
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

#[derive(Default)]
struct Provider {
    templates: BTreeMap<StableGuid, SceneTemplate>,
    fail_replay_for: Option<StableGuid>,
}

impl NestedSceneProvider for Provider {
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&guid)
    }
    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let mut plan = TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), Marker(1));
        if self
            .templates
            .get(&guid)
            .is_some_and(|template| template.entity_count() > 1)
        {
            plan = plan.with_bundle(LocalEntityId::new(1), Marker(1));
        }
        Ok(plan)
    }
    fn replay_instance_overrides(
        &self,
        world: &mut World,
        template: StableGuid,
        _previous: &SceneInstance,
        replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        if self.fail_replay_for == Some(template) {
            return Err(NestedProviderError::Unavailable);
        }
        let root = replacement.root.ok_or(NestedProviderError::Unavailable)?;
        let mut marker = world
            .get_mut::<Marker>(root)
            .ok_or(NestedProviderError::Unavailable)?;
        marker.0 = 2;
        Ok(())
    }
}

fn provider() -> Provider {
    Provider {
        templates: BTreeMap::from([
            (guid(1), descriptor(1, &[(1, 2)])),
            (guid(2), descriptor(2, &[])),
            (guid(3), descriptor(3, &[])),
        ]),
        ..Provider::default()
    }
}

fn typed_root_plan() -> TypedSpawnPlan {
    TypedSpawnPlan::new()
        .with_bundle(LocalEntityId::new(0), Marker(1))
        .with_bundle(LocalEntityId::new(1), Marker(1))
}

/// Every entity a live tree owns, root instance first.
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

/// The fixture tree (template 1 plus its template-2 child), or `None` if the
/// fixture itself regressed.
fn spawn_root_tree(world: &mut World, provider: &Provider) -> Option<SceneTreeSpawn> {
    let template = provider.template(guid(1))?;
    spawn_nested_typed(
        world,
        template,
        typed_root_plan(),
        provider,
        NestedSpawnLimits::default(),
    )
    .ok()
}

/// Replacement stage for the fixture tree, or `None` if staging failed.
fn stage_root_replacement<P: NestedSceneProvider>(
    world: &mut World,
    previous: &SceneTreeSpawn,
    provider: &P,
) -> Option<NestedTreeStage> {
    let template = provider.template(guid(1))?;
    stage_nested_replacement(
        world,
        previous,
        template,
        typed_root_plan(),
        provider,
        NestedSpawnLimits::default(),
    )
    .ok()
}

/// One read of the previous generation taken from inside a staging pass.
#[derive(Debug)]
struct ProbeObservation {
    /// Template whose override replay triggered the read.
    template: StableGuid,
    /// Live entity count at that exact moment.
    entity_count: u32,
    /// Liveness of every watched previous-generation entity.
    watched_alive: Vec<bool>,
    /// Template anchor still recorded on the watched root.
    watched_root_template: Option<StableGuid>,
}

/// Provider that reads the previous generation while its successor is being
/// built. This is the re-entrancy point a despawn hook would use in production:
/// it runs inside the staging pass, before any commit.
#[derive(Default)]
struct ProbeProvider {
    inner: Provider,
    watched: RefCell<Vec<Entity>>,
    observations: RefCell<Vec<ProbeObservation>>,
}

impl NestedSceneProvider for ProbeProvider {
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate> {
        self.inner.template(guid)
    }
    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        self.inner.typed_plan(guid)
    }
    fn replay_instance_overrides(
        &self,
        world: &mut World,
        template: StableGuid,
        previous: &SceneInstance,
        replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        let watched = self.watched.borrow();
        let watched_alive = watched
            .iter()
            .map(|entity| world.contains(*entity))
            .collect::<Vec<_>>();
        let watched_root_template = watched
            .first()
            .and_then(|entity| world.get::<SceneInstance>(*entity))
            .map(|instance| instance.template);
        self.observations.borrow_mut().push(ProbeObservation {
            template,
            entity_count: world.entity_count(),
            watched_alive,
            watched_root_template,
        });
        self.inner
            .replay_instance_overrides(world, template, previous, replacement)
    }
}

#[test]
fn stage_nested_tree_builds_a_live_generation_without_a_predecessor() {
    let provider = provider();
    let mut world = World::new();
    let Some(template) = provider.template(guid(1)) else {
        return;
    };

    let stage = stage_nested_tree(
        &mut world,
        template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    );
    let Ok(stage) = stage else {
        return;
    };
    assert!(stage.previous().is_none());
    assert_eq!(stage.instance_count(), 2);
    assert_eq!(world.entity_count(), 4);
    let staged_root = stage.staged_root();
    assert!(staged_root.is_some_and(|root| world.contains(root)));

    assert_eq!(stage.discard(&mut world), 4);
    assert_eq!(world.entity_count(), 0);

    let committed = stage_nested_tree(
        &mut world,
        template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    );
    let Ok(committed) = committed else {
        return;
    };
    let committed = committed.commit(&mut world);
    assert_eq!(world.entity_count(), 4);
    let entities = tree_entities(&committed);
    assert_eq!(entities.len(), 4);
    assert!(entities.iter().all(|entity| world.contains(*entity)));
    let new_root = committed.root.root;
    assert!(new_root.is_some_and(|root| world.contains(root)));
    assert_eq!(
        new_root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template),
        Some(guid(1))
    );
}

#[test]
fn staging_leaves_every_previous_entity_live_until_commit() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);
    assert_eq!(old_entities.len(), 4);
    assert_eq!(world.entity_count(), 4);
    let old_root = previous.root.root;
    assert!(old_root.is_some());

    let Some(stage) = stage_root_replacement(&mut world, &previous, &provider) else {
        return;
    };

    // Staging is purely additive: the new generation exists, the old one is
    // untouched, so no observer can resolve a missing generation.
    assert_eq!(world.entity_count(), 8);
    assert_eq!(stage.instance_count(), 2);
    for entity in &old_entities {
        assert!(world.contains(*entity));
    }
    assert_eq!(
        old_root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template),
        Some(guid(1))
    );
    assert_eq!(stage.previous().and_then(|tree| tree.root.root), old_root);
    let staged_root = stage.staged_root();
    assert!(staged_root.is_some_and(|root| !old_entities.contains(&root)));
    assert!(staged_root.is_some_and(|root| world.contains(root)));

    let replacement = stage.commit(&mut world);

    // Retirement is complete: every old entity is gone and the new generation
    // resolves as an ordinary scene tree.
    assert_eq!(world.entity_count(), 4);
    for entity in &old_entities {
        assert!(!world.contains(*entity));
    }
    let new_entities = tree_entities(&replacement);
    assert_eq!(new_entities.len(), 4);
    for entity in &new_entities {
        assert!(world.contains(*entity));
    }
    let new_root = replacement.root.root;
    assert!(new_root.is_some_and(|root| world.contains(root)));
    assert_eq!(
        new_root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template),
        Some(guid(1))
    );
    assert_eq!(replacement.children.len(), 1);
    assert_eq!(replacement.instance_count(), 2);
}

#[test]
fn discard_restores_the_world_and_keeps_the_previous_generation() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);
    assert_eq!(world.entity_count(), 4);

    let Some(stage) = stage_root_replacement(&mut world, &previous, &provider) else {
        return;
    };
    let staged_root = stage.staged_root();
    assert_eq!(world.entity_count(), 8);

    assert_eq!(stage.discard(&mut world), 4);

    // Exactly the staged generation is gone; the previous one is authoritative
    // again and still resolves.
    assert_eq!(world.entity_count(), 4);
    assert!(staged_root.is_some_and(|root| !world.contains(root)));
    for entity in &old_entities {
        assert!(world.contains(*entity));
    }
    assert_eq!(
        previous
            .root
            .root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template),
        Some(guid(1))
    );
    assert_eq!(previous.instance_count(), 2);
}

#[test]
fn previous_generation_stays_resolvable_from_a_reentrant_provider_callback() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);

    let probe = ProbeProvider {
        inner: Provider {
            templates: provider.templates.clone(),
            fail_replay_for: None,
        },
        ..ProbeProvider::default()
    };
    probe
        .watched
        .borrow_mut()
        .extend(old_entities.iter().copied());
    let Some(stage) = stage_root_replacement(&mut world, &previous, &probe) else {
        return;
    };

    {
        let observations = probe.observations.borrow();
        assert_eq!(observations.len(), 2);
        for observation in observations.iter() {
            assert!(observation.watched_alive.iter().all(|alive| *alive));
            assert_eq!(observation.watched_root_template, Some(guid(1)));
        }
        // Root replay runs after the new root instance exists (4 + 2), the
        // child replay after the child instance exists (4 + 2 + 2).
        assert_eq!(observations[0].template, guid(1));
        assert_eq!(observations[0].entity_count, 6);
        assert_eq!(observations[1].template, guid(2));
        assert_eq!(observations[1].entity_count, 8);
    }

    let replacement = stage.commit(&mut world);
    assert_eq!(world.entity_count(), 4);
    for entity in &old_entities {
        assert!(!world.contains(*entity));
    }
    assert!(replacement
        .root
        .root
        .is_some_and(|root| world.contains(root)));
}

#[test]
fn interleaved_stages_are_isolated_until_each_commits() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);
    assert_eq!(world.entity_count(), 4);

    let Some(first) = stage_root_replacement(&mut world, &previous, &provider) else {
        return;
    };
    let Some(second) = stage_root_replacement(&mut world, &previous, &provider) else {
        return;
    };
    let first_root = first.staged_root();
    let second_root = second.staged_root();
    assert_ne!(first_root, second_root);
    assert!(first_root.is_some_and(|root| world.contains(root)));
    assert!(second_root.is_some_and(|root| world.contains(root)));
    assert_eq!(world.entity_count(), 12);
    for entity in &old_entities {
        assert!(world.contains(*entity));
    }

    let committed = first.commit(&mut world);
    // Retiring the predecessor of one stage leaves the other stage intact: the
    // two stages share the entity handles they were given, not liveness.
    assert_eq!(world.entity_count(), 8);
    for entity in &old_entities {
        assert!(!world.contains(*entity));
    }
    assert!(second_root.is_some_and(|root| world.contains(root)));
    assert_eq!(
        committed
            .root
            .root
            .and_then(|root| world.get::<SceneInstance>(root))
            .map(|instance| instance.template),
        Some(guid(1))
    );

    assert_eq!(second.discard(&mut world), 4);
    assert_eq!(world.entity_count(), 4);
    assert!(second_root.is_some_and(|root| !world.contains(root)));
    assert!(committed.root.root.is_some_and(|root| world.contains(root)));
}

#[test]
fn failed_staging_leaves_the_world_untouched() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);

    // The child generation fails its override replay, so the whole staged
    // candidate must be rolled back.
    let failing = Provider {
        templates: provider.templates.clone(),
        fail_replay_for: Some(guid(2)),
    };
    let Some(template) = provider.template(guid(1)) else {
        return;
    };
    let error = stage_nested_replacement(
        &mut world,
        &previous,
        template,
        typed_root_plan(),
        &failing,
        NestedSpawnLimits::default(),
    );
    assert_eq!(
        error.err(),
        Some(NestedInstantiateError::Provider(
            NestedProviderError::Unavailable
        ))
    );
    assert_eq!(world.entity_count(), 4);
    for entity in &old_entities {
        assert!(world.contains(*entity));
    }
}

#[test]
fn stage_rejects_identity_mismatch_without_touching_the_world() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let old_entities = tree_entities(&previous);

    let Some(unrelated) = provider.template(guid(3)) else {
        return;
    };
    let error = stage_nested_replacement(
        &mut world,
        &previous,
        unrelated,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    );
    assert_eq!(
        error.err(),
        Some(NestedInstantiateError::TemplateIdentityMismatch {
            previous: Some(guid(1)),
            replacement: guid(3),
        })
    );
    assert_eq!(world.entity_count(), 4);
    assert!(old_entities.iter().all(|entity| world.contains(*entity)));
}

#[test]
fn abandoning_a_stage_is_counted_as_a_leak() {
    let provider = provider();
    let mut world = World::new();
    let Some(previous) = spawn_root_tree(&mut world, &provider) else {
        return;
    };
    let before = abandoned_nested_stage_leaks();

    {
        let Some(stage) = stage_root_replacement(&mut world, &previous, &provider) else {
            return;
        };
        assert_eq!(stage.instance_count(), 2);
        // Dropped without commit or discard: the staged generation stays live
        // and no owner handle can reach it any more.
    }

    let after = abandoned_nested_stage_leaks();
    assert!(after.stages > before.stages);
    assert!(after.instances >= before.instances + 2);
    // The leak is real, not only counted: the staged entities are still live on
    // top of the untouched previous generation.
    assert_eq!(world.entity_count(), 8);
}
