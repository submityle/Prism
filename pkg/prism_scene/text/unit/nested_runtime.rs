//! Unit tests for the `nested_runtime` module (migrated from `src/nested_runtime.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/nested_runtime.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::{LocalEntityId, PersistentId};
use crate::instance::SceneInstance;
use crate::instantiate::{SceneSpawn, TypedSpawnPlan};
use crate::nested_runtime::*;
use crate::overrides::{ArchetypeSignature, ComponentTypeId, OverrideValue, PropertyOverride};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::template::NestedSlot;
use crate::template::SceneTemplate;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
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
    template.validate().unwrap();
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

#[test]
fn replacement_stages_complete_tree_preserves_metadata_and_retires_old_tree() {
    let provider = provider();
    let template = provider.template(guid(1)).unwrap();
    let mut world = World::new();
    let previous = spawn_nested_typed(
        &mut world,
        template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let old_root = previous.root.root.unwrap();
    let old_child = previous.children[0].tree.root.root.unwrap();
    {
        let mut instance = world.get_mut::<SceneInstance>(old_root).unwrap();
        instance.persistent = Some(PersistentId::from_u128(0xabc));
        instance.tier = ResidencyTier::Proxy;
        instance.overrides_mut().set_property(PropertyOverride::new(
            LocalEntityId::new(0),
            ComponentTypeId::from_raw(0xdef),
            FieldPath::parse("value").unwrap(),
            OverrideValue::I64(7),
        ));
    }
    let replacement = replace_nested_typed(
        &mut world,
        previous,
        template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let new_root = replacement.root.root.unwrap();
    let new_child = replacement.children[0].tree.root.root.unwrap();
    assert_ne!(old_root, new_root);
    assert_ne!(old_child, new_child);
    assert!(!world.contains(old_root));
    assert!(!world.contains(old_child));
    assert_eq!(world.get::<Marker>(new_root).unwrap().0, 2);
    assert_eq!(world.get::<Marker>(new_child).unwrap().0, 2);
    let instance = world.get::<SceneInstance>(new_root).unwrap();
    assert_eq!(instance.persistent, Some(PersistentId::from_u128(0xabc)));
    assert_eq!(instance.tier, ResidencyTier::Proxy);
    assert_eq!(instance.overrides().unwrap().properties().len(), 1);
    assert_eq!(world.entity_count(), 4);
}

#[test]
fn replacement_replay_failure_keeps_old_tree_and_returns_ownership() {
    let provider = provider();
    let template = provider.template(guid(1)).unwrap().clone();
    let mut world = World::new();
    let previous = spawn_nested_typed(
        &mut world,
        &template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let old_root = previous.root.root.unwrap();
    let old_child = previous.children[0].tree.root.root.unwrap();
    let failing = Provider {
        templates: provider.templates.clone(),
        fail_replay_for: Some(guid(2)),
    };
    let error = replace_nested_typed(
        &mut world,
        previous,
        &template,
        typed_root_plan(),
        &failing,
        NestedSpawnLimits::default(),
    )
    .unwrap_err();
    assert_eq!(
        error.cause,
        NestedInstantiateError::Provider(NestedProviderError::Unavailable)
    );
    assert!(world.contains(old_root));
    assert!(world.contains(old_child));
    assert_eq!(world.entity_count(), 4);
    let retry = replace_nested_typed(
        &mut world,
        *error.previous,
        &template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    assert_eq!(world.entity_count(), 4);
    assert!(world.contains(retry.root.root.unwrap()));
}

#[test]
fn invalidation_batch_reloads_matching_roots_and_leaves_unrelated_roots_untouched() {
    let provider = provider();
    let root_template = provider.template(guid(1)).unwrap();
    let other_template = provider.template(guid(3)).unwrap();
    let mut world = World::new();
    let root = spawn_nested_typed(
        &mut world,
        root_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let other = spawn_nested_typed(
        &mut world,
        other_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let old_root = root.root.root.unwrap();
    let old_other = other.root.root.unwrap();

    let replacements = reload_invalidated_nested_trees(
        &mut world,
        vec![root, other],
        &[guid(1)],
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();

    assert_eq!(replacements.len(), 2);
    assert_ne!(replacements[0].root.root.unwrap(), old_root);
    assert_eq!(replacements[1].root.root.unwrap(), old_other);
    assert!(!world.contains(old_root));
    assert!(world.contains(old_other));
    assert_eq!(world.entity_count(), 6);
}

#[test]
fn empty_invalidation_preserves_tree_ownership_and_world() {
    let provider = provider();
    let root_template = provider.template(guid(1)).unwrap();
    let mut world = World::new();
    let tree = spawn_nested_typed(
        &mut world,
        root_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let root = tree.root.root.unwrap();

    let trees = reload_invalidated_nested_trees(
        &mut world,
        vec![tree],
        &[],
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();

    assert_eq!(trees.len(), 1);
    assert_eq!(trees[0].root.root, Some(root));
    assert!(world.contains(root));
    assert_eq!(world.entity_count(), 4);
}

#[test]
fn invalidation_batch_failure_returns_all_old_trees_and_discards_candidates() {
    let provider = provider();
    let root_template = provider.template(guid(1)).unwrap().clone();
    let other_template = provider.template(guid(3)).unwrap().clone();
    let mut world = World::new();
    let root = spawn_nested_typed(
        &mut world,
        &root_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let other = spawn_nested_typed(
        &mut world,
        &other_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let old_roots = [root.root.root.unwrap(), other.root.root.unwrap()];
    let failing = Provider {
        templates: provider.templates.clone(),
        // The first candidate (template 1 plus its child) stages fully;
        // fail only while staging the second top-level candidate.
        fail_replay_for: Some(guid(3)),
    };

    let error = reload_invalidated_nested_trees(
        &mut world,
        vec![root, other],
        &[guid(1), guid(3)],
        &failing,
        NestedSpawnLimits::default(),
    )
    .unwrap_err();

    assert_eq!(error.trees.len(), 2);
    assert_eq!(
        [
            error.trees[0].root.root.unwrap(),
            error.trees[1].root.root.unwrap(),
        ],
        old_roots
    );
    assert!(old_roots.iter().all(|root| world.contains(*root)));
    assert_eq!(world.entity_count(), 6);
}

#[test]
fn invalidation_batch_enforces_one_instance_budget_across_all_candidates() {
    let provider = provider();
    let root_template = provider.template(guid(1)).unwrap().clone();
    let other_template = provider.template(guid(3)).unwrap().clone();
    let mut world = World::new();
    let root = spawn_nested_typed(
        &mut world,
        &root_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let other = spawn_nested_typed(
        &mut world,
        &other_template,
        typed_root_plan(),
        &provider,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    let old_roots = [root.root.root.unwrap(), other.root.root.unwrap()];

    let error = reload_invalidated_nested_trees(
        &mut world,
        vec![root, other],
        &[guid(1), guid(3)],
        &provider,
        NestedSpawnLimits {
            max_depth: 64,
            max_instances: 2,
        },
    )
    .unwrap_err();

    assert_eq!(error.cause, NestedInstantiateError::InstanceLimit);
    assert_eq!(error.trees.len(), 2);
    assert_eq!(
        [
            error.trees[0].root.root.unwrap(),
            error.trees[1].root.root.unwrap(),
        ],
        old_roots
    );
    assert!(old_roots.iter().all(|root| world.contains(*root)));
    assert_eq!(world.entity_count(), 6);
}
