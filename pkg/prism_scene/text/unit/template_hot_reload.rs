//! Executable evidence for template hot reload (design §13).
//!
//! The tests pin the four properties the module exists for:
//!
//! 1. **Classification** — a content-only change reloads in place (identity and
//!    entity count survive), a component-set change migrates (same `Entity`,
//!    different layout), a structural change or a rebuild policy respawns the
//!    instance (old entities retired, counts exact).
//! 2. **Zero change on failure** — a plan-stage refusal, a required-component
//!    refusal, a value-source failure and a constructor failure during the
//!    prepare phase all leave the world bit-identical: same entities, same
//!    component values, same `entity_count`, and no growth of
//!    [`abandoned_nested_stage_leaks`].
//! 3. **Budget fail-closed** — each bound refuses the plan when it is one short,
//!    with the world untouched, and the exact cost is accepted.
//! 4. **Determinism** — the same input yields equal plans and equal reports, and
//!    classification follows the instance rather than its position in the batch.

#![cfg(feature = "std")]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_ecs::component::{Component, ComponentId};
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

use crate::entity_update::{ComponentWrite, EntityUpdateError, MigrateError, UpdateClass};
use crate::identity::LocalEntityId;
use crate::instantiate::TypedSpawnPlan;
use crate::nested_runtime::{
    abandoned_nested_stage_leaks, spawn_nested_typed, NestedInstantiateError, NestedProviderError,
    NestedSceneProvider, NestedSpawnLimits, NestedStageLeaks, SceneTreeSpawn,
};
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::template::SceneTemplate;
use crate::template_codec::{decode_template_view, encode_template, TemplateDecodeLimits};
use crate::template_hot_reload::{
    apply_prepared_hot_reload, plan_hot_reload, prepare_hot_reload, reload_template,
    ComponentChangePolicy, LocalDelta, ReloadBudget, ReloadBudgetScope, ReloadFailureKind,
    ReloadPlan, ReloadReject, ReloadRejectReason, ReloadReport, ReloadRequest, ReloadSchema,
    ReloadValues, TemplateVersion, VersionRelation,
};

/// An opaque per-entity marker.
///
/// Its value is the only thing a reload rewrites for an unchanged local, so a
/// bump is observable evidence that the write path actually ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

impl Component for Marker {}

/// A payload component the caller may add or drop between two revisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Health(u32);

impl Component for Health {}

/// A component that requires [`Quiet`] whenever it is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Loud(u32);

impl Component for Loud {}

/// The companion component [`Loud`] pulls in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Quiet(u32);

impl Component for Quiet {}

/// A migrate error code for a component the value source cannot realize.
const UNSUPPORTED_COMPONENT: u32 = 1;
/// A migrate error code for a component type the world has not registered.
const UNREGISTERED_COMPONENT: u32 = 2;

/// Builds a stable identity.
fn guid(seed: u128) -> StableGuid {
    StableGuid::from_u128(seed)
}

/// Builds a template local.
fn local(index: u32) -> LocalEntityId {
    LocalEntityId::new(index)
}

/// Builds a flat, single-archetype template: every local hangs off local 0.
///
/// The plan carries an *empty* archetype signature and no columns: the typed
/// spawner refuses a template whose payload lives in baked columns
/// (`InstantiateError::TypedSpawnRequired`), so a spawnable test template keeps
/// its components in the caller-declared [`ReloadSchema`] instead of its plan.
fn flat(identity: StableGuid, count: u32) -> SceneTemplate {
    let locals: Vec<LocalEntityId> = (0..count).map(local).collect();
    let hierarchy: Vec<(LocalEntityId, LocalEntityId)> =
        (1..count).map(|index| (local(index), local(0))).collect();
    let group = ArchetypeGroup::new(
        ArchetypeSignature::default(),
        locals.into_boxed_slice(),
        Box::new([]),
    );
    let plan = InstantiationPlan {
        entity_count: count,
        groups: Box::new([group]),
        entity_valued_fields: Box::new([]),
        hierarchy: hierarchy.into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    SceneTemplate::new(identity, plan)
}

/// The default constructor set: one [`Marker`] per local.
fn root_plan(count: u32) -> TypedSpawnPlan {
    let mut plan = TypedSpawnPlan::new();
    for index in 0..count {
        plan = plan.with_bundle(local(index), Marker(index + 10));
    }
    plan
}

/// The always-available component identities of one world.
fn registered(world: &World) -> (Option<ComponentId>, Option<ComponentId>) {
    (
        world.components().id_of::<Marker>(),
        world.components().id_of::<Health>(),
    )
}

/// Builds the value source for one world.
fn values(world: &World) -> Values {
    Values {
        marker: world.components().id_of::<Marker>(),
        health: world.components().id_of::<Health>(),
        loud: world.components().id_of::<Loud>(),
    }
}

/// Pushes one typed insert, refusing an unregistered component.
fn push_insert<C: Component>(
    world: &World,
    value: C,
    writes: &mut Vec<ComponentWrite>,
) -> Result<(), MigrateError> {
    match ComponentWrite::insert(world, value) {
        Some(write) => {
            writes.push(write);
            Ok(())
        }
        None => Err(MigrateError::new(UNREGISTERED_COMPONENT)),
    }
}

/// The component values a test reload realizes for one local.
///
/// It refreshes the [`Marker`] of every target local (so even an in-place
/// reload has a visible write), inserts [`Health`] for added components, drops
/// it for removed ones, and inserts [`Loud`] when the schema declared it — which
/// is what exercises the required-component guard.
#[derive(Clone, Copy, Debug, Default)]
struct Values {
    marker: Option<ComponentId>,
    health: Option<ComponentId>,
    loud: Option<ComponentId>,
}

impl ReloadValues for Values {
    fn writes(
        &self,
        world: &World,
        entity: Entity,
        local: LocalEntityId,
        delta: &LocalDelta,
    ) -> Result<Vec<ComponentWrite>, MigrateError> {
        let mut writes: Vec<ComponentWrite> = Vec::new();
        if let Some(marker_id) = self.marker
            && delta.target.binary_search(&marker_id).is_ok()
        {
            let next = world
                .get::<Marker>(entity)
                .map_or(Marker(1), |marker| Marker(marker.0 + 1));
            push_insert(world, next, &mut writes)?;
        }
        for component in delta.added.iter() {
            if Some(*component) == self.health {
                push_insert(world, Health(local.index() + 100), &mut writes)?;
            } else if Some(*component) == self.loud {
                push_insert(world, Loud(1), &mut writes)?;
            } else {
                return Err(MigrateError::new(UNSUPPORTED_COMPONENT));
            }
        }
        for component in delta.removed.iter() {
            if Some(*component) == self.health {
                match ComponentWrite::remove::<Health>(world) {
                    Some(write) => writes.push(write),
                    None => return Err(MigrateError::new(UNREGISTERED_COMPONENT)),
                }
            } else {
                return Err(MigrateError::new(UNSUPPORTED_COMPONENT));
            }
        }
        Ok(writes)
    }
}

/// A template provider whose constructor set can be made to fail on demand.
#[derive(Default)]
struct Fixture {
    templates: BTreeMap<StableGuid, SceneTemplate>,
    /// Refuses constructor sets once this many have already been served.
    fail_after: Option<usize>,
    calls: core::cell::Cell<usize>,
}

impl Fixture {
    /// Registers one template revision under its own identity.
    fn add(&mut self, template: SceneTemplate) {
        self.templates.insert(template.guid, template);
    }
}

impl NestedSceneProvider for Fixture {
    fn template(&self, identity: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&identity)
    }

    fn typed_plan(&self, identity: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let calls = self.calls.get();
        self.calls.set(calls + 1);
        if let Some(limit) = self.fail_after
            && calls >= limit
        {
            return Err(NestedProviderError::Unavailable);
        }
        match self.templates.get(&identity) {
            Some(template) => Ok(root_plan(template.entity_count())),
            None => Err(NestedProviderError::Unavailable),
        }
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &crate::instance::SceneInstance,
        _replacement: &crate::instantiate::SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// Spawns one live instance of a flat template.
fn spawn(
    world: &mut World,
    template: &SceneTemplate,
    provider: &Fixture,
) -> Option<SceneTreeSpawn> {
    spawn_nested_typed(
        world,
        template,
        root_plan(template.entity_count()),
        provider,
        NestedSpawnLimits::default(),
    )
    .ok()
}

/// The opaque marker value of one entity.
fn marker(world: &World, entity: Entity) -> Option<u32> {
    world.get::<Marker>(entity).map(|value| value.0)
}

/// The payload value of one entity.
fn health(world: &World, entity: Entity) -> Option<u32> {
    world.get::<Health>(entity).map(|value| value.0)
}

/// The live entity of one local, if any.
fn entity_of(tree: &SceneTreeSpawn, index: u32) -> Option<Entity> {
    tree.root.resolve(local(index))
}

/// A bit-level snapshot of everything a reload may touch.
///
/// Comparing two of these before and after a failed reload is the concrete
/// meaning of "the world is bit-identical": the same entities, the same
/// component values, the same `entity_count`, and no abandoned stage.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WorldState {
    entities: u32,
    leaks: NestedStageLeaks,
    locals: Vec<(LocalEntityId, Entity, Option<u32>, Option<u32>)>,
}

/// Captures the state of every live local of one tree.
fn capture(world: &World, tree: &SceneTreeSpawn) -> WorldState {
    let mut locals: Vec<(LocalEntityId, Entity, Option<u32>, Option<u32>)> = tree
        .root
        .remap()
        .entities()
        .map(|(local, entity)| (local, entity, marker(world, entity), health(world, entity)))
        .collect();
    locals.sort_by_key(|(local, ..)| local.0);
    WorldState {
        entities: world.entity_count(),
        leaks: abandoned_nested_stage_leaks(),
        locals,
    }
}

/// Unwraps a `Result` in a test, failing loudly instead of returning silently.
fn ok_or<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "expected Ok, got {:?}", result.err());
    result.ok()
}

/// The budget scope a plan was refused for, if it was refused for a budget.
fn budget_scope(result: Result<ReloadPlan, ReloadReject>) -> Option<ReloadBudgetScope> {
    match result {
        Err(ReloadReject {
            reason: ReloadRejectReason::Budget { scope, .. },
            ..
        }) => Some(scope),
        Err(_) | Ok(_) => None,
    }
}

/// The refusal reason of a plan, if it was refused.
fn reject_reason(result: Result<ReloadPlan, ReloadReject>) -> Option<ReloadRejectReason> {
    result.err().map(|reject| reject.reason)
}

/// The entity-independent shape of a report: classification per instance.
fn shape(report: &ReloadReport) -> Vec<(UpdateClass, usize, bool)> {
    report
        .instances()
        .iter()
        .map(|detail| {
            (
                detail.class,
                detail.locals.len(),
                detail.identity_preserved(),
            )
        })
        .collect()
}

#[test]
fn template_version_is_deterministic_and_content_addressed() {
    let first = flat(guid(20), 2);
    let same = flat(guid(20), 2);
    let retiered = first.clone().with_tier(local(0), ResidencyTier::Streamed);
    let other = flat(guid(21), 2);
    let longer = flat(guid(20), 3);

    let Some(first_view_wire) = ok_or(encode_template(&first)) else {
        return;
    };
    let Some(same_wire) = ok_or(encode_template(&same)) else {
        return;
    };
    let Some(retiered_wire) = ok_or(encode_template(&retiered)) else {
        return;
    };
    let Some(other_wire) = ok_or(encode_template(&other)) else {
        return;
    };
    let Some(longer_wire) = ok_or(encode_template(&longer)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(first_view) = ok_or(decode_template_view(&first_view_wire, limits)) else {
        return;
    };
    let Some(same_view) = ok_or(decode_template_view(&same_wire, limits)) else {
        return;
    };
    let Some(retiered_view) = ok_or(decode_template_view(&retiered_wire, limits)) else {
        return;
    };
    let Some(other_view) = ok_or(decode_template_view(&other_wire, limits)) else {
        return;
    };
    let Some(longer_view) = ok_or(decode_template_view(&longer_wire, limits)) else {
        return;
    };

    let first_version = TemplateVersion::of(&first_view);
    let same_version = TemplateVersion::of(&same_view);
    let retiered_version = TemplateVersion::of(&retiered_view);
    let other_version = TemplateVersion::of(&other_view);
    let longer_version = TemplateVersion::of(&longer_view);

    // Same bytes, same digest — twice in a row.
    assert_eq!(first_version, TemplateVersion::of(&first_view));
    assert_eq!(first_version.digest(), same_version.digest());
    // Real content changes move the digest.
    assert_ne!(first_version.digest(), retiered_version.digest());
    assert_ne!(first_version.digest(), longer_version.digest());
    assert_eq!(first_version.guid(), guid(20));
    assert_eq!(first_version.entity_count(), 2);
    assert_eq!(first_version.schema(), first_view.schema);

    assert_eq!(
        first_version.relate(same_version),
        VersionRelation::Unchanged
    );
    assert_eq!(
        first_version.relate(retiered_version),
        VersionRelation::ContentChanged
    );
    assert_eq!(
        first_version.relate(other_version),
        VersionRelation::DifferentTemplate
    );
    assert_eq!(
        longer_version.relate(first_version),
        VersionRelation::ContentChanged
    );
}

#[test]
fn different_template_identity_is_refused() {
    let previous_template = flat(guid(30), 2);
    let next_template = flat(guid(31), 2);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let before = capture(&world, &tree);

    let request = ReloadRequest::new(&previous_view, &next_view);
    assert_eq!(
        reject_reason(plan_hot_reload(
            &world,
            core::slice::from_ref(&tree),
            &request
        )),
        Some(ReloadRejectReason::DifferentTemplate {
            previous: guid(30),
            next: guid(31),
        })
    );
    assert_eq!(capture(&world, &tree), before);
}

#[test]
fn in_place_reload_preserves_entity_identity() {
    let previous_template = flat(guid(21), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    fixture.add(next_template);
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(root_entity) = entity_of(&tree, 0) else {
        return;
    };
    let Some(second_entity) = entity_of(&tree, 1) else {
        return;
    };
    assert_eq!(world.entity_count(), 2);
    let before = capture(&world, &tree);

    let request = ReloadRequest::new(&previous_view, &next_view);
    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.version(), VersionRelation::ContentChanged);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.counted(UpdateClass::InPlace), 1);
    assert_eq!(plan.slot_count(), 2);
    assert!(plan.is_identity_preserving());

    let values = values(&world);
    let Some(prepared) = ok_or(prepare_hot_reload(
        &mut world,
        vec![tree],
        &plan,
        &values,
        &fixture,
    )) else {
        return;
    };
    let Some((trees, report)) = ok_or(apply_prepared_hot_reload(&mut world, prepared)) else {
        return;
    };

    assert_eq!(report.in_place(), 1);
    assert_eq!(report.migrated(), 0);
    assert_eq!(report.rebuilt(), 0);
    assert_eq!(report.identity_preserved(), 1);
    assert_eq!(report.template(), guid(21));
    assert_eq!(
        report.instance(0).map(|detail| detail.class),
        Some(UpdateClass::InPlace)
    );
    assert_eq!(
        report.instance(0).map(|detail| detail.migrated_slots),
        Some(0)
    );
    assert_eq!(
        report.local(0, local(0)).and_then(|detail| detail.current),
        Some(root_entity)
    );
    // The old handle is still the live entity, and it still holds components.
    assert_eq!(world.entity_count(), 2);
    assert_eq!(marker(&world, root_entity), Some(11));
    assert_eq!(marker(&world, second_entity), Some(12));
    let Some(reloaded) = trees.first() else {
        return;
    };
    assert_eq!(entity_of(reloaded, 0), Some(root_entity));
    assert_eq!(entity_of(reloaded, 1), Some(second_entity));
    assert_eq!(abandoned_nested_stage_leaks(), before.leaks);
}

#[test]
fn component_set_change_migrates_and_keeps_entities() {
    let previous_template = flat(guid(22), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(1), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    fixture.add(next_template);
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(first_entity) = entity_of(&tree, 0) else {
        return;
    };
    let Some(second_entity) = entity_of(&tree, 1) else {
        return;
    };
    // The live instance grew a payload component the previous revision owns.
    let inserted = world.insert(second_entity, Health(7));
    assert!(inserted, "the payload component must be inserted");
    assert_eq!(health(&world, second_entity), Some(7));
    let (Some(marker_id), Some(health_id)) = registered(&world) else {
        return;
    };
    let before = capture(&world, &tree);

    // The next revision drops `Health` from local 1 and claims it on local 0.
    let previous_schema = ReloadSchema::new().with(local(1), health_id);
    let next_schema = ReloadSchema::new().with(local(0), health_id);
    let request =
        ReloadRequest::new(&previous_view, &next_view).with_schemas(&previous_schema, &next_schema);

    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Migrated), 1);
    assert_eq!(plan.slot_count(), 2);
    assert!(plan.is_identity_preserving());
    let Some(instance_plan) = plan.instances().first() else {
        return;
    };
    let Some(first_local) = instance_plan.locals.first() else {
        return;
    };
    assert_eq!(first_local.added, vec![health_id]);
    assert!(first_local.removed.is_empty());
    assert!(first_local.previous.contains(&marker_id));
    let Some(second_local) = instance_plan.locals.get(1) else {
        return;
    };
    assert_eq!(second_local.removed, vec![health_id]);
    assert!(second_local.added.is_empty());

    let values = values(&world);
    let Some(prepared) = ok_or(prepare_hot_reload(
        &mut world,
        vec![tree],
        &plan,
        &values,
        &fixture,
    )) else {
        return;
    };
    let Some((trees, report)) = ok_or(apply_prepared_hot_reload(&mut world, prepared)) else {
        return;
    };

    assert_eq!(report.in_place(), 0);
    assert_eq!(report.migrated(), 1);
    assert_eq!(report.rebuilt(), 0);
    assert_eq!(report.identity_preserved(), 1);
    assert_eq!(
        report.instance(0).map(|detail| detail.migrated_slots),
        Some(2)
    );
    // Both entities survived: only the layout moved.
    assert_eq!(world.entity_count(), 2);
    assert_eq!(marker(&world, first_entity), Some(11));
    assert_eq!(marker(&world, second_entity), Some(12));
    assert_eq!(health(&world, first_entity), Some(100));
    assert_eq!(health(&world, second_entity), None);
    let Some(reloaded) = trees.first() else {
        return;
    };
    assert_eq!(entity_of(reloaded, 0), Some(first_entity));
    assert_eq!(entity_of(reloaded, 1), Some(second_entity));
    assert_eq!(abandoned_nested_stage_leaks(), before.leaks);
}

#[test]
fn structural_change_rebuilds_the_instance() {
    let previous_template = flat(guid(23), 2);
    let next_template = flat(guid(23), 3);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut previous_fixture = Fixture::default();
    previous_fixture.add(previous_template.clone());
    let mut next_fixture = Fixture::default();
    next_fixture.add(next_template);
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &previous_fixture) else {
        return;
    };
    let Some(retired) = entity_of(&tree, 0) else {
        return;
    };
    let Some(retired_second) = entity_of(&tree, 1) else {
        return;
    };
    let before = capture(&world, &tree);
    assert_eq!(before.entities, 2);
    assert_eq!(before.locals.len(), 2);

    let request = ReloadRequest::new(&previous_view, &next_view);
    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Rebuilt), 1);
    assert_eq!(plan.slot_count(), 0);
    assert!(!plan.is_identity_preserving());
    // One respawn plus one work unit per declared local.
    assert_eq!(plan.cost().work, 1 + 3);

    let values = values(&world);
    let Some(prepared) = ok_or(prepare_hot_reload(
        &mut world,
        vec![tree],
        &plan,
        &values,
        &next_fixture,
    )) else {
        return;
    };
    let Some((trees, report)) = ok_or(apply_prepared_hot_reload(&mut world, prepared)) else {
        return;
    };

    assert_eq!(report.in_place(), 0);
    assert_eq!(report.migrated(), 0);
    assert_eq!(report.rebuilt(), 1);
    assert_eq!(report.identity_preserved(), 0);
    let Some(detail) = report.instance(0) else {
        return;
    };
    assert_eq!(detail.class, UpdateClass::Rebuilt);
    assert_eq!(detail.planned, UpdateClass::Rebuilt);
    assert_eq!(detail.locals.len(), 3);
    assert_eq!(detail.previous_root, Some(retired));
    assert!(!detail.identity_preserved());
    assert_eq!(detail.preserved_locals(), 0);
    let Some(reloaded) = trees.first() else {
        return;
    };
    assert_eq!(detail.current_root, entity_of(reloaded, 0));

    // The old generation is retired and the new one is exactly three entities.
    assert_eq!(world.entity_count(), 3);
    assert_eq!(marker(&world, retired), None);
    assert_eq!(marker(&world, retired_second), None);
    assert_eq!(reloaded.root.remap().entities().count(), 3);
    let Some(fresh) = entity_of(reloaded, 2) else {
        return;
    };
    assert_eq!(marker(&world, fresh), Some(12));
    assert_eq!(abandoned_nested_stage_leaks(), before.leaks);
}

#[test]
fn component_change_policy_can_rebuild_instead_of_migrate() {
    let previous_template = flat(guid(24), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    fixture.add(next_template);
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(retired) = entity_of(&tree, 0) else {
        return;
    };
    let Some(second_entity) = entity_of(&tree, 1) else {
        return;
    };
    let inserted = world.insert(second_entity, Health(7));
    assert!(inserted, "the payload component must be inserted");
    let Some(health_id) = world.components().id_of::<Health>() else {
        return;
    };
    let before = capture(&world, &tree);

    // A pure component-set change, but the caller would rather respawn.
    let previous_schema = ReloadSchema::new().with(local(1), health_id);
    let next_schema = ReloadSchema::new().with(local(0), health_id);
    let request = ReloadRequest::new(&previous_view, &next_view)
        .with_schemas(&previous_schema, &next_schema)
        .with_component_change(ComponentChangePolicy::Rebuild);

    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Rebuilt), 1);
    assert!(!plan.is_identity_preserving());

    let values = values(&world);
    let Some(prepared) = ok_or(prepare_hot_reload(
        &mut world,
        vec![tree],
        &plan,
        &values,
        &fixture,
    )) else {
        return;
    };
    let Some((trees, report)) = ok_or(apply_prepared_hot_reload(&mut world, prepared)) else {
        return;
    };

    assert_eq!(report.rebuilt(), 1);
    assert_eq!(report.identity_preserved(), 0);
    assert_eq!(
        report.instance(0).map(|detail| detail.planned),
        Some(UpdateClass::Rebuilt)
    );
    assert_eq!(world.entity_count(), 2);
    assert_eq!(marker(&world, retired), None);
    assert_eq!(health(&world, retired), None);
    let Some(reloaded) = trees.first() else {
        return;
    };
    assert_ne!(entity_of(reloaded, 0), Some(retired));
    assert_eq!(abandoned_nested_stage_leaks(), before.leaks);
}

#[test]
fn budget_bounds_fail_closed_without_touching_the_world() {
    let previous_template = flat(guid(25), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let before = capture(&world, &tree);

    // The plan costs one instance, two slots and two work units; each bound is
    // one short in turn.
    let cases = [
        (
            ReloadBudget::new(0, 65_536, 262_144),
            ReloadBudgetScope::Instances,
        ),
        (
            ReloadBudget::new(1_024, 1, 262_144),
            ReloadBudgetScope::Slots,
        ),
        (ReloadBudget::new(1_024, 65_536, 1), ReloadBudgetScope::Work),
    ];
    for (budget, scope) in cases {
        let request = ReloadRequest::new(&previous_view, &next_view).with_budget(budget);
        assert_eq!(
            budget_scope(plan_hot_reload(
                &world,
                core::slice::from_ref(&tree),
                &request
            )),
            Some(scope)
        );
        // The refusal is total: the world is exactly as it was.
        assert_eq!(capture(&world, &tree), before);
    }

    // The exact cost is accepted.
    let exact =
        ReloadRequest::new(&previous_view, &next_view).with_budget(ReloadBudget::new(1, 2, 2));
    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &exact,
    )) else {
        return;
    };
    assert_eq!(plan.cost().instances, 1);
    assert_eq!(plan.cost().slots, 2);
    assert_eq!(plan.cost().work, 2);
}

#[test]
fn required_component_pull_in_is_refused_before_writing() {
    let previous_template = flat(guid(26), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();
    world.register_required_component::<Loud, Quiet>();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(loud_id) = world.components().id_of::<Loud>() else {
        return;
    };
    let Some(quiet_id) = world.components().id_of::<Quiet>() else {
        return;
    };
    let before = capture(&world, &tree);

    let empty_schema = ReloadSchema::new();
    let next_schema = ReloadSchema::new().with(local(0), loud_id);
    let request =
        ReloadRequest::new(&previous_view, &next_view).with_schemas(&empty_schema, &next_schema);
    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Migrated), 1);

    let values = values(&world);
    let failure = match prepare_hot_reload(&mut world, vec![tree], &plan, &values, &fixture) {
        Err(failure) => failure,
        Ok(prepared) => {
            assert_eq!(
                prepared.discard(&mut world).len(),
                0,
                "the plan should not have been prepared"
            );
            return;
        }
    };
    assert_eq!(failure.instance, 0);
    assert_eq!(failure.len(), 1);
    assert_eq!(
        failure.reason(),
        Some(&ReloadRejectReason::RequiredComponents {
            local: local(0),
            component: loud_id,
            missing: quiet_id,
        })
    );
    let Some(previous_tree) = failure.trees.first() else {
        return;
    };
    // Nothing was written and the tree is still the authoritative generation.
    assert_eq!(capture(&world, previous_tree), before);
}

#[test]
fn value_source_failure_leaves_the_world_identical() {
    let previous_template = flat(guid(27), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let before = capture(&world, &tree);

    // The schema declares a component the value source cannot realize, so the
    // migrate function fails while the world is still pristine.
    let empty_schema = ReloadSchema::new();
    let next_schema = ReloadSchema::new().with(local(0), ComponentId::new(9_999));
    let request =
        ReloadRequest::new(&previous_view, &next_view).with_schemas(&empty_schema, &next_schema);
    let Some(plan) = ok_or(plan_hot_reload(
        &world,
        core::slice::from_ref(&tree),
        &request,
    )) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Migrated), 1);

    let values = values(&world);
    let failure = match prepare_hot_reload(&mut world, vec![tree], &plan, &values, &fixture) {
        Err(failure) => failure,
        Ok(prepared) => {
            assert_eq!(
                prepared.discard(&mut world).len(),
                0,
                "the plan should not have been prepared"
            );
            return;
        }
    };
    assert_eq!(
        failure.kind,
        ReloadFailureKind::Refused(EntityUpdateError::MigrationFailed {
            local: local(0),
            code: UNSUPPORTED_COMPONENT,
        })
    );
    let Some(previous_tree) = failure.trees.first() else {
        return;
    };
    assert_eq!(capture(&world, previous_tree), before);
}

#[test]
fn constructor_failure_leaves_every_instance_untouched() {
    let previous_template = flat(guid(28), 2);
    let next_template = flat(guid(28), 3);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut previous_fixture = Fixture::default();
    previous_fixture.add(previous_template.clone());
    // The next revision is registered, but its constructor set fails on the
    // second instance — after the first instance was already staged.
    let mut next_fixture = Fixture::default();
    next_fixture.add(next_template);
    next_fixture.fail_after = Some(1);

    let mut world = World::new();
    let Some(first_tree) = spawn(&mut world, &previous_template, &previous_fixture) else {
        return;
    };
    let Some(second_tree) = spawn(&mut world, &previous_template, &previous_fixture) else {
        return;
    };
    let before_first = capture(&world, &first_tree);
    let before_second = capture(&world, &second_tree);
    let entity_count = world.entity_count();
    let leaks = abandoned_nested_stage_leaks();
    assert_eq!(entity_count, 4);

    let request = ReloadRequest::new(&previous_view, &next_view);
    let trees = vec![first_tree, second_tree];
    let Some(plan) = ok_or(plan_hot_reload(&world, &trees, &request)) else {
        return;
    };
    assert_eq!(plan.counted(UpdateClass::Rebuilt), 2);

    let values = values(&world);
    let failure = match prepare_hot_reload(&mut world, trees, &plan, &values, &next_fixture) {
        Err(failure) => failure,
        Ok(prepared) => {
            assert_eq!(
                prepared.discard(&mut world).len(),
                0,
                "the plan should not have been prepared"
            );
            return;
        }
    };
    assert_eq!(failure.instance, 1);
    assert_eq!(
        failure.kind,
        ReloadFailureKind::Rebuild(NestedInstantiateError::Provider(
            NestedProviderError::Unavailable
        ))
    );
    // Both trees come back, in the caller's order, still authoritative.
    assert_eq!(failure.len(), 2);
    let (Some(first), Some(second)) = (failure.trees.first(), failure.trees.get(1)) else {
        return;
    };
    assert_eq!(capture(&world, first), before_first);
    assert_eq!(capture(&world, second), before_second);
    assert_eq!(world.entity_count(), entity_count);
    // The staged replacement of instance 0 was discarded, not abandoned.
    assert_eq!(abandoned_nested_stage_leaks(), leaks);
}

#[test]
fn one_call_reload_reports_three_classes() {
    let previous_template = flat(guid(29), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();
    let Some(tree) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let values = values(&world);
    let request = ReloadRequest::new(&previous_view, &next_view);
    let trees = vec![tree];
    let Some((trees, report)) = ok_or(reload_template(
        &mut world, trees, &request, &values, &fixture,
    )) else {
        return;
    };
    assert_eq!(report.in_place(), 1);
    assert_eq!(report.counted(UpdateClass::InPlace), 1);
    assert_eq!(report.rebuilt(), 0);
    assert_eq!(report.len(), 1);
    assert_eq!(report.locals(), 2);
    assert_eq!(trees.len(), 1);
    assert_eq!(world.entity_count(), 2);
}

#[test]
fn reload_is_deterministic_and_batch_order_independent() {
    let previous_template = flat(guid(32), 2);
    let next_template = previous_template
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);
    let Some(previous_wire) = ok_or(encode_template(&previous_template)) else {
        return;
    };
    let Some(next_wire) = ok_or(encode_template(&next_template)) else {
        return;
    };
    let limits = TemplateDecodeLimits::default();
    let Some(previous_view) = ok_or(decode_template_view(&previous_wire, limits)) else {
        return;
    };
    let Some(next_view) = ok_or(decode_template_view(&next_wire, limits)) else {
        return;
    };

    let mut fixture = Fixture::default();
    fixture.add(previous_template.clone());
    let mut world = World::new();

    // Two instances of the same revision: the first already has the payload, so
    // it is unchanged; the second gains it, so it migrates.
    let Some(bearing) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(plain) = spawn(&mut world, &previous_template, &fixture) else {
        return;
    };
    let Some(bearing_local) = entity_of(&bearing, 0) else {
        return;
    };
    let inserted = world.insert(bearing_local, Health(5));
    assert!(inserted, "the payload component must be inserted");
    let Some(health_id) = world.components().id_of::<Health>() else {
        return;
    };
    let schema = ReloadSchema::new().with(local(0), health_id);
    let request = ReloadRequest::new(&previous_view, &next_view).with_schemas(&schema, &schema);
    let first_batch = vec![bearing, plain];

    // The same input twice yields the same plan.
    let Some(plan) = ok_or(plan_hot_reload(&world, &first_batch, &request)) else {
        return;
    };
    let Some(again) = ok_or(plan_hot_reload(&world, &first_batch, &request)) else {
        return;
    };
    assert_eq!(plan, again);
    assert_eq!(
        plan.instances()
            .iter()
            .map(|instance| instance.class)
            .collect::<Vec<_>>(),
        vec![UpdateClass::InPlace, UpdateClass::Migrated]
    );

    let value_source = values(&world);
    let Some((trees, report)) = ok_or(reload_template(
        &mut world,
        first_batch,
        &request,
        &value_source,
        &fixture,
    )) else {
        return;
    };
    assert_eq!(report.in_place(), 1);
    assert_eq!(report.migrated(), 1);
    assert_eq!(trees.len(), 2);
    let first_shape = shape(&report);

    // A second, identically built world yields the same plan and the same shape.
    let mut other_world = World::new();
    let Some(other_bearing) = spawn(&mut other_world, &previous_template, &fixture) else {
        return;
    };
    let Some(other_plain) = spawn(&mut other_world, &previous_template, &fixture) else {
        return;
    };
    let Some(other_bearing_local) = entity_of(&other_bearing, 0) else {
        return;
    };
    let other_inserted = other_world.insert(other_bearing_local, Health(5));
    assert!(other_inserted, "the payload component must be inserted");
    let other_source = values(&other_world);
    let other_batch = vec![other_bearing, other_plain];
    let Some(other_plan) = ok_or(plan_hot_reload(&other_world, &other_batch, &request)) else {
        return;
    };
    assert_eq!(other_plan, plan);
    let Some((other_trees, other_report)) = ok_or(reload_template(
        &mut other_world,
        other_batch,
        &request,
        &other_source,
        &fixture,
    )) else {
        return;
    };
    assert_eq!(shape(&other_report), first_shape);
    assert_eq!(other_trees.len(), 2);

    // Reversed arrival order: classification follows the instance, not its
    // position, so the reversed plan matches the original instance-for-instance.
    let mut reversed_world = World::new();
    let Some(reversed_bearing) = spawn(&mut reversed_world, &previous_template, &fixture) else {
        return;
    };
    let Some(reversed_plain) = spawn(&mut reversed_world, &previous_template, &fixture) else {
        return;
    };
    let Some(reversed_bearing_local) = entity_of(&reversed_bearing, 0) else {
        return;
    };
    let reversed_inserted = reversed_world.insert(reversed_bearing_local, Health(5));
    assert!(reversed_inserted, "the payload component must be inserted");
    let reversed_batch = vec![reversed_plain, reversed_bearing];
    let Some(reversed_plan) = ok_or(plan_hot_reload(&reversed_world, &reversed_batch, &request))
    else {
        return;
    };
    let reversed_instances: Vec<_> = reversed_plan.instances().iter().rev().cloned().collect();
    assert_eq!(reversed_instances, plan.instances().to_vec());
    assert_eq!(
        reversed_plan
            .instances()
            .iter()
            .map(|instance| instance.class)
            .collect::<Vec<_>>(),
        vec![UpdateClass::Migrated, UpdateClass::InPlace]
    );
}
