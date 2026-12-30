//! Executable evidence for edit transactions and the undo/redo journal
//! (design §16).
//!
//! The tests pin the properties the module exists for:
//!
//! 1. **Exact inversion** — undo restores component values bit for bit (compared
//!    through `f32::to_bits`), and redo puts the edit back exactly.
//! 2. **One gesture, one unit** — the commands of a transaction undo together.
//! 3. **Zero change on failure** — a command that fails mid-transaction reverts
//!    everything already applied: same `entity_count`, same component values,
//!    no recorded unit.
//! 4. **Redo invalidation** — a new edit drops the branch the redo stack named.
//! 5. **Fail-closed budgets** — each of the four limits refuses before any write,
//!    and an eviction policy keeps the stack bounded and reportable.
//! 6. **Irreversibility is explicit** — a removal without a restorer and a
//!    prepared reload are refused at the type level, and the refusal is a
//!    discardable value rather than a silent "pretend reversible".
//! 7. **Determinism** — the same command sequence on two equal worlds produces
//!    equal state.

#![cfg(feature = "std")]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

use crate::edit_history::{
    BudgetScope, CommitReceipt, EditCommand, EditError, EditHistory, EditKind, EditLimits,
    InstanceRestorer, IrreversibleReason, OverflowPolicy, Reversibility, ReversibleEdit,
};
use crate::entity_update::{ComponentWrite, MigrateError};
use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::instantiate::TypedSpawnPlan;
use crate::nested_cascade::InstanceVariant;
use crate::nested_runtime::{
    abandoned_nested_stage_leaks, spawn_nested_typed, NestedProviderError, NestedSceneProvider,
    NestedSpawnLimits, NestedStageLeaks, SceneTreeSpawn,
};
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::template::SceneTemplate;
use crate::template_codec::{decode_template_view, encode_template, TemplateDecodeLimits};
use crate::template_hot_reload::{
    plan_hot_reload, prepare_hot_reload, LocalDelta, PreparedReload, ReloadRequest, ReloadValues,
};

/// A component whose value is the visible trace of a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

impl Component for Marker {}

/// A component with float payload, compared bit for bit through `to_bits`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Transform {
    x: f32,
    y: f32,
}

impl Component for Transform {}

/// A payload large enough that one write exceeds a small byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Big([u8; 512]);

impl Component for Big {}

/// Builds a stable template identity.
fn guid(seed: u128) -> StableGuid {
    StableGuid::from_u128(seed)
}

/// Builds a template local.
fn local(index: u32) -> LocalEntityId {
    LocalEntityId::new(index)
}

/// Builds a flat, single-archetype template that the typed spawner accepts.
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
        _previous: &SceneInstance,
        _replacement: &crate::instantiate::SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// The provider-written recipe that makes a removal reversible.
struct Restore {
    provider: Fixture,
}

impl InstanceRestorer for Restore {
    fn restore(&self, world: &mut World, instance: &SceneInstance) -> Option<SceneTreeSpawn> {
        let template = self.provider.template(instance.template)?;
        spawn_nested_typed(
            world,
            template,
            root_plan(template.entity_count()),
            &self.provider,
            NestedSpawnLimits::default(),
        )
        .ok()
    }
}

/// The component values a test reload realizes for one local.
#[derive(Clone, Copy, Debug, Default)]
struct Values {
    marker: Option<prism_ecs::component::ComponentId>,
}

impl ReloadValues for Values {
    fn writes(
        &self,
        world: &World,
        entity: Entity,
        _local: LocalEntityId,
        delta: &LocalDelta,
    ) -> Result<Vec<ComponentWrite>, MigrateError> {
        let mut writes: Vec<ComponentWrite> = Vec::new();
        let Some(marker_id) = self.marker else {
            return Ok(writes);
        };
        if delta.target.binary_search(&marker_id).is_ok() {
            let next = world
                .get::<Marker>(entity)
                .map_or(Marker(1), |marker| Marker(marker.0 + 1));
            match ComponentWrite::insert(world, next) {
                Some(write) => writes.push(write),
                None => return Err(MigrateError::new(u32::MAX)),
            }
        }
        Ok(writes)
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

/// A world with one two-local instance and every test component registered.
fn setup() -> Option<(World, Fixture, SceneTemplate, SceneTreeSpawn)> {
    let template = flat(guid(41), 2);
    let mut fixture = Fixture::default();
    fixture.add(template.clone());
    let mut world = World::new();
    let _ = world.register_component::<Marker>();
    let _ = world.register_component::<Transform>();
    let _ = world.register_component::<Big>();
    let tree = spawn(&mut world, &template, &fixture)?;
    Some((world, fixture, template, tree))
}

/// The live entity of one local, if any.
fn entity_of(tree: &SceneTreeSpawn, index: u32) -> Option<Entity> {
    tree.root.resolve(local(index))
}

/// Unwraps a `Result` in a test, failing loudly instead of returning silently.
fn ok_or<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "expected Ok, got {:?}", result.err());
    result.ok()
}

/// Unwraps a `Result` with a label, so a failure names its step.
fn checked<T, E: core::fmt::Debug>(label: &str, result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "{}: {:?}", label, result.err());
    result.ok()
}

/// Builds a command and proves it reversible, or gives up.
fn rev(command: Result<EditCommand, EditError>) -> Option<ReversibleEdit> {
    let command = ok_or(command)?;
    ok_or(command.into_reversible())
}

/// A bit-level snapshot of everything an edit may touch.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Bits {
    entities: u32,
    leaks: NestedStageLeaks,
    values: Vec<(Entity, u32, Option<(u32, u32)>)>,
}

/// Captures [`Bits`] for the given entities.
fn bits(world: &World, entities: &[Entity]) -> Bits {
    let mut values = Vec::new();
    for entity in entities {
        let marker = world.get::<Marker>(*entity).map_or(0, |value| value.0);
        let transform = world
            .get::<Transform>(*entity)
            .map(|value| (value.x.to_bits(), value.y.to_bits()));
        values.push((*entity, marker, transform));
    }
    Bits {
        entities: world.entity_count(),
        leaks: abandoned_nested_stage_leaks(),
        values,
    }
}

/// Prepares a hot reload of one tree from `previous` to `next`.
fn reload(
    world: &mut World,
    tree: SceneTreeSpawn,
    previous: &SceneTemplate,
    next: &SceneTemplate,
    fixture: &Fixture,
) -> Option<PreparedReload> {
    let previous_wire = ok_or(encode_template(previous))?;
    let next_wire = ok_or(encode_template(next))?;
    let limits = TemplateDecodeLimits::default();
    let previous_view = ok_or(decode_template_view(&previous_wire, limits))?;
    let next_view = ok_or(decode_template_view(&next_wire, limits))?;
    let request = ReloadRequest::new(&previous_view, &next_view);
    let plan = ok_or(plan_hot_reload(
        world,
        core::slice::from_ref(&tree),
        &request,
    ))?;
    let values = Values {
        marker: world.components().id_of::<Marker>(),
    };
    ok_or(prepare_hot_reload(
        world,
        vec![tree],
        &plan,
        &values,
        fixture,
    ))
}

#[test]
fn write_undo_restores_the_world_and_redo_replays_it() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    assert!(world.insert(root, Transform { x: 1.0, y: 2.5 }));
    let before = bits(&world, &[root]);

    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::set_component(
        &world,
        root,
        Transform { x: 3.0, y: -4.5 },
    )) else {
        return;
    };
    let Some(receipt) = ok_or(history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(receipt.commands, 1);
    assert_eq!(history.undo_units(), 1);
    assert_eq!(
        world.get::<Transform>(root).map(|value| value.x.to_bits()),
        Some(3.0_f32.to_bits())
    );

    let Some(undone) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert_eq!(undone.reversibility, Reversibility::Exact);
    assert_eq!(bits(&world, &[root]), before);
    assert_eq!(history.redo_units(), 1);

    let Some(redone) = ok_or(history.redo(&mut world)) else {
        return;
    };
    assert_eq!(redone.commands, 1);
    assert_eq!(
        world.get::<Transform>(root).map(|value| value.x.to_bits()),
        Some(3.0_f32.to_bits())
    );
    assert_eq!(
        world.get::<Transform>(root).map(|value| value.y.to_bits()),
        Some((-4.5_f32).to_bits())
    );
}

#[test]
fn a_cleared_component_comes_back_on_undo() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(second) = entity_of(&tree, 1) else {
        return;
    };
    assert!(world.insert(second, Transform { x: 9.0, y: 8.0 }));
    let before = bits(&world, &[second]);

    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::clear_component::<Transform>(&world, second)) else {
        return;
    };
    let Some(_) = ok_or(history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(world.get::<Transform>(second), None);

    let Some(_) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert_eq!(bits(&world, &[second]), before);
    assert_eq!(
        world
            .get::<Transform>(second)
            .map(|value| value.x.to_bits()),
        Some(9.0_f32.to_bits())
    );
}

#[test]
fn one_unit_undoes_every_command_of_a_transaction() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let Some(second) = entity_of(&tree, 1) else {
        return;
    };
    assert!(world.insert(root, Transform { x: 1.0, y: 1.0 }));
    let before = bits(&world, &[root, second]);

    let mut history = EditHistory::default();
    ok_or(history.begin());
    assert!(history.is_open());
    let Some(first) = rev(EditCommand::set_component(
        &world,
        root,
        Transform { x: 5.0, y: 6.0 },
    )) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, first)) else {
        return;
    };
    let Some(second_edit) = rev(EditCommand::set_component(&world, second, Marker(99))) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, second_edit)) else {
        return;
    };
    let Some(third) = rev(EditCommand::set_component(
        &world,
        root,
        Transform { x: 7.0, y: 7.0 },
    )) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, third)) else {
        return;
    };
    let Some(receipt): Option<CommitReceipt> = ok_or(history.commit()) else {
        return;
    };
    assert_eq!(receipt.commands, 3);
    assert!(receipt.bytes > 0);
    assert_eq!(history.undo_units(), 1);
    assert_eq!(history.undo_bytes(), receipt.bytes);

    let Some(undone) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert_eq!(undone.commands, 3);
    assert_eq!(bits(&world, &[root, second]), before);
}

#[test]
fn a_failed_command_aborts_the_transaction_without_changes() {
    let Some((mut world, _fixture, template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    assert!(world.insert(root, Transform { x: 1.0, y: 2.5 }));
    let before = bits(&world, &[root]);

    let mut working = Fixture::default();
    working.add(template.clone());
    let mut failing = Fixture::default();
    failing.add(template);
    failing.fail_after = Some(0);

    let mut history = EditHistory::default();
    ok_or(history.begin());
    let Some(write) = rev(EditCommand::set_component(
        &world,
        root,
        Transform { x: 40.0, y: 41.0 },
    )) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, write)) else {
        return;
    };
    assert_eq!(world.entity_count(), 2);
    let Some(insert) = rev(EditCommand::insert_instance::<Fixture>(
        guid(41),
        working,
        NestedSpawnLimits::default(),
    )) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, insert)) else {
        return;
    };
    assert_eq!(world.entity_count(), 4);
    let Some(broken) = rev(EditCommand::insert_instance::<Fixture>(
        guid(41),
        failing,
        NestedSpawnLimits::default(),
    )) else {
        return;
    };

    assert_eq!(
        history.apply(&mut world, broken),
        Err(EditError::Rejected {
            kind: EditKind::InstanceInsert
        })
    );
    // Every command of the aborted transaction is gone, including the spawned
    // instance, and the journal recorded nothing.
    assert_eq!(world.entity_count(), 2);
    assert_eq!(bits(&world, &[root]), before);
    assert_eq!(history.undo_units(), 0);
    assert_eq!(history.total_bytes(), 0);
    assert!(!history.is_open());
    assert_eq!(history.commit(), Err(EditError::NoTransaction));
    assert_eq!(history.rollback(&mut world), Err(EditError::NoTransaction));
}

#[test]
fn a_new_edit_invalidates_the_redo_stack() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let mut history = EditHistory::default();

    let Some(first) = rev(EditCommand::set_component(&world, root, Marker(70))) else {
        return;
    };
    ok_or(history.apply_standalone(&mut world, first));
    let Some(_) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert!(history.can_redo());
    assert_eq!(history.redo_units(), 1);

    let Some(second) = rev(EditCommand::set_component(&world, root, Marker(71))) else {
        return;
    };
    let Some(receipt) = ok_or(history.apply_standalone(&mut world, second)) else {
        return;
    };
    assert_eq!(receipt.dropped_redo, 1);
    assert_eq!(history.redo_units(), 0);
    assert!(!history.can_redo());
    assert_eq!(history.redo(&mut world), Err(EditError::NothingToRedo));
    assert_eq!(world.get::<Marker>(root).map(|value| value.0), Some(71));
}

#[test]
fn budgets_refuse_before_any_write() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let Some(second) = entity_of(&tree, 1) else {
        return;
    };
    let before = bits(&world, &[root, second]);

    // A single command larger than the per-command budget.
    let limits = EditLimits {
        max_command_bytes: 128,
        ..EditLimits::default()
    };
    let mut history = EditHistory::new(limits);
    let Some(big) = rev(EditCommand::set_component(&world, root, Big([7; 512]))) else {
        return;
    };
    assert_eq!(
        history.apply_standalone(&mut world, big),
        Err(EditError::Budget {
            scope: BudgetScope::CommandBytes,
            limit: 128,
            requested: 64 + 2 * size_of::<Big>() + size_of::<Entity>(),
        })
    );
    assert_eq!(bits(&world, &[root, second]), before);

    // A transaction longer than the command budget.
    let limits = EditLimits {
        max_commands_per_transaction: 1,
        ..EditLimits::default()
    };
    let mut history = EditHistory::new(limits);
    ok_or(history.begin());
    let Some(first) = rev(EditCommand::set_component(&world, root, Marker(80))) else {
        return;
    };
    let Some(_) = ok_or(history.apply(&mut world, first)) else {
        return;
    };
    let Some(second_edit) = rev(EditCommand::set_component(&world, second, Marker(81))) else {
        return;
    };
    assert_eq!(
        history.apply(&mut world, second_edit),
        Err(EditError::Budget {
            scope: BudgetScope::CommandsPerTransaction,
            limit: 1,
            requested: 2,
        })
    );
    assert_eq!(bits(&world, &[root, second]), before);
    assert_eq!(history.undo_units(), 0);

    // An undo stack already at its depth.
    let limits = EditLimits {
        max_undo_units: 1,
        ..EditLimits::default()
    };
    let mut history = EditHistory::new(limits);
    let Some(only) = rev(EditCommand::set_component(&world, root, Marker(82))) else {
        return;
    };
    ok_or(history.apply_standalone(&mut world, only));
    assert_eq!(
        history.begin(),
        Err(EditError::Budget {
            scope: BudgetScope::UndoDepth,
            limit: 1,
            requested: 2,
        })
    );
    assert!(!history.is_open());

    // A stack whose recorded bytes would exceed the total budget.
    let limits = EditLimits {
        max_command_bytes: 4096,
        max_total_bytes: 512,
        ..EditLimits::default()
    };
    let mut history = EditHistory::new(limits);
    let before_total = bits(&world, &[root, second]);
    let Some(big) = rev(EditCommand::set_component(&world, second, Big([9; 512]))) else {
        return;
    };
    assert!(matches!(
        history.apply_standalone(&mut world, big),
        Err(EditError::Budget {
            scope: BudgetScope::TotalBytes,
            limit: 512,
            ..
        })
    ));
    assert_eq!(bits(&world, &[root, second]), before_total);
}

#[test]
fn evict_oldest_keeps_the_stack_bounded() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let limits = EditLimits {
        max_undo_units: 2,
        overflow: OverflowPolicy::EvictOldest,
        ..EditLimits::default()
    };
    let mut history = EditHistory::new(limits);
    let mut evicted = 0usize;
    for step in 0..3 {
        let Some(edit) = rev(EditCommand::set_component(&world, root, Marker(step))) else {
            return;
        };
        let Some(receipt) = ok_or(history.apply_standalone(&mut world, edit)) else {
            return;
        };
        evicted += receipt.evicted;
        assert!(history.undo_units() <= 2);
    }
    assert_eq!(evicted, 1);
    assert_eq!(history.undo_units(), 2);
    assert!(history.total_bytes() > 0);

    let cleared = history.clear();
    assert_eq!(cleared.units, 2);
    assert!(cleared.bytes > 0);
    assert_eq!(history.undo_units(), 0);
    assert_eq!(history.redo_units(), 0);
    assert_eq!(history.total_bytes(), 0);
    assert!(!history.can_undo());
}

#[test]
fn irreversible_removal_is_refused_by_the_type_and_can_be_discarded() {
    let Some((mut world, fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let before = bits(&world, &[root]);
    let mut history = EditHistory::default();

    let Some(command) = ok_or(EditCommand::remove_instance(&world, tree, None)) else {
        return;
    };
    assert_eq!(
        command.reversibility(),
        Reversibility::Irreversible(IrreversibleReason::ExternalProvider)
    );
    let Err(refused) = command.into_reversible() else {
        return;
    };
    assert_eq!(refused.kind(), EditKind::InstanceRemove);
    assert_eq!(refused.reason(), IrreversibleReason::ExternalProvider);
    assert_eq!(
        refused.as_error(),
        EditError::Irreversible {
            kind: EditKind::InstanceRemove,
            reason: IrreversibleReason::ExternalProvider,
        }
    );
    // Refusing is a zero-change path: the entities are still there.
    assert_eq!(bits(&world, &[root]), before);
    let trees = refused.discard(&mut world);
    assert_eq!(trees.len(), 1);
    assert_eq!(bits(&world, &[root]), before);
    let Some(tree) = trees.into_iter().next() else {
        return;
    };

    // With a restorer the same removal is reversible and round-trips.
    let Some(command) = ok_or(EditCommand::remove_instance(
        &world,
        tree,
        Some(Box::new(Restore { provider: fixture })),
    )) else {
        return;
    };
    assert_eq!(command.reversibility(), Reversibility::IdentityChanging);
    let Some(edit) = ok_or(command.into_reversible()) else {
        return;
    };
    let Some(receipt) = checked("apply removal", history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(receipt.commands, 1);
    assert_eq!(world.entity_count(), 0);
    let Some(undone) = checked("undo removal", history.undo(&mut world)) else {
        return;
    };
    assert_eq!(undone.reversibility, Reversibility::IdentityChanging);
    assert_eq!(world.entity_count(), 2);
    let Some(_) = ok_or(history.redo(&mut world)) else {
        return;
    };
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn hot_reload_is_a_barrier_that_clears_both_stacks() {
    let Some((mut world, fixture, previous, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let before = bits(&world, &[root]);
    let next = previous
        .clone()
        .with_tier(local(0), ResidencyTier::Streamed);

    let Some(prepared) = reload(&mut world, tree, &previous, &next, &fixture) else {
        return;
    };
    let command = EditCommand::apply_hot_reload(prepared);
    assert_eq!(
        command.reversibility(),
        Reversibility::Irreversible(IrreversibleReason::TypeErasedPayload)
    );
    let Err(refused) = command.into_reversible() else {
        return;
    };
    assert_eq!(refused.reason(), IrreversibleReason::TypeErasedPayload);
    let trees = refused.discard(&mut world);
    assert_eq!(trees.len(), 1);
    assert_eq!(bits(&world, &[root]), before);
    let Some(tree) = trees.into_iter().next() else {
        return;
    };

    // A recorded edit first, so the barrier has something to clear.
    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::set_component(&world, root, Marker(60))) else {
        return;
    };
    let Some(_) = ok_or(history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(history.undo_units(), 1);

    let Some(prepared) = reload(&mut world, tree, &previous, &next, &fixture) else {
        return;
    };
    let Some(receipt) =
        ok_or(history.apply_barrier(&mut world, EditCommand::apply_hot_reload(prepared)))
    else {
        return;
    };
    assert_eq!(receipt.kind, EditKind::TemplateReload);
    assert_eq!(
        receipt.reversibility,
        Reversibility::Irreversible(IrreversibleReason::TypeErasedPayload)
    );
    assert_eq!(receipt.cleared_undo, 1);
    assert_eq!(receipt.cleared_redo, 0);
    assert_eq!(receipt.reloaded.len(), 1);
    assert_eq!(history.undo_units(), 0);
    assert_eq!(history.total_bytes(), 0);
    assert_eq!(history.undo(&mut world), Err(EditError::NothingToUndo));

    // The reload itself ran in place: same entities, bumped marker.
    assert_eq!(world.entity_count(), 2);
    assert_eq!(world.get::<Marker>(root).map(|value| value.0), Some(61));
    assert_eq!(
        abandoned_nested_stage_leaks(),
        before.leaks,
        "barrier reload must not leak staged generations"
    );
    for tree in receipt.reloaded {
        let _ = tree.despawn_tree(&mut world);
    }
}

#[test]
fn instance_insert_undo_and_redo_round_trip() {
    let Some((mut world, fixture, _template, _tree)) = setup() else {
        return;
    };
    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::insert_instance::<Fixture>(
        guid(41),
        fixture,
        NestedSpawnLimits::default(),
    )) else {
        return;
    };
    assert_eq!(edit.reversibility(), Reversibility::IdentityChanging);
    let Some(_) = ok_or(history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(world.entity_count(), 4);
    let Some(_) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert_eq!(world.entity_count(), 2);
    let Some(_) = ok_or(history.redo(&mut world)) else {
        return;
    };
    assert_eq!(world.entity_count(), 4);
}

#[test]
fn variant_switch_undo_is_exact() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let Some(previous) = world.get::<SceneInstance>(root).cloned() else {
        return;
    };
    let variant = InstanceVariant {
        overrides: None,
        persistent: None,
        tier: ResidencyTier::Streamed,
    };
    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::switch_variant(&world, root, variant)) else {
        return;
    };
    assert_eq!(edit.reversibility(), Reversibility::Exact);
    let Some(_) = ok_or(history.apply_standalone(&mut world, edit)) else {
        return;
    };
    assert_eq!(
        world.get::<SceneInstance>(root).map(|value| value.tier),
        Some(ResidencyTier::Streamed)
    );
    let Some(_) = ok_or(history.undo(&mut world)) else {
        return;
    };
    assert_eq!(world.get::<SceneInstance>(root), Some(&previous));
}

#[test]
fn an_unregistered_component_is_refused() {
    let Some((world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    assert_eq!(world.entity_count(), 2);
    // `Big` is registered by `setup`, so check against a world that is not.
    let fresh = World::new();
    assert_eq!(
        EditCommand::set_component(&fresh, root, Big([0; 512])).err(),
        Some(EditError::UnregisteredComponent)
    );
}

#[test]
fn the_same_sequence_twice_is_bit_identical() {
    fn sequence() -> Option<(Bits, usize, usize)> {
        let (mut world, _fixture, _template, tree) = setup()?;
        let root = entity_of(&tree, 0)?;
        let second = entity_of(&tree, 1)?;
        assert!(world.insert(root, Transform { x: 0.5, y: -0.25 }));
        let mut history = EditHistory::default();
        let first = rev(EditCommand::set_component(&world, root, Marker(21)))?;
        history.apply_standalone(&mut world, first).ok()?;
        let second_edit = rev(EditCommand::set_component(
            &world,
            second,
            Transform { x: 2.5, y: 3.5 },
        ))?;
        history.apply_standalone(&mut world, second_edit).ok()?;
        history.undo(&mut world).ok()?;
        history.redo(&mut world).ok()?;
        Some((
            bits(&world, &[root, second]),
            history.undo_units(),
            history.total_bytes(),
        ))
    }
    let first = sequence();
    let second = sequence();
    assert!(first.is_some());
    assert_eq!(first, second);
}

#[test]
fn a_standalone_edit_on_a_drifted_world_is_refused() {
    let Some((mut world, _fixture, _template, tree)) = setup() else {
        return;
    };
    let Some(root) = entity_of(&tree, 0) else {
        return;
    };
    let mut history = EditHistory::default();
    let Some(edit) = rev(EditCommand::set_component(&world, root, Marker(1))) else {
        return;
    };
    // The command was built when `root` was live; retire it before applying.
    assert!(world.despawn(root));
    assert_eq!(
        history.apply_standalone(&mut world, edit),
        Err(EditError::NoSuchEntity(root))
    );
    assert_eq!(history.undo_units(), 0);
}
