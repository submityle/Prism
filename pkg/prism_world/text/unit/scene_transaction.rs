//! Invariant under test: [`SceneEcsHost::reload_cells_and_trees_atomic`] has
//! exactly one publication point for both halves of a scene reload.
//!
//! Every failure test below drives the same transaction through a different
//! injection point and then asserts the same four facts: every previous cell is
//! still the authoritative owner of its sector, every previous nested tree is
//! still live and still registered under its original key, every pending
//! invalidation is still pending, and the world holds no half-published entity
//! (the strong `World::entity_count` equality catches replacements that were
//! left behind or retired too early).
//!
//! Determinism is asserted by running the identical scenario twice with the
//! caller-supplied cell and candidate lists in opposite orders and comparing the
//! returned commit order and the returned error value, which are the two
//! externally visible facts that must not depend on hash iteration or caller
//! order.

extern crate alloc;

use alloc::collections::BTreeMap;
use core::cell::RefCell;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_scene::{
    abandoned_nested_stage_leaks, spawn_nested_typed, spawn_typed_plan, ArchetypeGroup,
    ArchetypeSignature, InstantiationPlan, LocalEntityId, NestedInstantiateError,
    NestedProviderError, NestedSceneProvider, NestedSlot, NestedSpawnLimits, NestedStageLeaks,
    ResidencyTier, SceneInstance, SceneInstancePersistence, SceneSpawn, SceneTemplate,
    SceneTreeSpawn, TypedSpawnPlan,
};
use prism_world::{
    CellPersistenceState, SceneEcsHost, SceneEcsHostError, SceneEcsProvider, SceneHost,
    ScenePersistenceBatch, ScenePersistenceCapture, ScenePersistenceRestoreLayout,
    ScenePersistenceSchema, SceneReloadError, SceneTreeKey, SceneTreeLedger, SceneTreeStageError,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_persist::{
    ActorId, AppendOnlyLog, FieldId, LogicalClock, OverrideDelta, OverrideValue, Transaction,
    TransactionId,
};
use prism_world_stream::SectorId;

/// Marker component carried by every cell entity of the fixture provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CellMarker(u32);

impl Component for CellMarker {}

/// Marker component carried by every nested tree entity of the fixture provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TreeMarker(u32);

impl Component for TreeMarker {}

fn guid(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

fn sector(x: i64) -> SectorId {
    SectorId::new(0, x, 0, 0)
}

/// Builds the world, tree fixture and ledger a test drives.
fn fixture() -> (World, Trees, SceneTreeLedger) {
    (World::new(), Trees::new(), SceneTreeLedger::new())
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

/// Builds one validated nested template descriptor, mirroring the structural
/// rules `prism_scene` validates so the fixture cannot stage a tree that a
/// production template would reject.
fn tree_template(id: u128, children: &[(u32, u128)]) -> Option<SceneTemplate> {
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
    let Ok(()) = template.validate() else {
        return None;
    };
    Some(template)
}

fn tree_root_plan() -> TypedSpawnPlan {
    TypedSpawnPlan::new()
        .with_bundle(LocalEntityId::new(0), TreeMarker(1))
        .with_bundle(LocalEntityId::new(1), TreeMarker(1))
}

/// Cell-side fixture. `stage_attempts` is how the tests distinguish "failed
/// before touching the world" from "staged and then rolled back".
#[derive(Default)]
struct Cells {
    stage_attempts: usize,
    fail_stage_on: Option<usize>,
    fail_replay: bool,
    replay_calls: usize,
    object: Option<WorldPersistentId>,
    root: Option<Entity>,
}

impl Cells {
    fn cell_plan() -> InstantiationPlan {
        plan(1, &[])
    }

    fn spawn(&mut self, world: &mut World, sector: SectorId) -> Result<SceneSpawn, ()> {
        let spawn = spawn_typed_plan(
            world,
            &Self::cell_plan(),
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), CellMarker(7)),
        )
        .map_err(|_| ())?;
        spawn
            .attach_instance(
                world,
                guid(sector.morton_hint() as u128),
                ResidencyTier::Streamed,
            )
            .map_err(|_| ())?;
        self.root = spawn.resolve(LocalEntityId::new(0));
        Ok(spawn)
    }
}

impl SceneEcsProvider for Cells {
    type Error = ();

    fn spawn_cell(
        &mut self,
        world: &mut World,
        sector: SectorId,
    ) -> Result<SceneSpawn, Self::Error> {
        self.spawn(world, sector)
    }

    fn stage_cell_reload(
        &mut self,
        world: &mut World,
        sector: SectorId,
        _previous: &SceneSpawn,
        _previous_instance: &SceneInstance,
    ) -> Result<SceneSpawn, Self::Error> {
        self.stage_attempts += 1;
        if self.fail_stage_on == Some(self.stage_attempts) {
            return Err(());
        }
        let spawn = spawn_typed_plan(
            world,
            &Cells::cell_plan(),
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), CellMarker(70)),
        )
        .map_err(|_| ())?;
        spawn
            .attach_instance(
                world,
                guid(sector.morton_hint() as u128 + 100),
                ResidencyTier::Streamed,
            )
            .map_err(|_| ())?;
        self.root = spawn.resolve(LocalEntityId::new(0));
        Ok(spawn)
    }

    fn transition_residency(
        &mut self,
        _world: &mut World,
        _residency_id: u64,
        _sector: SectorId,
        _local: LocalEntityId,
        _entity: Entity,
        _from: prism_world_residency::ResidencyState,
        _to: prism_world_residency::ResidencyState,
    ) -> Result<(), Self::Error> {
        Err(())
    }

    fn persistence_objects(
        &mut self,
        _sector: SectorId,
    ) -> Result<Vec<WorldPersistentId>, Self::Error> {
        Ok(self.object.into_iter().collect())
    }

    fn scene_persistence_restore_layout(
        &mut self,
        _sector: SectorId,
    ) -> Result<Option<ScenePersistenceRestoreLayout>, Self::Error> {
        Ok(None)
    }

    fn capture_scene_persistence(
        &mut self,
        _world: &World,
        sector: SectorId,
        _prior: &prism_world_persist::WorldState,
        _next_sequence: u64,
    ) -> Result<ScenePersistenceCapture, Self::Error> {
        Ok(ScenePersistenceCapture {
            schema: ScenePersistenceSchema::new(Vec::new()).map_err(|_| ())?,
            batch: ScenePersistenceBatch {
                deltas: Vec::new(),
                scene_snapshot: SceneInstancePersistence {
                    template: guid(sector.morton_hint() as u128),
                    instance: None,
                    properties: Vec::new(),
                    structural: Vec::new(),
                },
            },
            actor: ActorId(1),
            clock: LogicalClock(1),
            transaction_ids: Vec::new(),
            companion_transaction_id: TransactionId(9009),
            companion_object: WorldPersistentId(9009),
            companion_field: FieldId(9009),
        })
    }

    fn replay_cell_persistence(
        &mut self,
        world: &mut World,
        _sector: SectorId,
        states: &[CellPersistenceState],
        _scene_snapshot: Option<&SceneInstancePersistence>,
    ) -> Result<(), Self::Error> {
        self.replay_calls += 1;
        if self.fail_replay {
            return Err(());
        }
        let Some(object) = self.object else {
            return Ok(());
        };
        let Some(OverrideValue::Integer(value)) = states
            .iter()
            .find(|state| state.object == object)
            .and_then(|state| state.state.get(FieldId(1)))
        else {
            return Ok(());
        };
        let Some(root) = self.root else {
            return Err(());
        };
        let Ok(value) = u32::try_from(*value) else {
            return Err(());
        };
        let Some(mut marker) = world.get_mut::<CellMarker>(root) else {
            return Err(());
        };
        marker.0 = value;
        Ok(())
    }
}

/// What [`Trees::replay_instance_overrides`] saw on one staged instance.
///
/// The callback receives `&mut World`, so it is the fixture's stand-in for a
/// production despawn hook that re-enters the world in the middle of the
/// transaction: it is the only place from which the pre-publication window can
/// be observed at all.
struct CallbackObservation {
    /// Template of the instance whose overrides are being replayed.
    template: StableGuid,
    /// `World::entity_count()` at callback time.
    entity_count: u32,
    /// Number of entities the test asked the callback to watch.
    watched_total: usize,
    /// How many of them were still live.
    watched_alive: usize,
    /// Whether the staged replacement root already existed.
    staged_root_alive: bool,
}

/// Tree-side fixture: templates `1 -> [2]`, `2` leaf, `3` leaf. Template `1`
/// spans two entities, so a partially published tree is visible through
/// `World::entity_count`.
struct Trees {
    templates: BTreeMap<StableGuid, SceneTemplate>,
    fail_replay_for: Option<StableGuid>,
    /// Entities the callback must find alive; empty in the pre-existing tests.
    watch: RefCell<Vec<Entity>>,
    /// Callback observations, in call order.
    observed: RefCell<Vec<CallbackObservation>>,
}

impl Trees {
    fn new() -> Self {
        let mut templates = BTreeMap::new();
        for (id, children) in [
            (1u128, vec![(1u32, 2u128)]),
            (2, Vec::new()),
            (3, Vec::new()),
        ] {
            let Some(template) = tree_template(id, &children) else {
                return Self {
                    templates: BTreeMap::new(),
                    fail_replay_for: None,
                    watch: RefCell::new(Vec::new()),
                    observed: RefCell::new(Vec::new()),
                };
            };
            templates.insert(guid(id), template);
        }
        Self {
            templates,
            fail_replay_for: None,
            watch: RefCell::new(Vec::new()),
            observed: RefCell::new(Vec::new()),
        }
    }

    /// Spawns one nested tree into `world` and registers it under its own key.
    fn install(
        &self,
        world: &mut World,
        ledger: &mut SceneTreeLedger,
        id: u128,
    ) -> Option<(SceneTreeKey, Entity)> {
        let (key, entities) = self.install_all(world, ledger, id)?;
        Some((key, *entities.first()?))
    }

    /// Spawns one nested tree and returns its key plus every entity the tree
    /// owns, so a test can watch the whole generation.
    fn install_all(
        &self,
        world: &mut World,
        ledger: &mut SceneTreeLedger,
        id: u128,
    ) -> Option<(SceneTreeKey, Vec<Entity>)> {
        let template = self.templates.get(&guid(id))?;
        let tree = spawn_nested_typed(
            world,
            template,
            tree_root_plan(),
            self,
            NestedSpawnLimits::default(),
        )
        .ok()?;
        let entities = owned_entities(self, &tree, guid(id));
        let key = ledger.register(guid(id), tree);
        Some((key, entities))
    }
}

/// Collects every entity one nested tree owns, including its nested children.
///
/// Each fixture template plans a fixed entity count, so the count is resolved
/// through the provider's own template table rather than guessed.
fn owned_entities(trees: &Trees, tree: &SceneTreeSpawn, template: StableGuid) -> Vec<Entity> {
    let mut entities = Vec::new();
    let locals = trees
        .templates
        .get(&template)
        .map_or(0, SceneTemplate::entity_count);
    for local in 0..locals {
        if let Some(entity) = tree.root.resolve(LocalEntityId::new(local)) {
            entities.push(entity);
        }
    }
    if entities.is_empty() {
        entities.extend(tree.root.root);
    }
    for child in &tree.children {
        entities.extend(owned_entities(trees, &child.tree, child.template));
    }
    entities
}

/// Returns `(stages, instances)` by which the process-wide abandoned-stage
/// counter grew, so every test can assert "this path abandoned nothing".
fn leak_delta(before: NestedStageLeaks) -> (usize, usize) {
    let after = abandoned_nested_stage_leaks();
    (
        after.stages.saturating_sub(before.stages),
        after.instances.saturating_sub(before.instances),
    )
}

impl NestedSceneProvider for Trees {
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&guid)
    }

    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let mut typed = TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), TreeMarker(1));
        if self
            .templates
            .get(&guid)
            .is_some_and(|template| template.entity_count() > 1)
        {
            typed = typed.with_bundle(LocalEntityId::new(1), TreeMarker(1));
        }
        Ok(typed)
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
        // The world is exclusively borrowed here, so this is the only point from
        // which the transaction's pre-publication state can be observed at all.
        // Record it instead of asserting, so the test can report every field.
        {
            let watch = self.watch.borrow();
            if !watch.is_empty() {
                self.observed.borrow_mut().push(CallbackObservation {
                    template,
                    entity_count: world.entity_count(),
                    watched_total: watch.len(),
                    watched_alive: watch
                        .iter()
                        .filter(|entity| world.contains(**entity))
                        .count(),
                    staged_root_alive: replacement.root.is_some_and(|root| world.contains(root)),
                });
            }
        }
        let root = replacement.root.ok_or(NestedProviderError::Unavailable)?;
        let mut marker = world
            .get_mut::<TreeMarker>(root)
            .ok_or(NestedProviderError::Unavailable)?;
        marker.0 = 2;
        Ok(())
    }
}

/// One persistence log holding the single transaction every persistence test
/// replays; `object` is the object the cell provider reports for both cells.
fn persistence_log(object: WorldPersistentId) -> Option<AppendOnlyLog> {
    let delta = OverrideDelta::single(FieldId(1), OverrideValue::Integer(55)).ok()?;
    let inverse = OverrideDelta::single(FieldId(1), OverrideValue::Integer(7)).ok()?;
    let transaction = Transaction::new(
        TransactionId(0x5151),
        ActorId(1),
        LogicalClock(1),
        0,
        object,
        delta,
        inverse,
    )
    .ok()?;
    let mut log = AppendOnlyLog::new();
    log.append(transaction).ok()?;
    Some(log)
}

#[test]
fn unified_reload_commits_cells_and_trees_together() {
    let first = sector(10);
    let second = sector(11);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    let three = trees.install(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);

    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let old_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    let before = host.world().entity_count();
    let candidates = ledger.candidates();
    assert_eq!(candidates.len(), 2);

    let result = host.reload_cells_and_trees_atomic(
        &[second, first],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(result.is_ok(), "unified reload must commit: {result:?}");
    let Ok(outcome) = result else {
        return;
    };

    assert_eq!(outcome.cells, vec![first, second]);
    assert_eq!(outcome.trees, candidates);
    assert_eq!(outcome.persistence_snapshot, None);
    let new_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    assert!(!new_cells.iter().any(|new| old_cells.contains(new)));
    assert!(new_cells.iter().all(|root| match root {
        Some(root) => host.world().contains(*root),
        None => false,
    }));
    assert!(old_cells.iter().all(|old| match old {
        Some(old) => !host.world().contains(*old),
        None => true,
    }));

    let new_one = ledger.root(key_one);
    let new_three = ledger.root(key_three);
    assert!(new_one.is_some() && new_one != Some(old_one));
    assert!(new_three.is_some() && new_three != Some(old_three));
    assert!(!host.world().contains(old_one));
    assert!(!host.world().contains(old_three));
    assert_eq!(ledger.len(), 2);
    assert!(ledger.pending_invalidations().is_empty());
    assert_eq!(host.world().entity_count(), before);
    assert_eq!(host.provider().stage_attempts, 2);
}

#[test]
fn unified_reload_with_persistence_replays_one_snapshot_for_both_sides() {
    let first = sector(20);
    let second = sector(21);
    let object = WorldPersistentId(0x5151);
    let log = persistence_log(object);
    assert!(log.is_some(), "persistence fixture must build");
    let Some(log) = log else {
        return;
    };
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    assert!(one.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = one else {
        return;
    };

    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            object: Some(object),
            ..Cells::default()
        },
    );
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let candidates = ledger.candidates();
    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        Some(&log),
    );
    assert!(
        result.is_ok(),
        "persistent unified reload must commit: {result:?}"
    );
    let Ok(outcome) = result else {
        return;
    };
    assert_eq!(outcome.persistence_snapshot, Some(1));
    assert_eq!(outcome.cells, vec![first, second]);
    assert_eq!(outcome.trees, vec![key]);
    assert_eq!(log.len(), 1, "the transaction must not append to the log");
    assert_eq!(host.provider().stage_attempts, 2);
    assert_eq!(
        host.provider().replay_calls,
        2,
        "every cell replays the same snapshot"
    );
    let replayed = [first, second].map(|sector| {
        let root = host.loaded_cell(sector).and_then(|cell| cell.root);
        root.and_then(|root| host.world().get::<CellMarker>(root).map(|marker| marker.0))
    });
    assert_eq!(replayed, [Some(55), Some(55)]);
    let new_tree = ledger.root(key);
    assert!(new_tree.is_some() && new_tree != Some(old_tree));
    assert!(!host.world().contains(old_tree));
    assert_eq!(
        new_tree.and_then(|root| host.world().get::<TreeMarker>(root).map(|marker| marker.0)),
        Some(2)
    );
}

#[test]
fn duplicate_tree_candidates_are_rejected_before_staging() {
    let first = sector(30);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    assert!(one.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = one else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());
    let old_cell = host.loaded_cell(first).and_then(|cell| cell.root);
    let before = host.world().entity_count();

    let result = host.reload_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &[key, key],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert_eq!(
        result,
        Err(SceneReloadError::Tree(SceneTreeStageError::DuplicateTree(
            key
        )))
    );
    assert_eq!(host.provider().stage_attempts, 0);
    assert_eq!(host.loaded_cell(first).and_then(|cell| cell.root), old_cell);
    assert_eq!(ledger.root(key), Some(old_tree));
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger.pending_invalidations(), vec![guid(1)]);
    assert_eq!(host.world().entity_count(), before);
}

#[test]
fn cell_staging_failure_leaves_cells_and_trees_intact() {
    let first = sector(40);
    let second = sector(41);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    assert!(one.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = one else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            fail_stage_on: Some(2),
            ..Cells::default()
        },
    );
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let old_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    let before = host.world().entity_count();
    let candidates = ledger.candidates();

    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert_eq!(
        result,
        Err(SceneReloadError::Cell(SceneEcsHostError::Provider(())))
    );
    assert_eq!(host.provider().stage_attempts, 2);
    assert_eq!(
        [
            host.loaded_cell(first).and_then(|cell| cell.root),
            host.loaded_cell(second).and_then(|cell| cell.root),
        ],
        old_cells
    );
    assert!(old_cells.iter().all(|old| match old {
        Some(old) => host.world().contains(*old),
        None => false,
    }));
    assert_eq!(ledger.root(key), Some(old_tree));
    assert!(host.world().contains(old_tree));
    assert_eq!(ledger.pending_invalidations(), vec![guid(1)]);
    assert_eq!(host.world().entity_count(), before);
}

#[test]
fn tree_candidate_failure_restores_every_old_tree() {
    let first = sector(50);
    let (mut world, mut trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    let three = trees.install(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
    // Template 1 stages first, template 3 then fails, so the batch must also
    // roll back the sibling it already staged.
    trees.fail_replay_for = Some(guid(3));
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());
    let old_cell = host.loaded_cell(first).and_then(|cell| cell.root);
    let before = host.world().entity_count();

    let result = host.reload_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &[key_three, key_one],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(
        matches!(
            result,
            Err(SceneReloadError::Tree(SceneTreeStageError::Candidate(_)))
        ),
        "the tree half must fail after staging a sibling: {result:?}"
    );
    let Err(SceneReloadError::Tree(SceneTreeStageError::Candidate(failure))) = result else {
        return;
    };
    assert_eq!(
        failure.cause,
        NestedInstantiateError::Provider(NestedProviderError::Unavailable)
    );
    assert_eq!(failure.candidates, vec![key_one, key_three]);
    assert_eq!(host.provider().stage_attempts, 1);
    assert_eq!(host.loaded_cell(first).and_then(|cell| cell.root), old_cell);
    assert_eq!(ledger.root(key_one), Some(old_one));
    assert_eq!(ledger.root(key_three), Some(old_three));
    assert!(host.world().contains(old_one) && host.world().contains(old_three));
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger.pending_invalidations(), vec![guid(1), guid(3)]);
    assert_eq!(host.world().entity_count(), before);
}

#[test]
fn persistence_replay_failure_keeps_cells_trees_and_pending() {
    let first = sector(60);
    let second = sector(61);
    let object = WorldPersistentId(0x5151);
    let log = persistence_log(object);
    assert!(log.is_some(), "persistence fixture must build");
    let Some(log) = log else {
        return;
    };
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    assert!(one.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = one else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            object: Some(object),
            fail_replay: true,
            ..Cells::default()
        },
    );
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let old_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    let before = host.world().entity_count();
    let candidates = ledger.candidates();

    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        Some(&log),
    );
    assert_eq!(
        result,
        Err(SceneReloadError::Cell(SceneEcsHostError::Provider(())))
    );
    assert_eq!(host.provider().replay_calls, 1);
    assert_eq!(
        [
            host.loaded_cell(first).and_then(|cell| cell.root),
            host.loaded_cell(second).and_then(|cell| cell.root),
        ],
        old_cells
    );
    assert_eq!(ledger.root(key), Some(old_tree));
    assert!(host.world().contains(old_tree));
    assert_eq!(ledger.pending_invalidations(), vec![guid(1)]);
    assert_eq!(host.world().entity_count(), before);
    assert_eq!(log.len(), 1);
}

#[test]
fn missing_tree_anchor_is_rejected_before_staging() {
    let first = sector(70);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    assert!(one.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = one else {
        return;
    };
    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());
    let old_cell = host.loaded_cell(first).and_then(|cell| cell.root);

    // Simulates a tree whose root anchor was destroyed outside the registry: a
    // dead anchor can never be committed, so the batch must be rejected before
    // any cell is staged.
    assert!(host.world_mut().despawn(old_tree));

    let result = host.reload_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &[key],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert_eq!(
        result,
        Err(SceneReloadError::Tree(
            SceneTreeStageError::TreeAnchorMissing(key)
        ))
    );
    assert_eq!(host.provider().stage_attempts, 0);
    assert_eq!(host.loaded_cell(first).and_then(|cell| cell.root), old_cell);
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger.pending_invalidations(), vec![guid(1)]);
}

/// One full commit run; `reverse` flips the caller-supplied order of both halves
/// without changing the input set.
fn commit_run(reverse: bool) -> Option<(Vec<SectorId>, Vec<SceneTreeKey>, u32)> {
    let sectors = [sector(80), sector(81), sector(82)];
    let (mut world, trees, mut ledger) = fixture();
    trees.install(&mut world, &mut ledger, 1)?;
    trees.install(&mut world, &mut ledger, 3)?;
    ledger.admit_invalidations(&[guid(1), guid(3)]);
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for item in sectors {
        SceneHost::load_cell(&mut host, item).ok()?;
    }
    let mut input = sectors.to_vec();
    let mut candidates = ledger.candidates();
    if reverse {
        input.reverse();
        candidates.reverse();
    }
    let outcome = host
        .reload_cells_and_trees_atomic(
            &input,
            &mut ledger,
            &candidates,
            &trees,
            NestedSpawnLimits::default(),
            None,
        )
        .ok()?;
    Some((outcome.cells, outcome.trees, host.world().entity_count()))
}

#[test]
fn unified_reload_commit_order_is_deterministic() {
    let forward = commit_run(false);
    let backward = commit_run(true);
    assert!(
        forward.is_some() && backward.is_some(),
        "both runs must commit"
    );
    assert_eq!(forward, backward);
    let Some((cells, trees, _)) = forward else {
        return;
    };
    assert_eq!(cells, vec![sector(80), sector(81), sector(82)]);
    assert!(trees.windows(2).all(|pair| pair[0] < pair[1]));
}

/// One staged-then-aborted cell run, returning the reported failure so two
/// caller orders can be compared.
fn cell_failure_run(reverse: bool) -> Option<SceneReloadError<()>> {
    let sectors = [sector(90), sector(91)];
    let (mut world, trees, mut ledger) = fixture();
    trees.install(&mut world, &mut ledger, 1)?;
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            fail_stage_on: Some(2),
            ..Cells::default()
        },
    );
    for item in sectors {
        SceneHost::load_cell(&mut host, item).ok()?;
    }
    let mut input = sectors.to_vec();
    if reverse {
        input.reverse();
    }
    let candidates = ledger.candidates();
    host.reload_cells_and_trees_atomic(
        &input,
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    )
    .err()
}

/// One staged-then-aborted tree run, returning the reported failure so two
/// candidate orders can be compared.
fn tree_failure_run(reverse: bool) -> Option<SceneReloadError<()>> {
    let (mut world, mut trees, mut ledger) = fixture();
    trees.install(&mut world, &mut ledger, 1)?;
    trees.install(&mut world, &mut ledger, 3)?;
    trees.fail_replay_for = Some(guid(3));
    ledger.admit_invalidations(&[guid(1), guid(3)]);
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    SceneHost::load_cell(&mut host, sector(92)).ok()?;
    let mut candidates = ledger.candidates();
    if reverse {
        candidates.reverse();
    }
    host.reload_cells_and_trees_atomic(
        &[sector(92)],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    )
    .err()
}

#[test]
fn unified_reload_failure_point_is_deterministic() {
    let cell_forward = cell_failure_run(false);
    let cell_backward = cell_failure_run(true);
    assert!(
        cell_forward.is_some() && cell_backward.is_some(),
        "both cell runs must fail"
    );
    assert_eq!(cell_forward, cell_backward);
    assert_eq!(
        cell_forward,
        Some(SceneReloadError::Cell(SceneEcsHostError::Provider(())))
    );

    let tree_forward = tree_failure_run(false);
    let tree_backward = tree_failure_run(true);
    assert!(
        tree_forward.is_some() && tree_backward.is_some(),
        "both tree runs must fail"
    );
    assert_eq!(tree_forward, tree_backward);
    assert!(
        matches!(
            tree_forward,
            Some(SceneReloadError::Tree(SceneTreeStageError::Candidate(_)))
        ),
        "the tree half must report a candidate failure: {tree_forward:?}"
    );
    let Some(SceneReloadError::Tree(SceneTreeStageError::Candidate(failure))) = tree_forward else {
        return;
    };
    assert_eq!(failure.candidates.len(), 2);
    assert!(failure.candidates.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn pending_reload_entry_point_drives_the_same_transaction() {
    let first = sector(100);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install(&mut world, &mut ledger, 1);
    let three = trees.install(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, _old_three))) = (one, three) else {
        return;
    };
    // Only template 3 is invalidated, so template 1's tree must be left alone
    // even though it is a registered candidate.
    assert_eq!(ledger.admit_invalidations(&[guid(3)]), 1);
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());

    let result = host.reload_pending_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(result.is_ok(), "pending reload must commit: {result:?}");
    let Ok(outcome) = result else {
        return;
    };
    assert_eq!(outcome.trees, vec![key_three]);
    assert_eq!(ledger.root(key_one), Some(old_one));
    assert!(host.world().contains(old_one));
    assert!(ledger.pending_invalidations().is_empty());
    assert_eq!(ledger.len(), 2);
}

#[test]
fn previous_trees_stay_resolvable_inside_the_provider_callback() {
    let first = sector(80);
    let second = sector(81);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install_all(&mut world, &mut ledger, 1);
    let three = trees.install_all(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    assert_eq!(
        old_one.len(),
        4,
        "template 1 owns two entities plus the two of its nested template 2"
    );
    assert_eq!(old_three.len(), 2, "template 3 plans two entities");
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
    let mut watched = old_one.clone();
    watched.extend(old_three.iter().copied());
    *trees.watch.borrow_mut() = watched;

    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let before = host.world().entity_count();
    let candidates = ledger.candidates();
    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(result.is_ok(), "unified reload must commit: {result:?}");

    let observed = trees.observed.borrow();
    assert_eq!(
        observed.len(),
        3,
        "one callback per staged instance: 1, its child 2, and 3"
    );
    let mut templates = observed
        .iter()
        .map(|seen| seen.template)
        .collect::<Vec<_>>();
    templates.sort_unstable();
    assert_eq!(templates, vec![guid(1), guid(2), guid(3)]);
    for seen in observed.iter() {
        assert_eq!(
            seen.watched_alive, seen.watched_total,
            "every previous tree entity must still be live during staging"
        );
        assert_eq!(
            seen.watched_total, 6,
            "every entity of both previous trees must be watched"
        );
        assert!(
            seen.staged_root_alive,
            "the staged generation must already be live beside it"
        );
        assert!(
            seen.entity_count > before,
            "the staged generation adds entities: {} <= {before}",
            seen.entity_count
        );
        assert!(
            seen.entity_count <= before + 8,
            "only the two staged cells and six staged tree entities may exist: {} > {}",
            seen.entity_count,
            before + 8
        );
    }
    drop(observed);

    let new_one = ledger.root(key_one);
    let new_three = ledger.root(key_three);
    assert!(new_one.is_some() && new_three.is_some());
    assert!(new_one != Some(old_one[0]) && new_three != Some(old_three[0]));
    assert!(host.world().contains(new_one.unwrap_or(old_one[0])));
    assert_eq!(
        host.world().entity_count(),
        before,
        "publication must not change the entity count"
    );
}

#[test]
fn publication_retires_previous_trees_after_cells_take_ownership() {
    let first = sector(90);
    let second = sector(91);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install_all(&mut world, &mut ledger, 1);
    let three = trees.install_all(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    let mut old_trees = old_one.clone();
    old_trees.extend(old_three.iter().copied());
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);

    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let old_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    let before = host.world().entity_count();
    let candidates = ledger.candidates();
    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &candidates,
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(result.is_ok(), "unified reload must commit: {result:?}");
    let Ok(outcome) = result else {
        return;
    };
    assert_eq!(outcome.trees, candidates);

    // Cells: both sectors switched to a new owner and the old roots are gone.
    let new_cells = [
        host.loaded_cell(first).and_then(|cell| cell.root),
        host.loaded_cell(second).and_then(|cell| cell.root),
    ];
    assert!(new_cells.iter().all(|new| match new {
        Some(root) => host.world().contains(*root),
        None => false,
    }));
    assert!(!new_cells.iter().any(|new| old_cells.contains(new)));
    assert!(old_cells.iter().all(|old| match old {
        Some(old) => !host.world().contains(*old),
        None => true,
    }));

    // Trees: every previous entity is gone, the staged generation owns the key
    // and still resolves to the template it was generated from.
    for old in old_trees.iter() {
        assert!(
            !host.world().contains(*old),
            "previous tree entity survived"
        );
    }
    for (key, template) in [(key_one, guid(1)), (key_three, guid(3))] {
        let root = ledger.root(key);
        assert!(root.is_some(), "the staged tree must own its key");
        let Some(root) = root else { continue };
        assert!(host.world().contains(root));
        assert!(!old_trees.contains(&root), "the staged tree must be new");
        assert_eq!(
            host.world()
                .get::<SceneInstance>(root)
                .map(|seen| seen.template),
            Some(template)
        );
        assert_eq!(
            host.world().get::<TreeMarker>(root).map(|marker| marker.0),
            Some(2),
            "provider overrides must be replayed onto the published tree"
        );
    }
    assert_eq!(ledger.len(), 2);
    assert!(ledger.pending_invalidations().is_empty());
    assert_eq!(
        host.world().entity_count(),
        before,
        "both halves must replace in place"
    );
}

#[test]
fn failure_before_cell_publication_keeps_every_previous_tree() {
    // Case 1: the tree half fails after staging a sibling, so the transaction
    // must discard the staged cell batch and roll the staged tree back.
    let first = sector(100);
    let (mut world, mut trees, mut ledger) = fixture();
    let one = trees.install_all(&mut world, &mut ledger, 1);
    let three = trees.install_all(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    let mut old_trees = old_one.clone();
    old_trees.extend(old_three.iter().copied());
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
    trees.fail_replay_for = Some(guid(3));
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());
    let old_cell = host.loaded_cell(first).and_then(|cell| cell.root);
    let before = host.world().entity_count();

    let result = host.reload_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &[key_three, key_one],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    let Err(SceneReloadError::Tree(SceneTreeStageError::Candidate(failure))) = result else {
        return;
    };
    assert_eq!(failure.candidates, vec![key_one, key_three]);
    assert_eq!(
        failure.cause,
        NestedInstantiateError::Provider(NestedProviderError::Unavailable)
    );
    assert_eq!(
        host.provider().stage_attempts,
        1,
        "the cell half staged before the tree half failed"
    );
    assert_eq!(host.loaded_cell(first).and_then(|cell| cell.root), old_cell);
    for old in old_trees.iter() {
        assert!(
            host.world().contains(*old),
            "previous tree entity was retired"
        );
    }
    assert_eq!(ledger.root(key_one), Some(old_one[0]));
    assert_eq!(ledger.root(key_three), Some(old_three[0]));
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger.pending_invalidations(), vec![guid(1), guid(3)]);
    assert_eq!(host.world().entity_count(), before);

    // Case 2: the cell half fails, so the tree half never stages anything and
    // every previous tree must still be untouched and resolvable.
    let second = sector(101);
    let (mut world, trees, mut ledger) = fixture();
    let one = trees.install_all(&mut world, &mut ledger, 1);
    let three = trees.install_all(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, old_one)), Some((key_three, old_three))) = (one, three) else {
        return;
    };
    let mut old_trees = old_one.clone();
    old_trees.extend(old_three.iter().copied());
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            fail_stage_on: Some(2),
            ..Cells::default()
        },
    );
    for sector in [first, second] {
        assert!(SceneHost::load_cell(&mut host, sector).is_ok());
    }
    let before = host.world().entity_count();

    let result = host.reload_cells_and_trees_atomic(
        &[first, second],
        &mut ledger,
        &[key_one, key_three],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert_eq!(
        result,
        Err(SceneReloadError::Cell(SceneEcsHostError::Provider(())))
    );
    assert_eq!(host.provider().stage_attempts, 2);
    assert!(
        trees.observed.borrow().is_empty(),
        "a cell failure must not stage a single tree"
    );
    for old in old_trees.iter() {
        assert!(
            host.world().contains(*old),
            "previous tree entity was retired"
        );
    }
    assert_eq!(ledger.root(key_one), Some(old_one[0]));
    assert_eq!(ledger.root(key_three), Some(old_three[0]));
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger.pending_invalidations(), vec![guid(1), guid(3)]);
    assert_eq!(host.world().entity_count(), before);
}

#[test]
fn no_path_abandons_a_staged_generation() {
    let first = sector(110);
    let (mut world, mut trees, mut ledger) = fixture();
    let one = trees.install_all(&mut world, &mut ledger, 1);
    let three = trees.install_all(&mut world, &mut ledger, 3);
    assert!(one.is_some() && three.is_some(), "tree fixture must spawn");
    let (Some((key_one, _)), Some((key_three, _))) = (one, three) else {
        return;
    };
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    assert!(SceneHost::load_cell(&mut host, first).is_ok());
    let before = host.world().entity_count();

    // Success path, three times over: publication consumes every stage, so the
    // process-wide abandoned-stage counter must not move.
    for round in 0..3 {
        assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
        let leaks = abandoned_nested_stage_leaks();
        let candidates = ledger.candidates();
        let result = host.reload_cells_and_trees_atomic(
            &[first],
            &mut ledger,
            &candidates,
            &trees,
            NestedSpawnLimits::default(),
            None,
        );
        assert!(result.is_ok(), "round {round} must commit: {result:?}");
        assert_eq!(
            leak_delta(leaks),
            (0, 0),
            "round {round} abandoned a staged generation"
        );
        assert_eq!(host.world().entity_count(), before);
    }

    // Failure path: template 1 stages, template 3 then fails, so the rollback
    // must discard the completed stage instead of leaking it.
    assert_eq!(ledger.admit_invalidations(&[guid(1), guid(3)]), 2);
    trees.fail_replay_for = Some(guid(3));
    let leaks = abandoned_nested_stage_leaks();
    let result = host.reload_cells_and_trees_atomic(
        &[first],
        &mut ledger,
        &[key_one, key_three],
        &trees,
        NestedSpawnLimits::default(),
        None,
    );
    assert!(
        matches!(
            result,
            Err(SceneReloadError::Tree(SceneTreeStageError::Candidate(_)))
        ),
        "the tree half must fail after staging a sibling: {result:?}"
    );
    assert_eq!(
        leak_delta(leaks),
        (0, 0),
        "the rolled-back stage must be discarded, not abandoned"
    );
    assert_eq!(host.world().entity_count(), before);
}
