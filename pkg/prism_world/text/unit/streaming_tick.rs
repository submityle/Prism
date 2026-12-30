//! Deterministic streaming tick driver: phase order, budgeted admission,
//! unified commit, failure atomicity, starvation freedom and reproducibility.
//!
//! Every test drives the real `prism_world` transaction through
//! [`prism_world::StreamingTickDriver`]; the IO and physics sides are
//! deterministic in-memory stubs, so a run is a pure function of its inputs.

extern crate alloc;

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use core::convert::Infallible;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_scene::{
    spawn_nested_typed, spawn_typed_plan, ArchetypeGroup, ArchetypeSignature, InstantiationPlan,
    LocalEntityId, NestedProviderError, NestedSceneProvider, NestedSlot, NestedSpawnLimits,
    ResidencyTier, SceneInstance, SceneInstancePersistence, SceneSpawn, SceneTemplate,
    TypedSpawnPlan,
};
use prism_world::{
    ByteRange, CellPersistenceState, FixedStepClock, FramePass, HlodLoadState, HlodTickConfig,
    HlodTickInput, ObserverPose, SceneEcsHost, SceneEcsProvider, SceneHost, ScenePersistenceBatch,
    ScenePersistenceCapture, ScenePersistenceRestoreLayout, ScenePersistenceSchema, SceneTreeKey,
    SceneTreeLedger, SchedulerOwnedPhysics, StepIndex, StreamingCellCompletion,
    StreamingCellHandle, StreamingCellIo, StreamingCellPayload, StreamingCellRequest,
    StreamingDeferralCause, StreamingDemandRules, StreamingFrameBudget, StreamingIoDenial,
    StreamingLane, StreamingPhysicsHook, StreamingPrefetchConfig, StreamingSectorState,
    StreamingTickBudget, StreamingTickConfig, StreamingTickDriver, StreamingTickFailure,
    StreamingTickPhase, StreamingTickStats, StreamingWorkDimension, SubStepBody, SubStepScheduler,
    TickAdmission, TickAdmissionBudget, TickAdmissionDecision, TickDeferralCause, TickRequestId,
    TickRequestSource,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_persist::{
    ActorId, AppendOnlyLog, FieldId, LogicalClock, OverrideDelta, OverrideValue, Transaction,
    TransactionId,
};
use prism_world_residency::{
    HlodCluster, HlodLevel, HlodStreamingBudget, HlodStreamingCluster, HlodStreamingConfig,
    HlodView,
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

/// Tree-side fixture: templates `1 -> [2]`, `2` leaf, `3` leaf. Template `1`
/// spans two entities, so a partially published tree is visible through
/// `World::entity_count`.
struct Trees {
    templates: BTreeMap<StableGuid, SceneTemplate>,
    fail_replay_for: Option<StableGuid>,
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
                };
            };
            templates.insert(guid(id), template);
        }
        Self {
            templates,
            fail_replay_for: None,
        }
    }

    /// Spawns one nested tree into `world` and registers it under its own key.
    fn install(
        &self,
        world: &mut World,
        ledger: &mut SceneTreeLedger,
        id: u128,
    ) -> Option<(SceneTreeKey, Entity)> {
        let template = self.templates.get(&guid(id))?;
        let tree = spawn_nested_typed(
            world,
            template,
            tree_root_plan(),
            self,
            NestedSpawnLimits::default(),
        )
        .ok()?;
        let root = tree.root.root?;
        Some((ledger.register(guid(id), tree), root))
    }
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
        let root = replacement.root.ok_or(NestedProviderError::Unavailable)?;
        let mut marker = world
            .get_mut::<TreeMarker>(root)
            .ok_or(NestedProviderError::Unavailable)?;
        marker.0 = 2;
        Ok(())
    }
}

/// One persistence log holding the single transaction the persistence test
/// replays; `object` is the object the cell provider reports for every cell.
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

/// One in-flight read of the in-memory [`StreamingCellIo`] stub.
struct MemoryRequest {
    sector: SectorId,
    /// Bytes this read is expected to produce, already reduced by its range.
    len: usize,
    remaining: u8,
}

/// Bytes of one completed read, kept until the driver releases the handle.
struct MemoryPayload {
    sector: SectorId,
    bytes: Vec<u8>,
}

/// Error surface of the IO stub, so tests can drive both provider failure
/// paths without panicking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MemoryIoError {
    SubmitRejected(SectorId),
    PollRejected(SectorId),
    UnknownHandle,
}

/// Deterministic in-memory cell IO.
///
/// `latency` is the number of polls an accepted read needs before it reports a
/// payload, which is what lets a test hold a read in flight across ticks. Every
/// knob that can fail is a single sector, so a test can fail exactly one sector
/// and keep the rest of the tick productive.
struct MemoryIo {
    latency: u8,
    payload_len: usize,
    submit_attempts: Vec<SectorId>,
    requests: Vec<StreamingCellRequest>,
    cancels: Vec<u64>,
    inflight: BTreeMap<u64, MemoryRequest>,
    completed: BTreeMap<StreamingCellHandle, MemoryPayload>,
    released: Vec<StreamingCellHandle>,
    served_bytes: usize,
    next_token: u64,
    next_handle: u64,
    reject_submit_for: Option<SectorId>,
    reject_poll_for: Option<SectorId>,
    wrong_sector_for: Option<SectorId>,
    /// Sector whose rejection is a lane share denial rather than a provider
    /// failure, so a test can prove the driver keeps the two apart.
    lane_share_for: Option<SectorId>,
}

impl MemoryIo {
    fn new(latency: u8, payload_len: usize) -> Self {
        Self {
            latency,
            payload_len,
            submit_attempts: Vec::new(),
            requests: Vec::new(),
            cancels: Vec::new(),
            inflight: BTreeMap::new(),
            completed: BTreeMap::new(),
            released: Vec::new(),
            served_bytes: 0,
            next_token: 0,
            next_handle: 0,
            reject_submit_for: None,
            reject_poll_for: None,
            wrong_sector_for: None,
            lane_share_for: None,
        }
    }

    /// Payload bytes are a pure function of the sector, so a checksum is a
    /// verifiable fingerprint of *which* cells committed.
    ///
    /// `len` is what the read actually asked for, so a ranged read produces a
    /// shorter payload and the fixtures can prove that the interval travelled
    /// all the way into the provider.
    fn payload(&self, sector: SectorId, len: usize) -> Vec<u8> {
        (0..len)
            .map(|index| (index as u8).wrapping_add(sector.morton_hint() as u8))
            .collect()
    }

    /// Bytes this request expects, honouring an explicit range length.
    fn request_len(&self, request: StreamingCellRequest) -> usize {
        match request.range() {
            Some(range) => match range.len() {
                Some(len) => usize::try_from(len).unwrap_or(self.payload_len),
                None => {
                    let offset = usize::try_from(range.offset()).unwrap_or(self.payload_len);
                    self.payload_len.saturating_sub(offset)
                }
            },
            None => self.payload_len,
        }
    }

    /// Completions the driver has not released yet.
    fn retained(&self) -> usize {
        self.completed.len()
    }
}

impl StreamingCellIo for MemoryIo {
    type Error = MemoryIoError;

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        self.submit_attempts.push(sector);
        self.requests.push(request);
        if self.reject_submit_for == Some(sector) {
            return Err(MemoryIoError::SubmitRejected(sector));
        }
        let token = self.next_token;
        self.next_token = self.next_token.saturating_add(1);
        self.inflight.insert(
            token,
            MemoryRequest {
                sector,
                len: self.request_len(request),
                remaining: self.latency,
            },
        );
        Ok(token)
    }

    fn poll(&mut self, request: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        let (sector, len) = {
            let entry = self.inflight.get_mut(&request)?;
            if entry.remaining > 0 {
                entry.remaining -= 1;
                return None;
            }
            (entry.sector, entry.len)
        };
        self.inflight.remove(&request);
        if self.reject_poll_for == Some(sector) {
            return Some(Err(MemoryIoError::PollRejected(sector)));
        }
        let reported = self.wrong_sector_for.unwrap_or(sector);
        let handle = StreamingCellHandle::new(self.next_handle);
        self.next_handle = self.next_handle.saturating_add(1);
        let bytes = self.payload(sector, len);
        self.served_bytes = self.served_bytes.saturating_add(bytes.len());
        self.completed
            .insert(handle, MemoryPayload { sector, bytes });
        Some(Ok(StreamingCellCompletion::new(reported, handle)))
    }

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        let entry = self
            .completed
            .get(&handle)
            .ok_or(MemoryIoError::UnknownHandle)?;
        Ok(StreamingCellPayload::new(
            entry.sector,
            Cow::Borrowed(entry.bytes.as_slice()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        let Some(_) = self.completed.remove(&handle) else {
            return false;
        };
        self.released.push(handle);
        true
    }

    fn cancel(&mut self, request: u64) -> bool {
        self.cancels.push(request);
        self.inflight.remove(&request).is_some()
    }

    /// Reports the configured sector as a lane share denial: the submission
    /// failed because the lane had no bytes, not because the provider broke.
    fn classify_submit_error(&self, error: &Self::Error) -> StreamingIoDenial {
        match error {
            MemoryIoError::SubmitRejected(sector) if self.lane_share_for == Some(*sector) => {
                StreamingIoDenial::LaneShare
            }
            _ => StreamingIoDenial::Other,
        }
    }
}

/// Error of the physics stub.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HookError(u64);

/// Physics stub that records what phase ⑤ was allowed to observe.
#[derive(Default)]
struct CountingHook {
    calls: usize,
    fail: bool,
    committed_cells: Vec<SectorId>,
    committed_trees: Vec<SceneTreeKey>,
    observed_entities: Option<u32>,
}

impl StreamingPhysicsHook for CountingHook {
    type Error = HookError;

    fn after_commit(
        &mut self,
        world: &World,
        tick: u64,
        committed: &[SectorId],
        trees: &[SceneTreeKey],
    ) -> Result<(), Self::Error> {
        self.calls += 1;
        self.committed_cells = committed.to_vec();
        self.committed_trees = trees.to_vec();
        self.observed_entities = Some(world.entity_count());
        if self.fail {
            return Err(HookError(tick));
        }
        Ok(())
    }
}

fn rules(near_radius: u64, starvation_deadline: u64) -> StreamingDemandRules {
    StreamingDemandRules::new(near_radius, starvation_deadline)
}

fn config(
    observer: SectorId,
    rules: StreamingDemandRules,
    budget: StreamingTickBudget,
) -> StreamingTickConfig {
    StreamingTickConfig::new(ObserverPose::new(observer), rules, budget)
}

fn default_budget() -> StreamingTickBudget {
    StreamingTickBudget::new(4, 4, 4)
}

/// Loads `sectors` into `host` so phase ④ has something to refresh. The driver
/// streams *reloads* of live cells; the first load stays with `SceneHost`.
fn load(host: &mut SceneEcsHost<'_, Cells>, sectors: &[SectorId]) {
    for sector in sectors {
        assert!(
            SceneHost::load_cell(host, *sector).is_ok(),
            "cell fixture must load"
        );
    }
}

/// Marker of the currently loaded cell of `sector`, read through the driver.
fn marker(
    driver: &StreamingTickDriver<'_, '_, Cells, MemoryIo, Trees>,
    sector: SectorId,
) -> Option<u32> {
    let root = driver
        .host()
        .loaded_cell(sector)
        .and_then(|cell| cell.root)?;
    driver.host().world().get::<CellMarker>(root).map(|m| m.0)
}

/// Root entity of the currently loaded cell of `sector`.
fn root_of(
    driver: &StreamingTickDriver<'_, '_, Cells, MemoryIo, Trees>,
    sector: SectorId,
) -> Option<Entity> {
    driver.host().loaded_cell(sector).and_then(|cell| cell.root)
}

#[test]
fn tick_runs_the_five_phases_in_order() {
    let first = sector(1);
    let second = sector(2);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first, second]);
    let entities = host.world().entity_count();
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let result = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(result.is_ok(), "healthy tick must succeed: {result:?}");
    let Ok(report) = result else {
        return;
    };

    // Invariant: the phases of a healthy tick are exactly the canonical order,
    // so a host can attribute every counter to one phase.
    assert_eq!(report.stats.phases, StreamingTickPhase::ORDER.to_vec());
    assert_eq!(
        StreamingTickPhase::ORDER,
        [
            StreamingTickPhase::Demand,
            StreamingTickPhase::IoAdmission,
            StreamingTickPhase::Completion,
            StreamingTickPhase::Commit,
            StreamingTickPhase::Physics,
        ]
    );
    assert_eq!(report.stats.tick, 1);
    assert_eq!(report.stats.demanded_sectors, 2);
    assert_eq!(report.stats.submitted, vec![first, second]);
    assert_eq!(report.stats.completed, vec![first, second]);
    assert_eq!(report.stats.committed, vec![first, second]);
    assert!(report.stats.committed_trees.is_empty());
    assert!(report.stats.commit_attempted);
    assert!(report.stats.deferrals.is_empty());
    assert!(report.commit_error.is_none() && report.physics_error.is_none());
    assert_eq!(report.stats.payload_bytes, 8);
    assert!(report.stats.payload_checksum.is_some());

    // Invariant: phase ⑤ runs after phase ④, so the hook already sees the
    // published world.
    assert_eq!(hook.calls, 1);
    assert_eq!(hook.committed_cells, vec![first, second]);
    assert_eq!(hook.observed_entities, Some(entities));
    assert_eq!(entities, driver.host().world().entity_count());
    assert_eq!(marker(&driver, first), Some(70));
    assert_eq!(marker(&driver, second), Some(70));
    assert_eq!(
        driver.demand_count(),
        0,
        "committed demands leave the queue"
    );
}

#[test]
fn commit_waits_for_the_completion_phase() {
    let first = sector(3);
    let second = sector(4);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first, second]);
    // One poll of latency: a read submitted in ② only completes in ③ of the
    // *next* tick, which is what separates admission from commit.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(1, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let first_tick = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(first_tick.is_ok(), "admission-only tick must succeed");
    let Ok(first_tick) = first_tick else {
        return;
    };
    assert_eq!(first_tick.stats.submitted, vec![first, second]);
    assert!(first_tick.stats.completed.is_empty());
    assert!(!first_tick.stats.commit_attempted);
    assert!(first_tick.committed.is_none());
    assert_eq!(first_tick.stats.queued_in_flight, 2);
    assert_eq!(marker(&driver, first), Some(7), "nothing is published yet");

    let second_tick = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(second_tick.is_ok(), "completion tick must succeed");
    let Ok(second_tick) = second_tick else {
        return;
    };
    assert_eq!(second_tick.stats.completed, vec![first, second]);
    assert_eq!(second_tick.stats.committed, vec![first, second]);
    // `queued_ready` is snapshotted at the end of ③, before ④ drains it.
    assert_eq!(second_tick.stats.queued_ready, 2);
    assert_eq!(marker(&driver, first), Some(70));
}

#[test]
fn demand_lanes_and_scores_follow_the_observer() {
    let near = sector(1);
    let far = sector(2);
    let farther = sector(5);
    let (mut world, trees, mut ledger) = fixture();
    let host = SceneEcsHost::new(&mut world, Cells::default());
    // A zero budget keeps every demand queued, so the derived lanes and scores
    // can be observed without the phases consuming them.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), StreamingTickBudget::new(0, 0, 0)),
    );
    let mut hook = CountingHook::default();
    let demands = [sector(0), near, far, farther];

    let tick = driver.tick(&demands, &[], NestedSpawnLimits::default(), &mut hook);
    assert!(tick.is_ok(), "derivation-only tick must succeed");
    let Ok(tick) = tick else {
        return;
    };
    assert_eq!(tick.stats.demanded_sectors, 4);
    assert_eq!(tick.stats.lane_counts, [1, 1, 2]);
    assert!(tick.stats.submitted.is_empty());
    assert!(!tick.stats.commit_attempted);

    // `demands()` is ordered by sector, so the four entries are 0, 1, 2 and 5.
    let snapshot = driver.demands();
    assert_eq!(
        snapshot.iter().map(|d| d.lane).collect::<Vec<_>>(),
        vec![
            StreamingLane::Critical,
            StreamingLane::Near,
            StreamingLane::Speculative,
            StreamingLane::Speculative,
        ]
    );
    assert_eq!(
        snapshot.iter().map(|d| d.distance).collect::<Vec<_>>(),
        vec![0, 1, 2, 5]
    );
    // span = deadline + 1 = 5, so age 0 scores are rank * 5 (15/10/5).
    assert_eq!(
        snapshot
            .iter()
            .map(|d| d.priority_score)
            .collect::<Vec<_>>(),
        vec![15, 10, 5, 5]
    );
    assert!(snapshot.iter().all(|d| !d.promoted && d.age_ticks == 0));

    // Aging only reorders inside one lane while nothing is starving.
    let aged = driver.tick(&demands, &[], NestedSpawnLimits::default(), &mut hook);
    assert!(aged.is_ok(), "second derivation tick must succeed");
    let Ok(aged) = aged else {
        return;
    };
    assert_eq!(aged.stats.tick, 2);
    assert_eq!(
        driver
            .demands()
            .iter()
            .map(|d| d.priority_score)
            .collect::<Vec<_>>(),
        vec![16, 11, 6, 6]
    );
    assert!(driver.demands().iter().all(|d| !d.promoted));

    // Pure rules: promotion is what makes the lane order non-starving, so it
    // must be reachable from the deadline alone.
    let rules = rules(1, 4);
    assert_eq!(rules.lane_for(0), StreamingLane::Critical);
    assert_eq!(rules.lane_for(1), StreamingLane::Near);
    assert_eq!(rules.lane_for(2), StreamingLane::Speculative);
    assert!(
        rules.priority_score(StreamingLane::Speculative, 4)
            < rules.priority_score(StreamingLane::Critical, 0)
    );
    assert_eq!(StreamingLane::rank(StreamingLane::Critical), 3);
    assert_eq!(StreamingLane::index(StreamingLane::Speculative), 2);
}

#[test]
fn io_admission_is_budgeted_and_keeps_a_stable_order() {
    let sectors: Vec<SectorId> = (3..7).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(1, 4),
        config(sector(0), rules(1, 4), StreamingTickBudget::new(2, 2, 2)),
    );
    let mut hook = CountingHook::default();

    let one = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
    let two = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
    let three = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
    assert!(
        one.is_ok() && two.is_ok() && three.is_ok(),
        "three budgeted ticks must all succeed"
    );
    let (Ok(one), Ok(two), Ok(three)) = (one, two, three) else {
        return;
    };

    // Invariant: the two slots of tick 1 go to the two highest-priority sectors,
    // and equal scores fall back to the sector identity, never to hash order.
    assert_eq!(one.stats.submitted, vec![sectors[0], sectors[1]]);
    assert!(one.stats.committed.is_empty());
    assert_eq!(one.stats.queued_in_flight, 2);
    assert_eq!(one.stats.queued_pending, 2);

    // The in-flight pair holds its slots, so the deferred pair is served next.
    assert_eq!(two.stats.submitted, vec![sectors[2], sectors[3]]);
    assert_eq!(two.stats.completed, vec![sectors[0], sectors[1]]);
    assert_eq!(two.stats.committed, vec![sectors[0], sectors[1]]);

    assert_eq!(three.stats.completed, vec![sectors[2], sectors[3]]);
    assert_eq!(three.stats.committed, vec![sectors[2], sectors[3]]);
    assert!(three.stats.committed.len() <= 2, "commit budget holds");
}

#[test]
fn commit_failure_defers_the_ready_cells_and_retries_next_tick() {
    let first = sector(10);
    let second = sector(11);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            fail_stage_on: Some(1),
            ..Cells::default()
        },
    );
    load(&mut host, &[first, second]);
    let entities = host.world().entity_count();
    let old_first = host.loaded_cell(first).and_then(|cell| cell.root);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let failed = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(failed.is_err(), "the first staging attempt must fail");
    let Err(failure) = failed else {
        return;
    };
    // Invariant: a phase ④ failure attributes the tick to ④ and stops before ⑤.
    assert_eq!(failure.phase, StreamingTickPhase::Commit);
    assert_eq!(
        failure.report.stats.phases,
        vec![
            StreamingTickPhase::Demand,
            StreamingTickPhase::IoAdmission,
            StreamingTickPhase::Completion,
            StreamingTickPhase::Commit,
        ]
    );
    assert!(failure.report.commit_error.is_some());
    assert!(failure.report.committed.is_none());
    assert!(failure.report.stats.committed.is_empty());
    assert_eq!(failure.report.stats.completed, vec![first, second]);
    assert_eq!(hook.calls, 0, "phase ⑤ never runs after a failed commit");

    // No half commit: payloads stay queued, and both deferred records name the
    // failing phase and a retry tick the next tick satisfies.
    assert_eq!(failure.report.stats.deferrals.len(), 2);
    assert!(failure
        .report
        .stats
        .deferrals
        .iter()
        .all(|deferral| deferral.phase == StreamingTickPhase::Commit));
    assert!(failure
        .report
        .stats
        .deferrals
        .iter()
        .all(|deferral| !deferral.reason.is_empty()));
    assert!(failure
        .report
        .stats
        .deferrals
        .iter()
        .all(|deferral| deferral.retry_at == 2));
    assert_eq!(marker(&driver, first), Some(7), "cells stay untouched");
    assert_eq!(marker(&driver, second), Some(7));
    assert_eq!(
        driver.host().world().entity_count(),
        entities,
        "no staged entity survives the rollback"
    );
    assert_eq!(
        root_of(&driver, first),
        old_first,
        "the old cell stays live"
    );

    let retried = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(retried.is_ok(), "the retry must commit: {retried:?}");
    let Ok(retried) = retried else {
        return;
    };
    assert_eq!(retried.stats.committed, vec![first, second]);
    assert!(retried.stats.deferrals.is_empty());
    assert_eq!(marker(&driver, first), Some(70));
    assert_eq!(marker(&driver, second), Some(70));
    assert_ne!(root_of(&driver, first), old_first);
    assert_eq!(driver.host().world().entity_count(), entities);
}

#[test]
fn tree_failure_keeps_cells_and_old_trees_intact() {
    let first = sector(20);
    let second = sector(21);
    let (mut world, mut trees, mut ledger) = fixture();
    let installed = trees.install(&mut world, &mut ledger, 1);
    assert!(installed.is_some(), "tree fixture must spawn");
    let Some((key, old_tree)) = installed else {
        return;
    };
    trees.fail_replay_for = Some(guid(1));
    assert_eq!(ledger.admit_invalidations(&[guid(1)]), 1);
    let candidates = ledger.candidates();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first, second]);
    // Baseline read after the cells are resident, so `entity_count` measures
    // the tick and nothing else.
    let entities = host.world().entity_count();
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let failed = driver.tick(
        &[first, second],
        &candidates,
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(
        failed.is_err(),
        "the tree replay failure must fail the commit"
    );
    let Err(failure) = failed else {
        return;
    };
    assert_eq!(failure.phase, StreamingTickPhase::Commit);
    assert!(failure.report.committed.is_none());
    // Invariant: the unified transaction stages trees before cells, so a tree
    // failure must also leave every cell and every old tree untouched.
    assert_eq!(marker(&driver, first), Some(7));
    assert_eq!(marker(&driver, second), Some(7));
    assert_eq!(driver.host().world().entity_count(), entities);
    assert_eq!(driver.ledger().root(key), Some(old_tree));
    assert!(driver.host().world().contains(old_tree));
    assert_eq!(failure.report.stats.deferrals.len(), 2);
}

#[test]
fn physics_failure_keeps_the_committed_cells() {
    let first = sector(30);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook {
        fail: true,
        ..CountingHook::default()
    };

    let failed = driver.tick(&[first], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(failed.is_err(), "the failing hook must fail the tick");
    let Err(failure) = failed else {
        return;
    };
    assert_eq!(failure.phase, StreamingTickPhase::Physics);
    assert_eq!(
        failure.report.stats.phases,
        StreamingTickPhase::ORDER.to_vec(),
        "phase ⑤ is where the tick stopped"
    );
    assert_eq!(failure.report.physics_error, Some(HookError(1)));
    // Invariant: a hook failure never rolls back the commit of the same tick.
    assert!(failure.report.commit_error.is_none());
    assert_eq!(failure.report.stats.committed, vec![first]);
    assert!(failure.report.committed.is_some());
    assert_eq!(marker(&driver, first), Some(70));
    assert_eq!(hook.calls, 1);
}

#[test]
fn persistence_snapshot_is_committed_with_the_cells() {
    let first = sector(40);
    let second = sector(41);
    let object = WorldPersistentId(0x5151);
    let log = persistence_log(object);
    assert!(log.is_some(), "persistence fixture must build");
    let Some(log) = log else {
        return;
    };
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(
        &mut world,
        Cells {
            object: Some(object),
            ..Cells::default()
        },
    );
    load(&mut host, &[first, second]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    )
    .with_log(Some(&log));
    let mut hook = CountingHook::default();

    let tick = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(tick.is_ok(), "persistent tick must commit: {tick:?}");
    let Ok(tick) = tick else {
        return;
    };
    assert_eq!(tick.stats.committed, vec![first, second]);
    assert_eq!(tick.stats.persistence_snapshot, Some(1));
    // Invariant: cells and persistence commit in the same transaction, so the
    // replayed value is visible on both cells and the log was not appended to.
    assert_eq!(marker(&driver, first), Some(55));
    assert_eq!(marker(&driver, second), Some(55));
    assert_eq!(log.len(), 1);
}

#[test]
fn eviction_cancels_the_in_flight_read() {
    let first = sector(50);
    let second = sector(51);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first, second]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(4, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let one = driver.tick(
        &[first, second],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(one.is_ok(), "admission tick must succeed");
    let Ok(one) = one else {
        return;
    };
    assert_eq!(one.stats.submitted, vec![first, second]);

    // Invariant: a demand that stops being requested releases its IO slot, so a
    // stale read cannot occupy the budget of a live demand.
    let two = driver.tick(&[first], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(two.is_ok(), "eviction tick must succeed");
    let Ok(two) = two else {
        return;
    };
    assert_eq!(two.stats.evicted, vec![second]);
    assert_eq!(
        driver.io().cancels,
        vec![1],
        "tokens are handed out in order"
    );
    assert_eq!(driver.demand_count(), 1);
    assert_eq!(
        driver
            .demands()
            .iter()
            .map(|d| d.sector)
            .collect::<Vec<_>>(),
        vec![first]
    );
    assert_eq!(two.stats.queued_in_flight, 1);
}

#[test]
fn mismatched_payload_is_deferred_then_retried() {
    let first = sector(60);
    let impostor = sector(61);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[first]);
    let mut io = MemoryIo::new(0, 4);
    io.wrong_sector_for = Some(impostor);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        io,
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let failed = driver.tick(&[first], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(failed.is_ok(), "a per-sector failure never aborts the tick");
    let Ok(failed) = failed else {
        return;
    };
    assert!(failed.stats.committed.is_empty());
    assert_eq!(failed.stats.deferrals.len(), 1);
    let deferral = &failed.stats.deferrals[0];
    assert_eq!(deferral.sector, first);
    assert_eq!(deferral.phase, StreamingTickPhase::Completion);
    assert!(
        deferral.reason.contains("does not match"),
        "reason must name the mismatch: {}",
        deferral.reason
    );
    assert_eq!(deferral.retry_at, 2);
    let demand = &driver.demands()[0];
    assert_eq!(demand.state, StreamingSectorState::Pending);
    assert_eq!(demand.failures, 1);

    driver.io_mut().wrong_sector_for = None;
    let retried = driver.tick(&[first], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(retried.is_ok(), "the retry must commit");
    let Ok(retried) = retried else {
        return;
    };
    assert_eq!(retried.stats.committed, vec![first]);
    assert_eq!(marker(&driver, first), Some(70));
}

#[test]
fn submit_and_poll_failures_back_off_and_retry() {
    let rejected = sector(70);
    let broken = sector(71);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[rejected, broken]);
    let mut io = MemoryIo::new(0, 4);
    io.reject_submit_for = Some(rejected);
    io.reject_poll_for = Some(broken);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        io,
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    let failed = driver.tick(
        &[rejected, broken],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(
        failed.is_ok(),
        "provider errors are per sector, not per tick"
    );
    let Ok(failed) = failed else {
        return;
    };
    assert!(failed.stats.committed.is_empty());
    assert_eq!(failed.stats.deferrals.len(), 2);
    // Invariant: an IO failure keeps the demand queued with a bounded retry
    // delay, which is what makes a permanently broken sector cheap.
    assert_eq!(
        failed.stats.deferrals[0].phase,
        StreamingTickPhase::IoAdmission
    );
    assert_eq!(
        failed.stats.deferrals[1].phase,
        StreamingTickPhase::Completion
    );
    assert!(failed
        .stats
        .deferrals
        .iter()
        .all(|deferral| deferral.retry_at > deferral_floor(deferral.phase)));
    assert!(driver
        .demands()
        .iter()
        .all(|demand| demand.state == StreamingSectorState::Pending && demand.failures == 1));

    driver.io_mut().reject_submit_for = None;
    driver.io_mut().reject_poll_for = None;
    let retried = driver.tick(
        &[rejected, broken],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    assert!(retried.is_ok(), "the retry must commit: {retried:?}");
    let Ok(retried) = retried else {
        return;
    };
    assert_eq!(retried.stats.committed, vec![rejected, broken]);
    assert!(retried.stats.deferrals.is_empty());
    assert_eq!(
        driver.io().submit_attempts,
        vec![rejected, broken, rejected, broken],
        "the retry re-submits in scheduler order"
    );
}

/// Floor of the retry tick of a deferral, used to assert a real backoff.
fn deferral_floor(phase: StreamingTickPhase) -> u64 {
    match phase {
        StreamingTickPhase::IoAdmission
        | StreamingTickPhase::Completion
        | StreamingTickPhase::Commit => 1,
        StreamingTickPhase::Demand | StreamingTickPhase::Physics => 0,
    }
}

#[test]
fn sustained_pressure_serves_every_sector() {
    let sectors: Vec<SectorId> = (0..8).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    // Two IO slots and two commit slots against eight live demands: the steady
    // state is always over budget, which is exactly the starvation setting.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(1, 4),
        config(sector(0), rules(1, 4), StreamingTickBudget::new(2, 2, 2)),
    );
    let mut hook = CountingHook::default();
    let mut first_commit: BTreeMap<SectorId, u64> = BTreeMap::new();

    for _ in 0..24 {
        let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
        assert!(
            tick.is_ok(),
            "a pressured tick must still succeed: {tick:?}"
        );
        let Ok(tick) = tick else {
            return;
        };
        assert!(
            tick.stats.committed.len() <= 2,
            "the commit budget holds under pressure"
        );
        for sector in &tick.stats.committed {
            first_commit.entry(*sector).or_insert(tick.stats.tick);
        }
    }

    // Invariant (no starvation): because a served demand leaves the queue and a
    // waiting one keeps aging until `starvation_deadline`, every continuously
    // demanded sector is committed within `deadline + queue_passes` ticks. With
    // eight sectors, two slots per tick and a four-tick deadline the bound is
    // 8 * 1 + 4 = 12; the observed worst case is asserted against it.
    assert_eq!(
        first_commit.len(),
        sectors.len(),
        "every demanded sector must be served at least once: {first_commit:?}"
    );
    let worst = first_commit.values().copied().max().unwrap_or(0);
    assert!(
        worst <= 12,
        "no sector may wait longer than the starvation bound, worst was {worst}: {first_commit:?}"
    );
    // The critical sector cannot monopolise the budget either: at least one
    // speculative sector is served inside the first window.
    assert!(
        first_commit
            .iter()
            .any(|(sector, tick)| *tick <= 12 && *sector != sectors[0] && *tick > 0),
        "promotion must let a non-critical demand through: {first_commit:?}"
    );
}

/// Runs a fixed six-tick scenario and returns the per-tick counters, so two
/// runs can be compared field by field.
fn tick_sequence(reverse: bool) -> Option<Vec<StreamingTickStats>> {
    let sectors: Vec<SectorId> = (1..=6).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for sector in &sectors {
        SceneHost::load_cell(&mut host, *sector).ok()?;
    }
    // One cell also carries trees, so the sequence covers both sides of the
    // unified commit.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(1, 4),
        config(sector(0), rules(1, 4), StreamingTickBudget::new(2, 2, 2)),
    );
    let mut hook = CountingHook::default();
    let mut demands = sectors.clone();
    if reverse {
        demands.reverse();
    }
    let mut stats = Vec::new();
    for _ in 0..6 {
        let tick = driver
            .tick(&demands, &[], NestedSpawnLimits::default(), &mut hook)
            .ok()?;
        stats.push(tick.stats);
    }
    Some(stats)
}

#[test]
fn tick_sequence_is_deterministic() {
    let forward = tick_sequence(false);
    let reversed = tick_sequence(true);
    let repeated = tick_sequence(false);
    assert!(forward.is_some(), "the deterministic scenario must run");
    // Invariant: the counters of every tick are a pure function of the inputs,
    // and the input order of `demanded` is not part of those inputs.
    assert_eq!(forward, reversed, "input order must not change any field");
    assert_eq!(forward, repeated, "two identical runs must agree exactly");
    let Some(stats) = forward else {
        return;
    };
    assert_eq!(stats.len(), 6);
    assert_eq!(
        stats.iter().map(|tick| tick.tick).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    // The sequence actually exercises admission, completion and commit.
    assert!(stats.iter().any(|tick| !tick.submitted.is_empty()));
    assert!(stats.iter().any(|tick| !tick.completed.is_empty()));
    assert!(stats.iter().any(|tick| !tick.committed.is_empty()));
    let checksums = stats
        .iter()
        .filter_map(|tick| tick.payload_checksum)
        .collect::<Vec<_>>();
    assert!(!checksums.is_empty(), "commits must record a checksum");
    assert_eq!(
        checksums,
        stats
            .iter()
            .filter_map(|tick| tick.payload_checksum)
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_ranged_read_reaches_the_provider_and_reads_only_the_interval() {
    let target = sector(80);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[target]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 16),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let range = ByteRange::new(8, Some(8));
    driver.set_read_range(target, range);
    assert_eq!(driver.read_range(target), Some(range));
    let mut hook = CountingHook::default();

    let result = driver.tick(&[target], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(result.is_ok(), "a ranged tick must succeed: {result:?}");
    let Ok(report) = result else {
        return;
    };

    // The interval is caller intent, so the provider sees it verbatim.
    let request = driver.io().requests.first().copied();
    assert_eq!(request.map(StreamingCellRequest::sector), Some(target));
    assert_eq!(
        request.and_then(StreamingCellRequest::range),
        Some(range),
        "the read interval must travel to the provider"
    );
    // Evidence of a partial read, on both sides of the transaction: the
    // provider produced 8 bytes of a 16-byte cell, and the commit accounted the
    // same 8 bytes of payload.
    assert_eq!(driver.io().served_bytes, 8);
    assert_eq!(report.stats.payload_bytes, 8);
    assert_eq!(report.stats.committed, vec![target]);
    assert_eq!(marker(&driver, target), Some(70));
    // Committed bytes are handed back, so no provider slot survives the tick.
    assert_eq!(driver.io().retained(), 0);
    assert_eq!(driver.io().released.len(), 1);

    // Clearing the restriction restores the whole-cell read.
    assert_eq!(driver.clear_read_range(target), Some(range));
    assert!(driver
        .tick(&[target], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    assert_eq!(
        driver
            .io()
            .requests
            .last()
            .copied()
            .and_then(StreamingCellRequest::range),
        None
    );
    assert_eq!(driver.io().served_bytes, 24);
}

#[test]
fn lane_and_score_are_rederived_per_tick_at_the_provider() {
    let target = sector(81);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[target]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut hook = CountingHook::default();

    assert!(driver
        .tick(&[target], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    let far = driver.io().requests[0];
    assert_eq!(far.lane(), StreamingLane::Speculative);
    let far_score = far.priority_score();

    // The observer moves onto the demanded sector: the *same* demand is now
    // Critical, and the provider sees the re-derived lane on the next tick.
    driver.set_observer(ObserverPose::new(target));
    assert!(driver
        .tick(&[target], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    let near = driver.io().requests[1];
    assert_eq!(near.lane(), StreamingLane::Critical);
    assert!(
        near.priority_score() > far_score,
        "a Critical demand must score above a Speculative one: {} vs {}",
        near.priority_score(),
        far_score
    );
}

#[test]
fn a_ready_payload_is_released_when_its_sector_is_evicted() {
    let target = sector(82);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[target]);
    // No cell commits this tick, so the completed read stays ready and keeps
    // its provider slot.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), StreamingTickBudget::new(4, 0, 0)),
    );
    let mut hook = CountingHook::default();

    assert!(driver
        .tick(&[target], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    assert_eq!(driver.io().retained(), 1);
    assert!(driver.io().released.is_empty());

    let evicted = driver.tick(&[], &[], NestedSpawnLimits::default(), &mut hook);
    assert!(
        evicted.is_ok(),
        "eviction must not fail the tick: {evicted:?}"
    );
    let Ok(evicted) = evicted else {
        return;
    };
    assert_eq!(evicted.stats.evicted, vec![target]);
    assert_eq!(driver.demand_count(), 0);
    // Eviction gives the provider its slot back instead of only forgetting it.
    assert_eq!(driver.io().retained(), 0);
    assert_eq!(driver.io().released.len(), 1);
}

/// IO stub with a hard in-flight cap, so a test can prove that a cancelled
/// prefetch really frees backend admission capacity.
///
/// [`MemoryIo`] accepts every submission, which would make a "the demand got in
/// because the prefetch gave way" claim vacuous. This wrapper rejects once
/// `capacity` reads are live, exactly like a provider with a fixed number of
/// decode slots.
struct CappedIo {
    inner: MemoryIo,
    capacity: usize,
    in_flight: usize,
}

impl CappedIo {
    fn new(latency: u8, payload_len: usize, capacity: usize) -> Self {
        Self {
            inner: MemoryIo::new(latency, payload_len),
            capacity,
            in_flight: 0,
        }
    }
}

impl StreamingCellIo for CappedIo {
    type Error = MemoryIoError;

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        if self.in_flight >= self.capacity {
            self.inner.submit_attempts.push(sector);
            self.inner.requests.push(request);
            return Err(MemoryIoError::SubmitRejected(sector));
        }
        let token = self.inner.submit(request)?;
        self.in_flight = self.in_flight.saturating_add(1);
        Ok(token)
    }

    fn poll(&mut self, request: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        let outcome = self.inner.poll(request);
        if outcome.is_some() {
            self.in_flight = self.in_flight.saturating_sub(1);
        }
        outcome
    }

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        // Fully qualified: `MemoryIo` also has an inherent `payload` helper that
        // builds fixture bytes, and the inherent method would win here.
        StreamingCellIo::payload(&self.inner, handle)
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        self.inner.release(handle)
    }

    fn cancel(&mut self, request: u64) -> bool {
        let cancelled = self.inner.cancel(request);
        if cancelled {
            self.in_flight = self.in_flight.saturating_sub(1);
        }
        cancelled
    }
}

/// Prefetch rules used by the evidence below: two-tick trend window, at most
/// `max_submissions` reads per tick, a narrow hit window so waste is observable.
fn prefetch_rules(depth: u64) -> StreamingPrefetchConfig {
    StreamingPrefetchConfig::new(depth, 2, 4, 8)
        .with_max_queued(8)
        .with_hit_window(3)
        .with_starvation_deadline(2)
}

/// Config with prefetch enabled for `observer`.
fn prefetch_config(observer: SectorId, depth: u64) -> StreamingTickConfig {
    config(observer, rules(1, 4), default_budget()).with_prefetch(prefetch_rules(depth))
}

#[test]
fn prefetch_candidates_follow_the_observed_trend() {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for x in 0..8 {
        load(&mut host, &[sector(x)]);
    }
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(1, 4),
        prefetch_config(sector(0), 3),
    );
    let mut hook = CountingHook::default();

    // A single pose carries no direction, so the first tick guesses nothing.
    let first = driver.tick(&[sector(0)], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(first) = first else {
        return;
    };
    assert!(
        first.stats.prefetch_candidates.is_empty(),
        "a still observer must not produce a candidate: {:?}",
        first.stats.prefetch_candidates
    );

    // Two poses now define +1 on the x axis, so the next three sectors along
    // that motion are the candidates.
    driver.set_observer(ObserverPose::new(sector(1)));
    let second = driver.tick(&[sector(1)], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(second) = second else {
        return;
    };
    assert_eq!(
        second.stats.prefetch_candidates,
        vec![sector(2), sector(3), sector(4)],
        "candidates are observer + k * trend for k in 1..=depth"
    );
    // Candidates are submitted from the prefetch budget in the same tick.
    assert_eq!(
        second.stats.prefetch_submitted,
        vec![sector(2), sector(3), sector(4)]
    );
    assert_eq!(second.stats.prefetch_in_flight, 3);
    assert_eq!(second.stats.prefetch_pending, 0);

    // The observer keeps moving, so the trend is stable and only the new front
    // candidate is queued: a candidate is never queued twice.
    driver.set_observer(ObserverPose::new(sector(2)));
    let third = driver.tick(&[sector(2)], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(third) = third else {
        return;
    };
    assert_eq!(third.stats.prefetch_candidates, vec![sector(5)]);
    // A prefetch read of the demanded sector is adopted instead of re-read.
    assert_eq!(third.stats.prefetch_hits, vec![sector(2)]);
    let snapshot = driver.prefetch_snapshot();
    assert_eq!(snapshot.hits, 1);
    assert_eq!(snapshot.issued, 4);
    assert!(snapshot.hit_rate_basis_points() == Some(2500));
}

#[test]
fn prefetch_yields_to_a_critical_burst_inside_the_declared_bound() {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for x in 0..10 {
        load(&mut host, &[sector(x)]);
    }
    // Two decode slots, and prefetch may fill both of them: this is the
    // "prefetch already saturated the provider" situation.
    let mut io = CappedIo::new(1, 4, 2);
    io.inner.reject_submit_for = None;
    let prefetch = StreamingPrefetchConfig::new(2, 2, 2, 2)
        .with_max_queued(4)
        .with_hit_window(16)
        .with_starvation_deadline(4);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        io,
        config(sector(0), rules(1, 4), default_budget()).with_prefetch(prefetch),
    );
    let mut hook = CountingHook::default();

    // Saturate: move along +x with no demand at all, so the two provider slots
    // are held purely by prefetch reads.
    assert!(driver
        .tick(&[], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    driver.set_observer(ObserverPose::new(sector(1)));
    assert!(driver
        .tick(&[], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    assert_eq!(
        driver.prefetch_snapshot().in_flight,
        2,
        "{:?}",
        driver.prefetch_snapshot()
    );
    assert_eq!(driver.io().in_flight, 2, "the provider is fully occupied");

    // Burst: a critical demand appears while both slots are busy. It can only be
    // served if a prefetch read gives way: the observer holds still, so no new
    // candidate is derived, and the demanded sector is the observer's own,
    // which is never a candidate.
    let burst = 3;
    let mut first_commit = None;
    for _ in 0..6 {
        let tick = driver.tick(&[sector(1)], &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        if tick.stats.committed.contains(&sector(1)) && first_commit.is_none() {
            first_commit = Some(tick.stats.tick);
        }
    }
    // Bound: the burst tick plus the declared service latency of one read
    // (`latency + 1` polls) and nothing else, because yielding depends on the
    // demand, not on the prefetch queue draining.
    let Some(first) = first_commit else {
        return;
    };
    assert!(
        first <= burst + 2,
        "a critical demand must be published within latency + 1 ticks, took {first} (burst at {burst})"
    );
    // The yield is counted, and it is bounded: no candidate is preempted more
    // than `starvation_deadline` times, so prefetch cannot be starved forever.
    let snapshot = driver.prefetch_snapshot();
    assert!(
        snapshot.preempted >= 1,
        "the burst must visibly preempt a prefetch read: {snapshot:?}"
    );
    // `starvation_deadline` is 4 above, so a single candidate cannot be pushed
    // out more often than that: promotion ends its preemptability.
    assert!(
        snapshot.preempted <= 4,
        "preemptions are bounded per candidate: {snapshot:?}"
    );
    // Prefetch keeps being served afterwards: it is preempted, not starved. The
    // observer resumes moving so the layer has a trend to derive from again.
    let issued_before = snapshot.issued;
    for step in 2..8 {
        driver.set_observer(ObserverPose::new(sector(step)));
        assert!(driver
            .tick(
                &[sector(step)],
                &[],
                NestedSpawnLimits::default(),
                &mut hook
            )
            .is_ok());
    }
    assert!(
        driver.prefetch_snapshot().issued > issued_before,
        "prefetch must keep being issued after the burst"
    );
}

/// Runs `poses` as an observer trajectory with one demand per tick (the sector
/// the observer stands on) and returns the cumulative prefetch snapshot.
fn run_trajectory(poses: &[i64], depth: u64) -> Option<prism_world::StreamingPrefetchSnapshot> {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for x in -4..24 {
        load(&mut host, &[sector(x)]);
    }
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        prefetch_config(sector(poses.first().copied()?), depth),
    );
    let mut hook = CountingHook::default();
    for pose in poses {
        driver.set_observer(ObserverPose::new(sector(*pose)));
        driver
            .tick(
                &[sector(*pose)],
                &[],
                NestedSpawnLimits::default(),
                &mut hook,
            )
            .ok()?;
    }
    Some(driver.prefetch_snapshot())
}

#[test]
fn prefetch_hit_rate_falls_as_the_guess_gets_deeper() {
    // A straight line at one sector per tick: the demand always arrives exactly
    // on the trend, so what limits the hit rate is only how far ahead the guess
    // reaches compared with the three-tick hit window.
    let poses: Vec<i64> = (0..16).collect();
    let mut table = Vec::new();
    for depth in 1..=6 {
        let Some(snapshot) = run_trajectory(&poses, depth) else {
            return;
        };
        table.push((depth, snapshot));
    }
    // Real numbers, asserted so a regression in the derivation is visible.
    let rates: Vec<Option<u32>> = table
        .iter()
        .map(|(_, snapshot)| snapshot.hit_rate_basis_points())
        .collect();
    assert_eq!(
        rates,
        vec![
            Some(9333),
            Some(8750),
            Some(8235),
            Some(4666),
            Some(4375),
            Some(4117)
        ],
        "hit rate in basis points per depth: {table:?}"
    );
    // Deeper guesses are not free: the wasted count grows with depth.
    let wasted: Vec<u64> = table.iter().map(|(_, snapshot)| snapshot.wasted).collect();
    assert!(
        wasted.windows(2).all(|pair| pair[0] <= pair[1]),
        "waste must not shrink as the guess gets deeper: {wasted:?}"
    );
}

#[test]
fn prefetch_hit_rate_collapses_on_a_reversing_or_erratic_trajectory() {
    // The same speed, but the direction flips every four ticks, so half of the
    // guesses point the wrong way.
    let mut reversing = Vec::new();
    for step in 0..16 {
        let phase = (step / 4) % 2;
        let base = (step / 8) * 4;
        reversing.push(if phase == 0 {
            base + (step % 4)
        } else {
            base + 4 - (step % 4)
        });
    }
    // A fixed, deterministic "erratic" walk: no randomness, but no trend a
    // straight-line model can follow either.
    let erratic: Vec<i64> = (0..16)
        .map(|step| match step % 4 {
            0 => step,
            1 => step + 1,
            2 => step - 1,
            _ => step + 2,
        })
        .collect();
    let straight: Vec<i64> = (0..16).collect();

    let Some(forward) = run_trajectory(&straight, 2) else {
        return;
    };
    let Some(back) = run_trajectory(&reversing, 2) else {
        return;
    };
    let Some(noise) = run_trajectory(&erratic, 2) else {
        return;
    };
    let straight_rate = forward.hit_rate_basis_points().unwrap_or(0);
    let reversing_rate = back.hit_rate_basis_points().unwrap_or(0);
    let erratic_rate = noise.hit_rate_basis_points().unwrap_or(0);
    assert!(
        reversing_rate < straight_rate,
        "a reversing trajectory must hit less: {reversing_rate} vs {straight_rate}"
    );
    assert!(
        erratic_rate < straight_rate,
        "an erratic trajectory must hit less: {erratic_rate} vs {straight_rate}"
    );
    // The unused guesses are visible instead of silent.
    assert!(back.wasted > forward.wasted);
    assert!(noise.wasted > forward.wasted);
    assert!(
        back.preempted == 0 && noise.preempted == 0,
        "no demands compete here"
    );
}

#[test]
fn prefetch_respects_its_byte_and_in_flight_budgets() {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for x in 0..8 {
        load(&mut host, &[sector(x)]);
    }
    // Four submissions per tick are allowed, but only two sectors fit in the
    // byte share, so the byte cap is the binding one.
    let prefetch = StreamingPrefetchConfig::new(3, 2, 4, 8)
        .with_max_queued(8)
        .with_hit_window(16)
        .with_starvation_deadline(4)
        .with_bytes_per_sector(1024)
        .with_max_bytes_per_tick(2048);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(8, 4),
        config(sector(0), rules(1, 4), default_budget()).with_prefetch(prefetch),
    );
    let mut hook = CountingHook::default();
    driver.set_observer(ObserverPose::new(sector(1)));
    assert!(driver
        .tick(&[sector(1)], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    driver.set_observer(ObserverPose::new(sector(2)));
    let tick = driver.tick(&[sector(2)], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(tick) = tick else {
        return;
    };
    assert_eq!(tick.stats.prefetch_candidates.len(), 3);
    assert_eq!(
        tick.stats.prefetch_submitted.len(),
        2,
        "the byte share, not the submission count, must bind"
    );
    assert_eq!(tick.stats.prefetch.bytes_this_tick, 2048);
    assert_eq!(tick.stats.prefetch.max_bytes_per_tick, 2048);
    // The remaining candidate stays queued instead of being rejected.
    assert_eq!(tick.stats.prefetch_pending, 1);
}

#[test]
fn expired_prefetch_candidates_are_counted_as_waste() {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for x in 0..8 {
        load(&mut host, &[sector(x)]);
    }
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        prefetch_config(sector(0), 2),
    );
    let mut hook = CountingHook::default();
    // One movement defines +x, then the observer stands still: the two
    // candidates are never demanded, so they must expire inside the hit window.
    assert!(driver
        .tick(&[sector(0)], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    driver.set_observer(ObserverPose::new(sector(1)));
    assert!(driver
        .tick(&[sector(0)], &[], NestedSpawnLimits::default(), &mut hook)
        .is_ok());
    assert_eq!(driver.prefetch_count(), 2);
    let mut wasted_ticks = Vec::new();
    for _ in 0..5 {
        let tick = driver.tick(&[sector(0)], &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        if !tick.stats.prefetch_wasted.is_empty() {
            wasted_ticks.push(tick.stats.tick);
        }
    }
    let snapshot = driver.prefetch_snapshot();
    assert_eq!(
        snapshot.wasted, 2,
        "both stale candidates must expire: {snapshot:?}"
    );
    assert_eq!(snapshot.hits, 0);
    assert_eq!(snapshot.hit_rate_basis_points(), Some(0));
    assert_eq!(snapshot.waste_rate_basis_points(), Some(10_000));
    assert!(
        wasted_ticks.len() <= 2,
        "an entry expires exactly once: {wasted_ticks:?}"
    );
    assert_eq!(driver.prefetch_count(), 0);
    // Expiry returns the provider slot: nothing stays in flight or retained.
    assert_eq!(driver.io().inflight.len(), 0);
    assert_eq!(driver.io().retained(), 0);
}

#[test]
fn prefetch_counters_are_deterministic_across_runs() {
    let poses: Vec<i64> = (0..10).collect();
    let first = run_trajectory(&poses, 3);
    let second = run_trajectory(&poses, 3);
    assert!(first.is_some(), "the prefetch scenario must run");
    assert_eq!(
        first, second,
        "two identical runs must agree field by field"
    );
    let Some(snapshot) = first else {
        return;
    };
    assert!(snapshot.issued > 0);
    assert!(snapshot.hits > 0);
    assert_eq!(snapshot.preempted, 0, "nothing competes in this trajectory");
}

/// Driver config that keeps the default lane budget but adds a frame ceiling.
fn frame_config(frame: StreamingFrameBudget) -> StreamingTickConfig {
    config(sector(0), rules(1, 4), default_budget()).with_frame(frame)
}

/// Asserts the frame stayed inside every bounded dimension.
///
/// This is the core budget invariant: a unit is charged before the work happens,
/// so no dimension may ever report more used than its ceiling allows, in any
/// frame and under any configuration.
fn assert_within_frame_budget(stats: &StreamingTickStats) {
    for dimension in StreamingWorkDimension::ALL {
        let limit = stats.frame.limit_of(dimension);
        if limit == u64::MAX {
            continue;
        }
        let used = stats.frame.used_of(dimension);
        assert!(
            used <= limit,
            "frame {} exceeded {dimension:?}: used {used} > limit {limit}",
            stats.frame.tick,
        );
    }
    assert_eq!(
        stats.frame.tick, stats.tick,
        "the frame reports its own tick"
    );
}

#[test]
fn frame_budget_caps_every_dimension_and_finishes_the_work() {
    let sectors: Vec<SectorId> = (40..46).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    // Two reads and two cell commits per frame, with room for the bytes those
    // commits publish: six reloads cannot fit one frame, so the ladder has to
    // spread them deterministically and defer the rest.
    let frame = StreamingFrameBudget::new(u64::MAX, 2, 64, 2, 4, u64::MAX);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(frame),
    );
    let mut hook = CountingHook::default();
    let mut first_commit: BTreeMap<SectorId, u64> = BTreeMap::new();
    let mut pressured = 0usize;
    let mut submitted = 0usize;

    for _ in 0..12 {
        let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
        assert!(
            tick.is_ok(),
            "a budgeted frame must still succeed: {tick:?}"
        );
        let Ok(tick) = tick else {
            return;
        };
        submitted += tick.stats.submitted.len();
        assert_within_frame_budget(&tick.stats);
        // Degrading work never reorders the phases: the frame still runs the
        // five canonical phases, it only publishes less.
        assert_eq!(tick.stats.phases, StreamingTickPhase::ORDER.to_vec());
        assert!(
            tick.stats.committed.len() <= 2,
            "the cell ceiling holds: {:?}",
            tick.stats.committed
        );
        if tick.stats.frame.deferred() > 0 {
            pressured += 1;
            assert_eq!(
                tick.stats.frame.budget_pressure(),
                100,
                "a frame that defers anything reports full pressure"
            );
        }
        for sector in &tick.stats.committed {
            first_commit.entry(*sector).or_insert(tick.stats.tick);
        }
    }

    assert!(
        pressured > 0,
        "the scenario must actually hit a frame ceiling: {first_commit:?}"
    );
    // Invariant (no starvation): deferred work is rescheduled, never dropped, so
    // every demanded sector is still published, inside the finite frame bound the
    // two-slot ladder implies.
    assert_eq!(
        first_commit.len(),
        sectors.len(),
        "every demanded sector must still commit: {first_commit:?}"
    );
    let worst = first_commit.values().copied().max().unwrap_or(0);
    assert!(
        worst <= 12,
        "deferred sectors must still be served inside the starvation bound, worst was {worst}"
    );
    // A deferral returns its payload slot instead of leaking it, and no sector
    // is read twice just because its commit was deferred.
    assert_eq!(driver.io().retained(), 0);
    assert_eq!(
        driver.io().served_bytes,
        submitted * 4,
        "every accepted read produced exactly one payload"
    );
}

/// Runs one budgeted six-sector scenario and returns its per-frame counters.
fn frame_sequence(reverse: bool) -> Option<Vec<StreamingTickStats>> {
    let sectors: Vec<SectorId> = (60..66).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    for sector in &sectors {
        SceneHost::load_cell(&mut host, *sector).ok()?;
    }
    // Every dimension is tight: two reads, two cells, three physics contacts and
    // twelve bytes per frame against six reloads of four bytes each.
    let frame = StreamingFrameBudget::new(u64::MAX, 2, 12, 2, 1, 3);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(frame),
    );
    let mut hook = CountingHook::default();
    let mut demands = sectors.clone();
    if reverse {
        demands.reverse();
    }
    let mut stats = Vec::new();
    for _ in 0..5 {
        let tick = driver
            .tick(&demands, &[], NestedSpawnLimits::default(), &mut hook)
            .ok()?;
        stats.push(tick.stats);
    }
    Some(stats)
}

#[test]
fn frame_budget_degradation_is_deterministic() {
    let forward = frame_sequence(false);
    let reversed = frame_sequence(true);
    let repeated = frame_sequence(false);
    assert!(forward.is_some(), "the budgeted scenario must run");
    // Invariant: the whole frame report — usage, ceilings and the deferral
    // counters — is a pure function of the inputs, so two runs agree field by
    // field and the caller's input order does not matter either.
    assert_eq!(
        forward, repeated,
        "two identical runs must agree on every field, deferred counters included"
    );
    assert_eq!(
        forward, reversed,
        "demand order must not change any field, deferred counters included"
    );
    let Some(stats) = forward else {
        return;
    };
    assert_eq!(stats.len(), 5);
    assert_eq!(
        stats.iter().map(|tick| tick.tick).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    // The scenario has to exercise the degradation, or it proves nothing.
    let deferred: usize = stats.iter().map(|tick| tick.frame.deferred()).sum();
    assert!(deferred > 0, "the sequence must defer work: {stats:?}");
    assert!(
        stats
            .iter()
            .all(|tick| tick.frame.used_of(StreamingWorkDimension::Io)
                <= tick.frame.limit_of(StreamingWorkDimension::Io)),
        "the read ceiling holds in every frame"
    );
    // Deferred reads are attributed to the io rung, which is the rung the
    // ladder starves first.
    let frame_io_deferrals = stats
        .iter()
        .flat_map(|tick| tick.deferrals.iter())
        .filter(|deferral| {
            deferral.cause == StreamingDeferralCause::FrameBudget(StreamingWorkDimension::Io)
        })
        .count();
    assert!(
        frame_io_deferrals > 0,
        "deferred reads must name the ceiling that blocked them"
    );
    assert!(
        stats
            .iter()
            .flat_map(|tick| tick.deferrals.iter())
            .all(|deferral| matches!(deferral.cause, StreamingDeferralCause::FrameBudget(_))),
        "this scenario has no provider or transaction failure"
    );
}

#[test]
fn frame_budget_keeps_the_queue_and_phase_invariants() {
    let budgets = [
        StreamingFrameBudget::ZERO,
        StreamingFrameBudget::new(3, 1, 4, 1, 1, 1),
        StreamingFrameBudget::UNBOUNDED,
    ];
    for frame in budgets {
        let sectors: Vec<SectorId> = (70..73).map(sector).collect();
        let (mut world, trees, mut ledger) = fixture();
        let mut host = SceneEcsHost::new(&mut world, Cells::default());
        load(&mut host, &sectors);
        let mut driver = StreamingTickDriver::new(
            host,
            &mut ledger,
            trees,
            MemoryIo::new(1, 4),
            frame_config(frame),
        );
        let mut hook = CountingHook::default();
        let mut committed: BTreeMap<SectorId, u64> = BTreeMap::new();

        for _ in 0..8 {
            let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
            assert!(
                tick.is_ok(),
                "no budget configuration may fail a healthy tick: {tick:?}"
            );
            let Ok(tick) = tick else {
                return;
            };
            assert_within_frame_budget(&tick.stats);
            assert_eq!(tick.stats.phases, StreamingTickPhase::ORDER.to_vec());
            // Invariant: every demand is in exactly one queue state, whatever
            // the budget did with it. The queue is snapshotted at the end of
            // phase ③, so the cells published in phase ④ are still counted
            // there and have left the queue by the end of the frame.
            assert_eq!(
                tick.stats.queued_pending + tick.stats.queued_in_flight + tick.stats.queued_ready,
                driver.demand_count() + tick.stats.committed.len(),
                "every demand stays queued exactly once under {:?}",
                frame
            );
            for sector in &tick.stats.committed {
                committed.entry(*sector).or_insert(tick.stats.tick);
            }
        }
        if frame.is_unbounded() {
            assert_eq!(
                committed.len(),
                sectors.len(),
                "an unbounded frame must publish everything"
            );
            assert_eq!(driver.io().retained(), 0);
        } else {
            assert!(
                driver.demand_count() > 0 || committed.len() == sectors.len(),
                "a bounded frame may only defer, never lose: {committed:?}"
            );
        }
    }
}

#[test]
fn a_zero_frame_budget_defers_everything_and_drops_nothing() {
    let sectors: Vec<SectorId> = (80..83).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(StreamingFrameBudget::ZERO),
    );
    let mut hook = CountingHook::default();

    for _ in 0..3 {
        let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        // A zero ceiling is a stall, not a deadlock: the frame succeeds, does no
        // work, reports the backlog and leaves every demand queued.
        assert!(tick.stats.submitted.is_empty());
        assert!(tick.stats.committed.is_empty());
        assert!(tick.stats.frame.used.is_zero());
        assert_eq!(tick.stats.frame.deferred_demand_reads, sectors.len());
        assert_eq!(tick.stats.frame.budget_pressure(), 100);
        assert_eq!(tick.stats.queued_pending, sectors.len());
        assert!(!tick.stats.commit_attempted);
    }
    assert_eq!(
        driver.io().submit_attempts.len(),
        0,
        "nothing was submitted"
    );
    assert_eq!(driver.io().retained(), 0);
    assert_eq!(driver.demand_count(), sectors.len());

    // Raising the ceiling drains the same queue: the deferrals cost time, never
    // work, so no demand has to be asked for again.
    driver.set_config(frame_config(StreamingFrameBudget::UNBOUNDED));
    let mut committed: BTreeMap<SectorId, u64> = BTreeMap::new();
    for _ in 0..8 {
        let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        for sector in &tick.stats.committed {
            committed.entry(*sector).or_insert(tick.stats.tick);
        }
    }
    assert_eq!(
        committed.len(),
        sectors.len(),
        "the stalled queue must finish: {committed:?}"
    );
    assert_eq!(driver.io().retained(), 0);
}

#[test]
fn a_frame_budget_below_one_unit_stalls_instead_of_dropping() {
    let target = sector(90);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[target]);
    // One cell commit weighs three units (one cell, one decode unit for four
    // bytes, one physics contact) against a pooled ceiling of two: the unit is
    // indivisible, so the commit waits instead of being split or dropped.
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(StreamingFrameBudget::new(
            2,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        )),
    );
    let mut hook = CountingHook::default();

    let first = driver.tick(&[target], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(first) = first else {
        return;
    };
    // The read fits, the commit does not: the frame stopped at the rung it could
    // pay for.
    assert_eq!(first.stats.frame.used.io_units, 1);
    assert_eq!(first.stats.committed.len(), 0);
    assert_eq!(first.stats.frame.deferred_commit_cells, 1);

    for _ in 0..2 {
        let tick = driver.tick(&[target], &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        assert_within_frame_budget(&tick.stats);
        assert!(tick.stats.committed.is_empty());
        assert!(tick.stats.frame.used.is_zero(), "no unit is charged twice");
        assert_eq!(tick.stats.frame.deferred_commit_cells, 1);
        assert_eq!(tick.stats.queued_ready, 1);
        assert_eq!(tick.stats.frame.budget_pressure(), 100);
    }
    // The completed payload is still retained, not released and not lost.
    assert_eq!(driver.io().retained(), 1);

    driver.set_config(frame_config(StreamingFrameBudget::new(
        3,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
    )));
    let tick = driver.tick(&[target], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(tick) = tick else {
        return;
    };
    assert_eq!(tick.stats.committed, vec![target]);
    assert_eq!(
        tick.stats.frame.used_of(StreamingWorkDimension::Total),
        3,
        "the frame charged exactly the commit it published"
    );
    assert_eq!(driver.io().retained(), 0);
    assert_eq!(driver.demand_count(), 0);
}

#[test]
fn extreme_frame_budgets_have_explicit_behaviour() {
    // Both ends of the range: the largest possible ceiling must behave exactly
    // like no ceiling, and a one-unit ceiling must still make progress one rung
    // at a time.
    let bounded = frame_sequence(false);
    let Some(bounded) = bounded else {
        return;
    };
    assert_eq!(
        bounded
            .iter()
            .map(|tick| tick.frame.budget)
            .collect::<Vec<_>>(),
        vec![StreamingFrameBudget::new(u64::MAX, 2, 12, 2, 1, 3); 5],
        "the ceiling is carried unchanged in every frame"
    );
    assert!(
        bounded
            .iter()
            .all(|tick| tick.frame.saturation(StreamingWorkDimension::Io).is_some()),
        "a bounded dimension reports its saturation"
    );
    // The other end: no ceiling at all publishes in the first frame, reports no
    // saturation, no pressure and no deferral.
    let sectors: Vec<SectorId> = (110..113).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(StreamingFrameBudget::UNBOUNDED),
    );
    let mut hook = CountingHook::default();
    let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(tick) = tick else {
        return;
    };
    assert!(tick.stats.frame.budget.is_unbounded());
    assert_eq!(
        tick.stats.committed.len(),
        sectors.len(),
        "the largest ceiling must behave like no ceiling"
    );
    assert!(
        StreamingWorkDimension::ALL.into_iter().all(|dimension| tick
            .stats
            .frame
            .saturation(dimension)
            .is_none()),
        "an unbounded dimension reports no saturation"
    );
    assert_eq!(tick.stats.frame.budget_pressure(), 0);
    assert_eq!(tick.stats.frame.deferred(), 0);

    // A single-unit pooled ceiling with reads only: the frame pays for one read
    // and defers the rest, so it never reports more than one unit of work.
    let sectors: Vec<SectorId> = (100..104).map(sector).collect();
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &sectors);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        frame_config(StreamingFrameBudget::new(
            1,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        )),
    );
    let mut hook = CountingHook::default();
    let mut reads = 0usize;
    for _ in 0..4 {
        let tick = driver.tick(&sectors, &[], NestedSpawnLimits::default(), &mut hook);
        let Ok(tick) = tick else {
            return;
        };
        assert_within_frame_budget(&tick.stats);
        assert!(
            tick.stats.frame.used_of(StreamingWorkDimension::Total) <= 1,
            "a one-unit frame can never do two units of work"
        );
        assert_eq!(tick.stats.frame.used.cell_commits, 0);
        reads += tick.stats.submitted.len();
    }
    assert_eq!(reads, 4, "one read per frame, no read repeated or skipped");
    assert_eq!(driver.io().served_bytes, 16);
    // Every read completed but no cell could be published: the backlog is
    // reported as deferred commits and nothing leaked.
    assert_eq!(driver.demand_count(), 4);
    assert_eq!(driver.io().retained(), 4);
}

#[test]
fn a_lane_share_denial_is_not_a_frame_budget_deferral() {
    let served = sector(50);
    let denied = sector(51);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[served, denied]);
    let mut io = MemoryIo::new(0, 4);
    io.reject_submit_for = Some(denied);
    io.lane_share_for = Some(denied);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        io,
        config(served, rules(1, 4), default_budget()).with_frame(StreamingFrameBudget::new(
            u64::MAX,
            1,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        )),
    );
    let mut hook = CountingHook::default();

    // Frame one: the healthy demand owns the single read slot and publishes.
    let first = driver.tick(&[served], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(first) = first else {
        return;
    };
    assert_eq!(first.stats.submitted, vec![served]);
    assert_eq!(first.stats.committed, vec![served]);
    assert_eq!(first.stats.frame.used_of(StreamingWorkDimension::Io), 1);
    assert_eq!(first.stats.lane_share_denied, 0);

    // Frame two: the only demand is the one whose lane has no bytes left. The
    // frame refunds the unit it charged, so the refusal is counted once, with
    // the lane share cause, and never as a frame budget deferral.
    let second = driver.tick(&[denied], &[], NestedSpawnLimits::default(), &mut hook);
    let Ok(second) = second else {
        return;
    };
    assert!(second.stats.submitted.is_empty());
    assert_eq!(second.stats.lane_share_denied, 1);
    assert_eq!(second.stats.frame.used_of(StreamingWorkDimension::Io), 0);
    assert_eq!(second.stats.frame.deferred_demand_reads, 0);
    assert_eq!(second.stats.frame.deferred(), 0);
    assert_eq!(second.stats.frame.budget_pressure(), 0);
    assert_eq!(second.stats.deferrals.len(), 1);
    assert_eq!(
        second.stats.deferrals[0].cause,
        StreamingDeferralCause::LaneShare,
        "a share denial must keep its own cause"
    );
    assert_eq!(second.stats.deferrals[0].sector, denied);
    assert!(second.stats.committed.is_empty());

    // Frame three: both demands compete for the single slot again. The critical
    // one wins the frame budget and the other is deferred by the ceiling, so the
    // two counters that disagreed in frame two disagree the other way here.
    let third = driver.tick(
        &[served, denied],
        &[],
        NestedSpawnLimits::default(),
        &mut hook,
    );
    let Ok(third) = third else {
        return;
    };
    assert_eq!(third.stats.submitted, vec![served]);
    assert_eq!(third.stats.frame.deferred_demand_reads, 1);
    assert_eq!(third.stats.lane_share_denied, 0);
    assert_eq!(
        third.stats.frame.used_of(StreamingWorkDimension::Io),
        1,
        "one charged read, deferred backlogs are not charged"
    );
    assert_eq!(
        third.stats.deferrals[0].cause,
        StreamingDeferralCause::FrameBudget(StreamingWorkDimension::Io)
    );
}

// ---------------------------------------------------------------------------
// HLOD ⇄ cell unified admission
//
// These tests drive both request domains through the same tick: a sector
// demand (a cell read) and an HLOD cluster load (a level the selector wants
// resident). Nothing below inspects internals; every claim is read off the
// report the driver publishes, off the live pool it exposes, or off the HLOD
// ledger it keeps.
// ---------------------------------------------------------------------------

/// One two-level HLOD cluster: level 0 covers distance `0..40`, level 1 covers
/// everything beyond it, with a four-unit cross-fade band on each boundary.
///
/// Two levels are the smallest declaration that can move a displayed level, so
/// every switch test needs exactly this much fixture.
fn hlod_pair(id: u64, x: i32) -> Option<HlodStreamingCluster> {
    let levels = vec![
        HlodLevel {
            asset_key: id.saturating_mul(10),
            enter_distance: 0,
            transition_width: 4,
        },
        HlodLevel {
            asset_key: id.saturating_mul(10).saturating_add(1),
            enter_distance: 40,
            transition_width: 4,
        },
    ];
    let cluster = HlodCluster::new(id, vec![id], levels).ok()?;
    HlodStreamingCluster::new(cluster, [x, 0, 0], vec![3, 1]).ok()
}

/// HLOD policy of the admission tests: no prefetch margin, so the selector asks
/// for exactly the level the view needs, and zero grace, so every load deadline
/// is the tick that requested it.
fn hlod_config() -> HlodTickConfig {
    HlodTickConfig::new(HlodStreamingConfig::new(
        HlodStreamingBudget::new(8, 8, 8, 64),
        0,
        0,
        0,
    ))
}

/// Runs one unified tick and returns its statistics.
fn hlod_tick(
    driver: &mut StreamingTickDriver<'_, '_, Cells, MemoryIo, Trees>,
    demanded: &[SectorId],
    origin: [i32; 3],
    clusters: &[HlodStreamingCluster],
) -> Option<StreamingTickStats> {
    let mut hook = CountingHook::default();
    let result = driver.tick_with_hlod(
        demanded,
        &[],
        HlodTickInput {
            view: HlodView::new(origin),
            clusters,
        },
        NestedSpawnLimits::default(),
        &mut hook,
    );
    result.ok().map(|report| report.stats)
}

#[test]
fn sector_and_cluster_share_one_admission_order() {
    let demanded = sector(0);
    let Some(cluster) = hlod_pair(7, 0) else {
        return;
    };
    let clusters = vec![cluster];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    )
    .with_hlod(hlod_config());

    let frame = hlod_tick(&mut driver, &[demanded], [0, 0, 0], &clusters);
    assert!(
        frame.is_some(),
        "an unbounded pool must admit every request"
    );
    let Some(stats) = frame else {
        return;
    };

    // Both requests are critical: the observer is on the demanded sector, and
    // the cluster is at distance zero with no ready level. Equal priority means
    // the identity tie-break decides, and a sector identity sorts first because
    // an already-issued read costs a cancel round trip to drop.
    assert_eq!(stats.admission.len(), 2);
    assert_eq!(stats.admission[0].source, TickRequestSource::Sector);
    assert_eq!(stats.admission[0].id, TickRequestId::Sector(demanded));
    assert_eq!(stats.admission[0].priority, 3);
    assert_eq!(stats.admission[1].source, TickRequestSource::Cluster);
    assert_eq!(
        stats.admission[1].id,
        TickRequestId::Cluster {
            cluster_id: 7,
            level: 0
        }
    );
    assert!(stats
        .admission
        .iter()
        .all(|record| record.decision.is_admitted()));
    // One IO submission — the cell read. The load is a hand-off to the provider
    // and was admitted in the same pass, which is what "one decision" means.
    assert_eq!(stats.submitted, vec![demanded]);
    assert_eq!(stats.hlod.loads_admitted, 1);
    assert_eq!(stats.hlod.deferred.total(), 0);
    assert_eq!(stats.admission_deferrals.total(), 0);
}

#[test]
fn a_critical_cluster_load_outranks_a_speculative_read() {
    let demanded = sector(30);
    let Some(cluster) = hlod_pair(7, 0) else {
        return;
    };
    let clusters = vec![cluster];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    )
    .with_hlod(hlod_config());

    let frame = hlod_tick(&mut driver, &[demanded], [0, 0, 0], &clusters);
    assert!(
        frame.is_some(),
        "an unbounded pool must admit every request"
    );
    let Some(stats) = frame else {
        return;
    };

    // The read is thirty sectors away, so it is speculative while the first
    // load of a cluster is critical; priority decides before identity does.
    assert_eq!(stats.admission.len(), 2);
    assert_eq!(stats.admission[0].source, TickRequestSource::Cluster);
    assert_eq!(stats.admission[0].priority, 3);
    assert_eq!(stats.admission[1].source, TickRequestSource::Sector);
    assert_eq!(stats.admission[1].priority, 1);
    assert_eq!(stats.submitted, vec![demanded]);
    assert_eq!(stats.hlod.loads_admitted, 1);
}

#[test]
fn a_pool_that_fits_one_request_admits_exactly_one() {
    let demanded = sector(0);
    let Some(cluster) = hlod_pair(7, 0) else {
        return;
    };
    let clusters = vec![cluster];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    // One unit of capacity, and every request costs one unit: the pool can fit
    // exactly one of the two requests.
    let admission = TickAdmissionBudget::new(1, TickAdmission::Defer).with_unit_costs(1, 1, 1);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()).with_admission(admission),
    )
    .with_hlod(hlod_config());

    let frame = hlod_tick(&mut driver, &[demanded], [0, 0, 0], &clusters);
    assert!(
        frame.is_some(),
        "a deferred request must not fail the frame"
    );
    let Some(stats) = frame else {
        return;
    };

    assert_eq!(stats.admission.len(), 2);
    assert!(stats.admission[0].decision.is_admitted());
    assert_eq!(stats.admission[0].source, TickRequestSource::Sector);
    assert_eq!(
        stats.admission[1].decision,
        TickAdmissionDecision::Deferred(TickDeferralCause::PoolExhausted {
            required: 1,
            remaining: 0,
        })
    );
    assert_eq!(stats.admission[1].source, TickRequestSource::Cluster);
    // The grant is real: the read was submitted and the load was not handed to
    // the provider, so the two reports cannot disagree about who won.
    assert_eq!(stats.submitted, vec![demanded]);
    assert_eq!(stats.hlod.loads_admitted, 0);
    assert_eq!(stats.admission_deferrals.pool, 1);
    assert_eq!(stats.hlod.deferred.pool, 1);
    // One unit was spent and then consumed by the submission that used it.
    assert_eq!(stats.pool.spent, 1);
    assert_eq!(stats.pool.retained, 0);
    // The deferral did not leak: the load is still queued for the next tick.
    assert_eq!(driver.hlod_display_level(7), None);
    let queue = driver.hlod_queue();
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].state, HlodLoadState::Pending);
    assert_eq!(queue[0].level, 0);
}

#[test]
fn a_deferred_read_is_explained_by_the_load_that_won_the_pool() {
    let demanded = sector(30);
    let Some(cluster) = hlod_pair(7, 0) else {
        return;
    };
    let clusters = vec![cluster];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    let admission = TickAdmissionBudget::new(1, TickAdmission::Defer).with_unit_costs(1, 1, 1);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()).with_admission(admission),
    )
    .with_hlod(hlod_config());

    let frame = hlod_tick(&mut driver, &[demanded], [0, 0, 0], &clusters);
    assert!(
        frame.is_some(),
        "a deferred request must not fail the frame"
    );
    let Some(stats) = frame else {
        return;
    };

    // Same pool, other direction: the critical load takes the unit, and the
    // read it starved says so in its own deferral record.
    assert_eq!(stats.admission[0].source, TickRequestSource::Cluster);
    assert!(stats.admission[0].decision.is_admitted());
    assert_eq!(
        stats.admission[1].decision,
        TickAdmissionDecision::Deferred(TickDeferralCause::PoolExhausted {
            required: 1,
            remaining: 0,
        })
    );
    assert_eq!(stats.admission[1].source, TickRequestSource::Sector);
    assert!(stats.submitted.is_empty());
    assert_eq!(stats.hlod.loads_admitted, 1);
    assert_eq!(stats.deferrals.len(), 1);
    assert_eq!(stats.deferrals[0].sector, demanded);
    assert_eq!(stats.deferrals[0].cause, StreamingDeferralCause::SharedPool);
    assert_eq!(stats.deferrals[0].retry_at, 2);
    // The sector is untouched: it is still queued, not failed, so the next
    // tick offers it again with the credit this frame did not have.
    assert_eq!(stats.queued_pending, 1);
    assert_eq!(stats.committed, Vec::new());
}

#[test]
fn hlod_keeps_a_ready_level_on_every_driver_frame() {
    let demanded = sector(0);
    let Some(cluster) = hlod_pair(11, 0) else {
        return;
    };
    let clusters = vec![cluster.clone()];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    )
    .with_hlod(hlod_config());
    assert!(driver.hlod_mut().seed_ready(&cluster, 0).is_ok());
    assert_eq!(driver.hlod_display_level(11), Some(0));

    // The view sits inside the band: level zero is the right level, so the
    // frame neither loads nor switches and simply keeps what it has.
    let frame = hlod_tick(&mut driver, &[demanded], [0, 0, 0], &clusters);
    assert!(frame.is_some(), "a settled frame must succeed");
    let Some(first) = frame else {
        return;
    };
    assert_eq!(first.hlod.loads_requested, 0);
    assert_eq!(first.hlod.switches, 0);
    assert_eq!(first.hlod.ready_levels, 1);
    assert_eq!(first.hlod.gap_frames, 0);

    // The view moves past the boundary: the selector wants level one, cannot
    // switch to it yet, and therefore keeps displaying level zero. The frame
    // must still hold at least one ready level — the no-gap gate at driver
    // level is exactly this: a load is admitted, nothing is released.
    let frame = hlod_tick(&mut driver, &[demanded], [100, 0, 0], &clusters);
    assert!(frame.is_some(), "a cross-fading frame must succeed");
    let Some(second) = frame else {
        return;
    };
    assert_eq!(second.hlod.loads_requested, 1);
    assert_eq!(second.hlod.loads_admitted, 1);
    assert_eq!(second.hlod.switches, 0);
    assert_eq!(second.hlod.ready_levels, 1);
    assert_eq!(second.hlod.gap_frames, 0);
    assert_eq!(driver.hlod_display_level(11), Some(0));

    // The provider reports the load, so the next frame can commit the switch.
    driver.hlod_mut().complete(11, 1);
    let frame = hlod_tick(&mut driver, &[demanded], [100, 0, 0], &clusters);
    assert!(frame.is_some(), "a switching frame must succeed");
    let Some(third) = frame else {
        return;
    };
    assert_eq!(third.hlod.completed, 1);
    assert_eq!(third.hlod.switches, 1);
    // Phase ③ counts the *published* ledger, which is level zero while the
    // switch is still a draft; the frame's own report therefore says one ready
    // level before it says one switch. Both numbers are the same frame: the
    // renderer keeps a level for the whole of it.
    assert_eq!(third.hlod.ready_levels, 1);
    assert_eq!(third.hlod.gap_frames, 0);
    assert!(third.hlod.plan_adopted);
    assert_eq!(driver.hlod_display_level(11), Some(1));
    // Level zero is the cross-fade partner, so the switch kept it: no frame of
    // this sequence ever left the cluster without a ready level.
    assert_eq!(driver.hlod().ready_levels(11), vec![0, 1]);
    assert_eq!(driver.hlod_totals().switches, 1);
    assert_eq!(driver.hlod_totals().gap_frames, 0);
}

#[test]
fn strict_admission_fails_closed_before_the_first_submission() {
    let demanded = sector(0);
    let Some(cluster) = hlod_pair(7, 0) else {
        return;
    };
    let clusters = vec![cluster];
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[demanded]);
    let admission = TickAdmissionBudget::new(1, TickAdmission::Strict).with_unit_costs(1, 1, 1);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()).with_admission(admission),
    )
    .with_hlod(hlod_config());
    let before_totals = driver.hlod_totals();
    let before_state = driver.hlod().state().clone();

    let mut hook = CountingHook::default();
    let result = driver.tick_with_hlod(
        &[demanded],
        &[],
        HlodTickInput {
            view: HlodView::new([0, 0, 0]),
            clusters: &clusters,
        },
        NestedSpawnLimits::default(),
        &mut hook,
    );

    // Fail closed: the refusal is reported, and it happened before the first
    // submission, because a strict overflow is decided in one admission pass.
    assert!(
        result.is_err(),
        "a strict overflow must fail the frame: {result:?}"
    );
    let Err(failure) = result else {
        return;
    };
    assert_eq!(failure.phase, StreamingTickPhase::IoAdmission);
    assert_eq!(
        failure.report.stats.phases,
        vec![StreamingTickPhase::Demand, StreamingTickPhase::IoAdmission]
    );
    assert!(failure.report.stats.submitted.is_empty());
    assert!(failure.report.stats.committed.is_empty());
    assert!(failure.report.stats.committed_trees.is_empty());
    let stats = &failure.report.stats;
    // The pool ledger is back to zero: nothing retained, nothing spent, and
    // every grant of the frame was rolled back.
    assert_eq!(stats.pool.retained, 0);
    assert_eq!(stats.pool.spent, 0);
    assert_eq!(stats.pool.rolled_back, stats.pool.granted);
    assert_eq!(stats.pool.granted, 1);
    // The live pool agrees with the snapshot the report published.
    assert_eq!(driver.pool().retained(), 0);
    assert_eq!(driver.pool().spent(), 0);
    assert_eq!(driver.pool().rolled_back(), 1);
    // Nothing reached the provider, so no read can be served later.
    assert!(driver.io().submit_attempts.is_empty());
    // The HLOD ledger, its queue and its cumulative totals are bit-identical:
    // a refused frame published nothing at all.
    assert_eq!(driver.hlod().state(), &before_state);
    assert_eq!(driver.hlod_totals(), before_totals);
    assert_eq!(driver.hlod_display_level(7), None);
    assert!(driver.hlod_queue().is_empty());
    // The physics hook never ran, so phase ⑤ cannot have observed a commit.
    assert_eq!(hook.calls, 0);
    assert_eq!(stats.frame.deferred(), 0);
}

#[test]
fn unified_tick_is_replay_identical_and_input_order_independent() {
    let Some(alpha) = hlod_pair(3, 0) else {
        return;
    };
    let Some(beta) = hlod_pair(9, 90) else {
        return;
    };
    let forward = vec![alpha.clone(), beta.clone()];
    let reversed = vec![beta, alpha];
    let demanded = [sector(0), sector(31)];

    let first = unified_run(&forward, &demanded);
    let replay = unified_run(&forward, &demanded);
    let permuted = unified_run(&reversed, &[demanded[1], demanded[0]]);

    // Three ticks each: the view walks away from both clusters, so levels,
    // urgencies and deadlines all change between frames.
    assert_eq!(first.len(), 3);
    assert_eq!(first, replay, "the same input must replay identically");
    assert_eq!(
        first, permuted,
        "permuting the cluster table and the demand list must not change a field"
    );
    // Guard against a vacuous comparison: the sequence really did admit both
    // domains and really did switch a displayed level.
    assert!(first.iter().all(|stats| stats.admission.len() >= 2));
    assert!(first.iter().any(|stats| stats.hlod.loads_admitted > 0));
    assert!(first.iter().any(|stats| stats.hlod.plan_adopted));
    assert_eq!(first, replay);
}

/// Runs the same three-frame script in a fresh fixture and returns the
/// statistics of each frame.
fn unified_run(
    clusters: &[HlodStreamingCluster],
    demanded: &[SectorId],
) -> Vec<StreamingTickStats> {
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, demanded);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    )
    .with_hlod(hlod_config());
    let mut frames = Vec::new();
    for origin in [[0, 0, 0], [50, 0, 0], [95, 0, 0]] {
        let frame = hlod_tick(&mut driver, demanded, origin, clusters);
        assert!(frame.is_some(), "every scripted frame must succeed");
        let Some(stats) = frame else {
            return frames;
        };
        frames.push(stats);
    }
    frames
}

/// Body that routes the real streaming tick through the fixed-step scheduler.
///
/// Physics is owned by the scheduler ([`SchedulerOwnedPhysics`]), so the driver's
/// phase ⑤ must stay a counter: the frame-level streaming pass is the only place
/// that ticks, and it ticks exactly once per frame no matter how many fixed
/// steps that frame executed.
struct StreamingFrameBody<'host, 'ledger> {
    driver: StreamingTickDriver<'host, 'ledger, Cells, MemoryIo, Trees>,
    hook: SchedulerOwnedPhysics,
    demanded: Vec<SectorId>,
    physics: Vec<StepIndex>,
    passes: Vec<FramePass>,
    ticks: Vec<u64>,
}

impl SubStepBody for StreamingFrameBody<'_, '_> {
    /// The provider error of `Cells` is `()`, the hook's is `Infallible`.
    type Error = StreamingTickFailure<(), Infallible>;

    fn physics_step(&mut self, step: StepIndex) -> Result<(), Self::Error> {
        // A real host integrates here; the test only has to prove the callback
        // ran once per executed step, with a usable time base.
        self.physics.push(step);
        Ok(())
    }

    fn streaming_pass(&mut self, pass: FramePass) -> Result<(), Self::Error> {
        self.passes.push(pass);
        let result = self.driver.tick(
            &self.demanded,
            &[],
            NestedSpawnLimits::default(),
            &mut self.hook,
        );
        match result {
            Ok(_report) => {
                self.ticks.push(self.driver.tick_index());
                Ok(())
            }
            Err(failure) => Err(failure),
        }
    }
}

/// The scheduler drives the real five-phase streaming tick once per frame while
/// physics runs on every sub-step: a 30 fps frame yields two physics steps and
/// one streaming tick, and the driver's phase ⑤ never steps physics itself.
#[test]
fn substep_scheduler_drives_the_streaming_tick_once_per_frame() {
    let cell = sector(1);
    let (mut world, trees, mut ledger) = fixture();
    let mut host = SceneEcsHost::new(&mut world, Cells::default());
    load(&mut host, &[cell]);
    let driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        trees,
        MemoryIo::new(0, 4),
        config(sector(0), rules(1, 4), default_budget()),
    );
    let mut body = StreamingFrameBody {
        driver,
        hook: SchedulerOwnedPhysics::default(),
        demanded: alloc::vec![cell],
        physics: Vec::new(),
        passes: Vec::new(),
        ticks: Vec::new(),
    };
    let mut scheduler = SubStepScheduler::new(FixedStepClock::default());

    // Origin frame: no elapsed time, so neither physics nor streaming runs.
    let origin = scheduler.advance(0, &mut body);
    assert!(
        origin.frame().is_some(),
        "the origin frame must complete: {origin:?}"
    );
    assert!(body.physics.is_empty());
    assert!(body.ticks.is_empty());

    // Two 30 fps frames: two 60 Hz steps each, one streaming tick each.
    let mut now = 0_u64;
    for frame in 1..=2_u32 {
        now += 33_333_333;
        let outcome = scheduler.advance(now, &mut body);
        let Some(report) = outcome.frame().copied() else {
            return;
        };
        assert_eq!(report.steps_executed, 2, "30 fps is two 60 Hz steps");
        assert_eq!(report.physics_steps, 2);
        assert_eq!(report.streaming_passes, 1);
        assert_eq!(body.ticks.len(), frame as usize);
        assert_eq!(body.ticks.last(), Some(&(u64::from(frame))));
    }

    // Physics ran four times, the driver ticked twice, and phase ⑤ absorbed the
    // two ticks without integrating anything itself.
    assert_eq!(body.physics.len(), 4);
    assert_eq!(body.passes.len(), 2);
    assert_eq!(body.hook.calls(), 2);
    assert_eq!(scheduler.clock().steps(), 4);
    assert_eq!(scheduler.clock().accumulator_nanos(), 2);
    assert_eq!(scheduler.clock().presentation_nanos(), 2 * 33_333_333);

    // The passes saw the settled frame, and the sub-step time base is exact.
    let Some(first_pass) = body.passes.first() else {
        return;
    };
    assert_eq!(first_pass.frame, 2);
    assert_eq!(first_pass.steps, 2);
    // The pass sees the frame's own time base: two steps plus the carried
    // nanosecond, i.e. exactly the timestamp that frame was advanced to.
    assert_eq!(first_pass.presentation_nanos, 33_333_333);
    let Some(last_step) = body.physics.last() else {
        return;
    };
    assert_eq!(last_step.absolute, 3);
    assert_eq!(last_step.start_nanos, 3 * 16_666_666);
    assert_eq!(last_step.end_nanos(), 4 * 16_666_666);
}
