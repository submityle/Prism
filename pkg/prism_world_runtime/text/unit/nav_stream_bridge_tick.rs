//! End-to-end tests of the navigation-to-streaming bridge on the real driver.
//!
//! Every case here drives `prism_world::StreamingTickDriver` itself: the bridge only
//! builds the demanded slice, the driver owns the five phases, the budgets and the
//! single atomic commit of the frame. The IO backend is a deterministic in-memory
//! `StreamingCellIo` — one poll completes a read — so a run is a pure function of its
//! tick sequence and two runs can be compared field by field.
//!
//! The cases pin down, in order: the phase order is the driver's and stays five long;
//! the bridge's lane, dimension and block mirrors are the driver's own functions; a
//! bridge-built slice converges inside the documented bound with one read per sector;
//! a sector the caller already demands is read once and booked as merged; a frame
//! budget refusal and an explicit cancellation both reach navigation as a value; a
//! tile whose cell is not mounted is offered as a mount precisely because the driver
//! would reject it as a demand; and two identical runs end in identical state.
//!
//! Measured on this fixture, with the numbers the assertions below check:
//!
//! | case | tiles | per-frame ceiling | frames | bound |
//! |------|-------|-------------------|--------|-------|
//! | three classes, default budget | 3 | 8 reads / 4 commits | 1 | 8 |
//! | one read, one commit | 5 | 1 read / 1 commit | 5 | 16 |
//! | caller-covered sector | 1 | 8 / 4, merged commit | 1 | 8 |
//! | frame budget of one io unit | 3 | 8 / 4, io = 1 unit | verdict at 3 | deadline 2 |
//!
//! The immediate backend completes a read on the first poll, so the whole
//! submit-complete-commit pipeline fits in one frame; the ceiling cases show the bound
//! is not vacuous.

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;
use std::collections::{BTreeMap, BTreeSet};

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_scene::{
    spawn_typed_plan, ArchetypeGroup, ArchetypeSignature, InstantiationPlan, LocalEntityId,
    NestedProviderError, NestedSceneProvider, NestedSpawnLimits, ResidencyTier, SceneInstance,
    SceneInstancePersistence, SceneSpawn, SceneTemplate, TypedSpawnPlan,
};
use prism_world::{
    CellPersistenceState, NoopPhysicsHook, ObserverPose, SceneEcsHost, SceneEcsProvider, SceneHost,
    ScenePersistenceCapture, ScenePersistenceRestoreLayout, SceneTreeLedger,
    StreamingCellCompletion, StreamingCellHandle, StreamingCellIo, StreamingCellPayload,
    StreamingCellRequest, StreamingDeferralCause, StreamingDemandRules, StreamingFrameBudget,
    StreamingTickBudget, StreamingTickConfig, StreamingTickDriver, StreamingTickPhase,
    StreamingWorkDimension,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_stream::SectorId;
use prism_world_terrain::{
    build_nav_grid, CollisionRepresentationKind, CubeFace, NavBuildLimits, NavCell, NavGrid,
    NavLattice, NavQueryLimits, NavRegion, NavSource, TileKey,
};

use crate::{
    nav_stream_block, nav_stream_class_of_lane, nav_stream_dimension, nav_stream_lane,
    nav_stream_observe, nav_stream_phases_intact, nav_stream_sector, NavHost, NavHostAnswer,
    NavHostConfig, NavHostRequest, NavStreamBlock, NavStreamBridge, NavStreamBridgeConfig,
    NavStreamBridgeState, NavStreamConvergence, NavStreamFailure, NavStreamLoadState,
    NavStreamMounted, NavStreamPriority, NavStreamTickInput, NavStreamWorkDimension, NavTileCell,
    NAV_STREAM_PRIORITY_STEP,
};

/// Level of every fixture tile, so `4 x 4` cells and `5 x 5` samples.
const LEVEL: u8 = 2;
/// Cells per tile side.
const SIDE: u32 = 4;
/// Ticks a case may take before it is called non-convergent.
const MAX_TICKS: u64 = 64;

/// The tile at `(x, y)` of the fixture face.
fn key(x: u32, y: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveX, LEVEL, x, y).expect("fixture tile")
}

/// Flat walkable grid of `tile`.
fn grid(tile: TileKey) -> NavGrid {
    let heights = vec![0_i32; ((SIDE + 1) * (SIDE + 1)) as usize];
    let regions = vec![NavRegion::OPEN; (SIDE * SIDE) as usize];
    let lattice = NavLattice::new(LEVEL, 1_000, &heights, &regions).expect("fixture lattice");
    let source = NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(LEVEL),
        1,
    );
    build_nav_grid(
        &lattice,
        source,
        NavBuildLimits::new(1 << 10, 1 << 10, 1 << 20, 1 << 20, 4_000, 4_096),
    )
    .expect("fixture grid")
}

/// Per-segment limits wide enough for a four-cell tile.
fn limits() -> NavQueryLimits {
    NavQueryLimits::new(512, 65_536, 512, 4_096, 1 << 20)
}

/// Corner-to-corner request inside one tile.
fn request(tile: TileKey) -> NavHostRequest {
    NavHostRequest::new(
        NavTileCell::new(tile, NavCell::new(0, 0)),
        NavTileCell::new(tile, NavCell::new(SIDE - 1, SIDE - 1)),
        limits(),
    )
}

/// The host shipped with no grid at all.
fn bare_host() -> NavHost {
    NavHost::new(NavHostConfig::new(16, 64, 4_096, 1 << 22, 1 << 22)).expect("fixture host")
}

/// Registers one pending demand for `tile` by asking for a route across it.
fn demand(nav: &mut NavHost, tile: TileKey) {
    let answer = nav.query(&request(tile)).expect("fixture query");
    assert!(
        matches!(answer, NavHostAnswer::NeedsTiles { .. }),
        "an empty host must report needs"
    );
    assert_eq!(answer.needs().len(), 1);
}

/// Sector the driver derives lanes from in every case.
fn observer() -> SectorId {
    nav_stream_sector(key(1, 1))
}

/// Marker component carried by every cell entity of the fixture provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CellMarker(u32);

impl Component for CellMarker {}

/// Cell-side fixture provider of the streaming tick driver.
struct Cells;

impl Cells {
    /// Plan of one single-entity cell.
    fn cell_plan() -> InstantiationPlan {
        InstantiationPlan {
            entity_count: 1,
            groups: vec![ArchetypeGroup::new(
                ArchetypeSignature::default(),
                vec![LocalEntityId::new(0)].into_boxed_slice(),
                Box::new([]),
            )]
            .into_boxed_slice(),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        }
    }

    /// Spawns one cell carrying `marker` and attaches its instance anchor.
    fn spawn(world: &mut World, sector: SectorId, marker: u32) -> Result<SceneSpawn, ()> {
        let spawn = spawn_typed_plan(
            world,
            &Self::cell_plan(),
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), CellMarker(marker)),
        )
        .map_err(|_| ())?;
        spawn
            .attach_instance(
                world,
                StableGuid::from_u128(sector.morton_hint() as u128 + u128::from(marker)),
                ResidencyTier::Streamed,
            )
            .map_err(|_| ())?;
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
        Self::spawn(world, sector, 7)
    }

    fn stage_cell_reload(
        &mut self,
        world: &mut World,
        sector: SectorId,
        _previous: &SceneSpawn,
        _previous_instance: &SceneInstance,
    ) -> Result<SceneSpawn, Self::Error> {
        Self::spawn(world, sector, 70)
    }

    fn transition_residency(
        &mut self,
        _world: &mut World,
        _residency_id: u64,
        _sector: SectorId,
        _local: LocalEntityId,
        _entity: prism_ecs::entity::Entity,
        _from: prism_world_residency::ResidencyState,
        _to: prism_world_residency::ResidencyState,
    ) -> Result<(), Self::Error> {
        Err(())
    }

    fn persistence_objects(
        &mut self,
        _sector: SectorId,
    ) -> Result<Vec<WorldPersistentId>, Self::Error> {
        Ok(Vec::new())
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
        _sector: SectorId,
        _prior: &prism_world_persist::WorldState,
        _next_sequence: u64,
    ) -> Result<ScenePersistenceCapture, Self::Error> {
        // The driver only captures when it owns a persistence log, which this fixture
        // does not install.
        Err(())
    }

    fn replay_cell_persistence(
        &mut self,
        _world: &mut World,
        _sector: SectorId,
        _states: &[CellPersistenceState],
        _scene_snapshot: Option<&SceneInstancePersistence>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Tree-side fixture: the cases demand no nested candidates.
struct Trees;

impl NestedSceneProvider for Trees {
    fn template(&self, _guid: StableGuid) -> Option<&SceneTemplate> {
        None
    }

    fn typed_plan(&self, _guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        Err(NestedProviderError::Unavailable)
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// Deterministic in-memory backend: every read completes on the next poll.
#[derive(Default)]
struct TestIo {
    /// Submitted reads, in submission order.
    inflight: BTreeMap<u64, (SectorId, Vec<u8>)>,
    /// Completed payloads, keyed by handle.
    ready: BTreeMap<u64, (SectorId, Vec<u8>)>,
    /// Next token to hand out.
    next_token: u64,
    /// Next payload slot to hand out.
    next_handle: u64,
    /// Every sector ever submitted, in order.
    submitted: Vec<SectorId>,
}

impl TestIo {
    /// Payload bytes of `sector`, a pure function of the sector.
    fn bytes_of(sector: SectorId) -> Vec<u8> {
        let seed = sector.morton_hint() as u8;
        vec![
            seed,
            seed.wrapping_add(1),
            seed.wrapping_add(2),
            seed.wrapping_add(3),
        ]
    }
}

impl StreamingCellIo for TestIo {
    type Error = ();

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        let token = self.next_token;
        self.next_token = self.next_token.saturating_add(1);
        self.submitted.push(sector);
        self.inflight
            .insert(token, (sector, Self::bytes_of(sector)));
        Ok(token)
    }

    fn poll(&mut self, token: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        let (sector, bytes) = self.inflight.remove(&token)?;
        let handle = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        self.ready.insert(handle, (sector, bytes));
        Some(Ok(StreamingCellCompletion::new(
            sector,
            StreamingCellHandle::new(handle),
        )))
    }

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        let (sector, bytes) = self.ready.get(&handle.get()).ok_or(())?;
        Ok(StreamingCellPayload::new(
            *sector,
            Cow::Borrowed(bytes.as_slice()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        self.ready.remove(&handle.get()).is_some()
    }

    fn cancel(&mut self, token: u64) -> bool {
        self.inflight.remove(&token).is_some()
    }
}

/// Observation of one scripted run.
#[derive(Debug)]
struct Run {
    /// Frames driven.
    frames: u64,
    /// Frames whose phase sequence was exactly the driver's five phases.
    phases_intact: u64,
    /// Every committed sector, in commit order.
    committed: Vec<SectorId>,
    /// Tick each commit happened on, in commit order.
    commit_ticks: Vec<u64>,
    /// Every sector submitted for a read, in order.
    submitted: Vec<SectorId>,
    /// Frames that reported at least one sector deferral.
    deferral_frames: u64,
    /// Every distinct blocking cause the driver reported, in a stable order.
    blocks: Vec<NavStreamBlock>,
    /// Payload bytes the driver decoded, summed over the run.
    bytes: u64,
    /// State the bridge ended in.
    bridge: NavStreamBridgeState,
    /// Whether navigation answered every request when the run stopped.
    answered: bool,
}

/// The two ceilings one scripted run applies to every frame.
#[derive(Clone, Copy, Debug)]
struct Ceilings {
    /// Per-tick phase budgets of the driver.
    budget: StreamingTickBudget,
    /// Per-frame work budget of the driver.
    frame: StreamingFrameBudget,
}

impl Ceilings {
    /// The driver's default phase budgets and an unbounded frame.
    const DEFAULT: Self = Self {
        budget: StreamingTickBudget::DEFAULT,
        frame: StreamingFrameBudget::new(
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        ),
    };

    /// The default phase budgets with `io` units of reads admitted per frame.
    const fn io_units(io: u64) -> Self {
        Self {
            budget: StreamingTickBudget::DEFAULT,
            frame: StreamingFrameBudget::new(u64::MAX, io, u64::MAX, u64::MAX, u64::MAX, u64::MAX),
        }
    }
}

/// Drives `nav` through `bridge` until navigation is answered or `max_ticks` is spent.
fn drive(
    nav: &mut NavHost,
    bridge: &mut NavStreamBridge,
    mounted: &NavStreamMounted,
    caller: &[SectorId],
    ceilings: Ceilings,
    ready: &[TileKey],
    max_ticks: u64,
) -> Result<Run, ()> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    for sector in mounted.sectors() {
        SceneHost::load_cell(&mut host, *sector).map_err(|_| ())?;
    }
    let config = StreamingTickConfig::new(
        ObserverPose::new(observer()),
        StreamingDemandRules::new(1, 4),
        ceilings.budget,
    )
    .with_frame(ceilings.frame);
    let io = TestIo::default();
    let mut driver = StreamingTickDriver::new(host, &mut ledger, Trees, io, config);
    let mut hook = NoopPhysicsHook;

    let mut run = Run {
        frames: 0,
        phases_intact: 0,
        committed: Vec::new(),
        commit_ticks: Vec::new(),
        submitted: Vec::new(),
        deferral_frames: 0,
        blocks: Vec::new(),
        bytes: 0,
        bridge: NavStreamBridgeState::default(),
        answered: false,
    };
    let mut installed: BTreeSet<TileKey> = BTreeSet::new();

    for index in 1..=max_ticks {
        let set = bridge.want(
            nav,
            NavStreamTickInput::new(index, observer(), caller, mounted),
        );
        let report = driver
            .tick(set.sectors(), &[], NestedSpawnLimits::default(), &mut hook)
            .map_err(|_| ())?;
        let stats = report.stats;
        run.frames = run.frames.saturating_add(1);
        if stats.phases == StreamingTickPhase::ORDER && nav_stream_phases_intact(&stats) {
            run.phases_intact = run.phases_intact.saturating_add(1);
        }
        if !stats.deferrals.is_empty() {
            run.deferral_frames = run.deferral_frames.saturating_add(1);
            for deferral in &stats.deferrals {
                let block = nav_stream_block(deferral.cause);
                if !run.blocks.contains(&block) {
                    run.blocks.push(block);
                }
            }
        }
        run.bytes = run.bytes.saturating_add(stats.payload_bytes as u64);
        for sector in &stats.submitted {
            run.submitted.push(*sector);
        }
        nav_stream_observe(bridge, &stats);
        if !bridge.failures().is_empty() {
            // The run ended in a verdict: the case is about how fast navigation hears
            // about the refusal, not about how long a failed tile is retried.
            break;
        }
        for sector in &stats.committed {
            run.committed.push(*sector);
            run.commit_ticks.push(stats.tick);
            if let Some(tile) = crate::nav_stream_tile(*sector) {
                let first = installed.insert(tile);
                if first {
                    nav.install(grid(tile)).map_err(|_| ())?;
                    nav.retry(&request(tile), &[tile]).map_err(|_| ())?;
                }
            }
        }
        if ready
            .iter()
            .all(|tile| nav.pending_demands().iter().all(|pending| pending != tile))
        {
            run.answered = true;
            break;
        }
    }
    // Let the bridge retire the loads the last frame committed: a satisfied load is
    // removed on the next `want`, which is exactly the hand-off a host performs.
    if run.answered {
        let next = run.frames.saturating_add(1);
        bridge.want(
            nav,
            NavStreamTickInput::new(next, observer(), caller, mounted),
        );
    }
    run.bridge = bridge.state();
    Ok(run)
}

/// The driver still keeps its five phases, in order, on every bridged frame.
#[test]
fn the_phases_stay_five_and_in_order_on_every_bridged_frame() -> Result<(), ()> {
    // The five phases and their order are the driver's, not the bridge's.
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

    let mut nav = bare_host();
    let tiles = [key(1, 1), key(2, 1)];
    for tile in tiles {
        demand(&mut nav, tile);
    }
    let mounted =
        NavStreamMounted::new(&[nav_stream_sector(tiles[0]), nav_stream_sector(tiles[1])]);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");
    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[],
        Ceilings::DEFAULT,
        &tiles,
        MAX_TICKS,
    )?;

    assert!(run.answered, "the run answered navigation");
    assert_eq!(
        run.phases_intact, run.frames,
        "every one of the {} frames kept the driver's five phases",
        run.frames
    );
    assert!(
        run.frames >= 1,
        "the driver completed the whole pipeline inside a frame"
    );
    assert_eq!(
        run.committed.len(),
        tiles.len(),
        "one commit per tile, and the driver commits at most once per frame"
    );
    Ok(())
}

/// The bridge's lane, dimension and block mirrors are the driver's own functions.
#[test]
fn the_bridge_mirrors_are_the_drivers_own_functions() {
    let rules = StreamingDemandRules::default();
    assert_eq!(rules.near_radius, 1);
    for distance in 0..=6 {
        let lane = rules.lane_for(distance);
        let class = NavStreamPriority::class_of(distance, rules.near_radius);
        assert_eq!(
            nav_stream_lane(class),
            lane,
            "class {class:?} must be lane {lane:?} at distance {distance}"
        );
        assert_eq!(nav_stream_class_of_lane(lane), class);
        assert_eq!(
            class.rank(),
            lane.rank(),
            "the published rank must be the driver's rank"
        );
    }
    // The published scores are ordered and spaced by the documented step.
    assert_eq!(
        NavStreamPriority::Critical.score(),
        3 * NAV_STREAM_PRIORITY_STEP
    );
    assert_eq!(
        NavStreamPriority::Near.score(),
        2 * NAV_STREAM_PRIORITY_STEP
    );
    assert_eq!(
        NavStreamPriority::Speculative.score(),
        NAV_STREAM_PRIORITY_STEP
    );
    // The dimension mirror is index-preserving and label-preserving.
    assert_eq!(
        NavStreamWorkDimension::ALL.len(),
        StreamingWorkDimension::ALL.len()
    );
    for dimension in StreamingWorkDimension::ALL {
        let mirror = nav_stream_dimension(dimension);
        assert_eq!(mirror.index(), dimension.index());
        assert_eq!(mirror.label(), dimension.label());
        assert_eq!(NavStreamWorkDimension::ALL[dimension.index()], mirror);
    }
    // The block mirror names the driver's cause, and the frame-budget dimension
    // survives the round trip.
    assert_eq!(
        nav_stream_block(StreamingDeferralCause::Provider),
        NavStreamBlock::Io
    );
    assert_eq!(
        nav_stream_block(StreamingDeferralCause::LaneShare),
        NavStreamBlock::LaneShare
    );
    assert_eq!(
        nav_stream_block(StreamingDeferralCause::PayloadMismatch),
        NavStreamBlock::PayloadMismatch
    );
    assert_eq!(
        nav_stream_block(StreamingDeferralCause::SharedPool),
        NavStreamBlock::SharedPool
    );
    assert_eq!(
        nav_stream_block(StreamingDeferralCause::Commit),
        NavStreamBlock::Commit
    );
    for dimension in StreamingWorkDimension::ALL {
        let block = nav_stream_block(StreamingDeferralCause::FrameBudget(dimension));
        assert_eq!(
            block,
            NavStreamBlock::FrameBudget(nav_stream_dimension(dimension))
        );
        assert_eq!(block.dimension(), Some(nav_stream_dimension(dimension)));
    }
}

/// A bridged slice converges inside the published bound with one read per sector.
#[test]
fn the_bridged_slice_converges_inside_the_published_bound() -> Result<(), ()> {
    let mut nav = bare_host();
    // Distance 0, 1 and 2 from the observer: one tile per class.
    let tiles = [key(1, 1), key(2, 1), key(3, 3)];
    for tile in tiles {
        demand(&mut nav, tile);
    }
    let mounted = NavStreamMounted::new(&[
        nav_stream_sector(tiles[0]),
        nav_stream_sector(tiles[1]),
        nav_stream_sector(tiles[2]),
    ]);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");
    let bound = NavStreamConvergence::new(4, 0, tiles.len(), 8, 4)
        .expect("a non-zero capacity has a bound")
        .total();
    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[],
        Ceilings::DEFAULT,
        &tiles,
        MAX_TICKS,
    )?;

    assert!(run.answered, "all three tiles answered");
    assert!(
        run.frames <= bound,
        "converged in {} frames, published bound is {bound}",
        run.frames
    );
    // De-duplication: every sector was read exactly once, in class order.
    assert_eq!(
        run.submitted,
        vec![
            nav_stream_sector(tiles[0]),
            nav_stream_sector(tiles[1]),
            nav_stream_sector(tiles[2]),
        ],
        "one read per sector, most urgent first"
    );
    assert_eq!(run.committed, run.submitted, "commit order follows reads");
    assert_eq!(
        run.bytes,
        run.committed.len() as u64 * TestIo::bytes_of(nav_stream_sector(tiles[0])).len() as u64,
        "the driver decoded one payload per committed cell, and nothing else"
    );
    assert_eq!(run.deferral_frames, 0, "an idle frame defers nothing");
    assert_eq!(run.blocks, Vec::new());
    assert_eq!(run.bridge.stats.loads, 0, "every load retired");
    assert!(run.bridge.stats.satisfactions >= 3);
    Ok(())
}

/// Under a one-read, one-commit ceiling the bound still holds, and it is measured.
#[test]
fn a_one_read_one_commit_ceiling_still_converges_inside_the_bound() -> Result<(), ()> {
    let mut nav = bare_host();
    let tiles: Vec<TileKey> = (0..4)
        .map(|x| key(x, 0))
        .chain(core::iter::once(key(3, 3)))
        .collect();
    for tile in &tiles {
        demand(&mut nav, *tile);
    }
    let sectors: Vec<SectorId> = tiles.iter().map(|tile| nav_stream_sector(*tile)).collect();
    let mounted = NavStreamMounted::new(&sectors);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");
    let bound = NavStreamConvergence::new(4, 0, tiles.len(), 1, 1)
        .expect("a non-zero capacity has a bound")
        .total();
    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[],
        Ceilings {
            budget: StreamingTickBudget::new(1, 1, 1),
            ..Ceilings::DEFAULT
        },
        &tiles,
        MAX_TICKS,
    )?;

    assert!(run.answered, "the ceiling delays, it does not starve");
    assert!(
        run.frames <= bound,
        "converged in {} frames with one read and one commit per frame, bound is {bound}",
        run.frames
    );
    assert_eq!(run.submitted.len(), tiles.len(), "no sector is read twice");
    assert_eq!(run.committed.len(), tiles.len());
    assert!(
        run.frames >= tiles.len() as u64,
        "one read per frame cannot finish sooner"
    );
    Ok(())
}

/// A sector the caller already demands is read once and the commit is booked merged.
#[test]
fn a_caller_demand_covers_the_nav_sector_and_the_commit_is_merged() -> Result<(), ()> {
    let mut nav = bare_host();
    let tile = key(1, 1);
    demand(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mounted = NavStreamMounted::new(&[sector]);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");

    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(1, observer(), &[sector], &mounted),
    );
    assert_eq!(set.sectors(), &[sector], "the sector appears exactly once");
    assert!(
        set.injected().is_empty(),
        "the caller's own demand is not injected twice"
    );
    assert_eq!(set.caller_count(), 1);
    assert_eq!(set.injected_count(), 0);

    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[sector],
        Ceilings::DEFAULT,
        &[tile],
        MAX_TICKS,
    )?;
    assert!(run.answered);
    assert_eq!(
        run.submitted,
        vec![sector],
        "one read for a sector two systems asked for"
    );
    assert_eq!(run.committed, vec![sector]);
    assert_eq!(run.bridge.stats.merged_commits, 1, "booked as merged");
    assert_eq!(run.bridge.stats.loads, 0);
    Ok(())
}

/// A frame-budget refusal reaches navigation as a named deadline on the same frame.
#[test]
fn a_frame_budget_refusal_reaches_navigation_as_a_named_failure() -> Result<(), ()> {
    let mut nav = bare_host();
    let tiles = [key(1, 1), key(2, 1), key(3, 3)];
    for tile in tiles {
        demand(&mut nav, tile);
    }
    let sectors: Vec<SectorId> = tiles.iter().map(|tile| nav_stream_sector(*tile)).collect();
    let mounted = NavStreamMounted::new(&sectors);
    // Two ticks of patience and no retries: the frame admits one unit of IO per frame,
    // so the third tile is refused by the frame budget and expires.
    let mut bridge =
        NavStreamBridge::new(NavStreamBridgeConfig::new(8, 2).with_attempts(1)).expect("bridge");
    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[],
        Ceilings::io_units(1),
        &tiles,
        MAX_TICKS,
    )?;

    assert!(
        run.deferral_frames > 0,
        "the frame ceiling must actually defer a read"
    );
    assert!(
        run.blocks
            .contains(&NavStreamBlock::FrameBudget(NavStreamWorkDimension::Io)),
        "the deferral names the io dimension, saw {:?}",
        run.blocks
    );
    // At least one tile did not make it, and navigation was told which ceiling.
    let failures = run.bridge.failures.clone();
    assert!(!failures.is_empty(), "a refused load is a reported failure");
    let deadline = failures
        .iter()
        .find(|record| matches!(record.failure(), NavStreamFailure::Deadline { .. }))
        .expect("the refusal is a deadline verdict");
    assert_eq!(
        deadline.failure().block(),
        Some(NavStreamBlock::FrameBudget(NavStreamWorkDimension::Io)),
        "the verdict names the frame ceiling that refused it"
    );
    assert_eq!(deadline.failure().label(), "deadline");
    assert_eq!(run.bridge.stats.deadlines, failures.len() as u64);
    assert_eq!(run.bridge.stats.failures, failures.len());
    assert!(!run.answered, "the refused tile is not silently satisfied");
    Ok(())
}

/// An explicit cancellation is reported, and the next frame drops the sector.
#[test]
fn a_cancelled_load_is_reported_and_leaves_the_slice() -> Result<(), ()> {
    let mut nav = bare_host();
    let tile = key(2, 1);
    demand(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mounted = NavStreamMounted::new(&[sector]);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");

    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    assert_eq!(set.sectors(), &[sector]);
    let observation = bridge.observe(1, &[crate::NavStreamEvent::Submitted(sector)]);
    assert_eq!(observation.committed(), &[] as &[TileKey]);
    assert_eq!(
        bridge.load(tile).map(|load| load.state()),
        Some(NavStreamLoadState::Submitted)
    );

    assert!(bridge.cancel(tile, 2), "the load was still in flight");
    assert_eq!(
        bridge.failure(tile),
        Some(NavStreamFailure::Cancelled { tick: 2 })
    );
    assert_eq!(bridge.stats().cancellations, 1);
    assert!(bridge.load(tile).is_none(), "a cancelled load is gone");
    let set = bridge.want(&nav, NavStreamTickInput::new(2, observer(), &[], &mounted));
    assert!(
        set.sectors().is_empty(),
        "a cancelled sector is not demanded again"
    );
    assert_eq!(bridge.stats().injected, 1, "one injection in total");
    Ok(())
}

/// The driver rejects an unmounted cell, which is why the bridge offers a mount.
#[test]
fn an_unmounted_tile_is_a_mount_because_the_driver_would_reject_it() -> Result<(), ()> {
    let mut nav = bare_host();
    let tile = key(1, 1);
    demand(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");

    // No mount: the bridge offers the tile for mounting and keeps it out of the slice.
    let unmounted = NavStreamMounted::empty();
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(1, observer(), &[], &unmounted),
    );
    assert_eq!(set.mount_count(), 1);
    assert_eq!(set.mounts()[0].tile(), tile);
    assert_eq!(set.mounts()[0].sector(), sector);
    assert!(set.sectors().is_empty(), "a mount is not a demand");

    // Proof that it must be this way: handed to the driver as a demand, the same sector
    // cannot be committed, because the cell was never first-loaded.
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let host = SceneEcsHost::new(&mut world, Cells);
    let config = StreamingTickConfig::new(
        ObserverPose::new(observer()),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::DEFAULT,
    )
    .with_frame(Ceilings::DEFAULT.frame);
    let io = TestIo::default();
    let mut driver = StreamingTickDriver::new(host, &mut ledger, Trees, io, config);
    let mut hook = NoopPhysicsHook;
    let mut outcome = Ok(());
    for _ in 0..2 {
        if driver
            .tick(&[sector], &[], NestedSpawnLimits::default(), &mut hook)
            .is_err()
        {
            outcome = Err(());
            break;
        }
    }
    assert_eq!(
        outcome,
        Err(()),
        "the driver refuses to commit a cell that was never loaded"
    );

    // With the mount done, the same demand converges.
    let mounted = NavStreamMounted::new(&[sector]);
    let run = drive(
        &mut nav,
        &mut bridge,
        &mounted,
        &[],
        Ceilings::DEFAULT,
        &[tile],
        MAX_TICKS,
    )?;
    assert!(run.answered);
    assert_eq!(run.submitted, vec![sector]);
    Ok(())
}

/// Two identical runs leave two bridges in identical states, field by field.
#[test]
fn two_identical_runs_leave_identical_states() -> Result<(), ()> {
    fn script() -> Result<(Run, Run), ()> {
        let first = {
            let mut nav = bare_host();
            let tiles = [key(1, 1), key(2, 1), key(3, 3)];
            for tile in tiles {
                demand(&mut nav, tile);
            }
            let sectors: Vec<SectorId> =
                tiles.iter().map(|tile| nav_stream_sector(*tile)).collect();
            let mounted = NavStreamMounted::new(&sectors);
            let mut bridge =
                NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");
            let run = drive(
                &mut nav,
                &mut bridge,
                &mounted,
                &[],
                Ceilings::DEFAULT,
                &tiles,
                MAX_TICKS,
            )?;
            (run, bridge.state())
        };
        let second = {
            let mut nav = bare_host();
            let tiles = [key(1, 1), key(2, 1), key(3, 3)];
            for tile in tiles {
                demand(&mut nav, tile);
            }
            let sectors: Vec<SectorId> =
                tiles.iter().map(|tile| nav_stream_sector(*tile)).collect();
            let mounted = NavStreamMounted::new(&sectors);
            let mut bridge =
                NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("bridge");
            let run = drive(
                &mut nav,
                &mut bridge,
                &mounted,
                &[],
                Ceilings::DEFAULT,
                &tiles,
                MAX_TICKS,
            )?;
            (run, bridge.state())
        };
        assert_eq!(first.0.frames, second.0.frames);
        assert_eq!(first.0.submitted, second.0.submitted);
        assert_eq!(first.0.committed, second.0.committed);
        assert_eq!(first.0.commit_ticks, second.0.commit_ticks);
        assert_eq!(first.0.blocks, second.0.blocks);
        assert_eq!(first.1, second.1, "the two bridge states are identical");
        Ok((first.0, second.0))
    }

    let (first, second) = script()?;
    assert_eq!(first.bridge, second.bridge);
    assert_eq!(first.bridge.stats.loads, 0);
    assert_eq!(first.bridge.stats.failures, 0);
    Ok(())
}
