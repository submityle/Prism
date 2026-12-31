//! Tests of the [`StreamingTickStage`](crate::StreamingTickStage) frame adapter.
//!
//! The cell provider is a deterministic in-memory one: a read completes on its
//! first poll and its payload is a fixed byte string, so no thread, timer or
//! entropy source participates and a tick sequence is a pure function of its
//! inputs. That is what makes the reproducibility test meaningful.
//!
//! The frame tests drive the real [`WorldFrameDriver`], so the assertions about
//! pass counts, commits, contract rules and rollback are observations of the
//! production composition rather than of the adapter in isolation.

use std::borrow::Cow;
use std::collections::BTreeMap;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_scene::{
    spawn_typed_plan, ArchetypeGroup, ArchetypeSignature, InstantiationPlan, LocalEntityId,
    NestedProviderError, NestedSceneProvider, NestedSpawnLimits, ResidencyTier, SceneInstance,
    SceneSpawn, SceneTemplate, TypedSpawnPlan,
};
use prism_world::fixed_step::{FixedStepBudget, FixedStepClock, FramePass};
use prism_world::{
    CellPersistenceState, NoopPhysicsHook, ObserverPose, SceneEcsHost, SceneEcsProvider, SceneHost,
    ScenePersistenceCapture, ScenePersistenceRestoreLayout, SceneTreeKey, SceneTreeLedger,
    StreamingCellCompletion, StreamingCellHandle, StreamingCellIo, StreamingCellPayload,
    StreamingCellRequest, StreamingDemandRules, StreamingFrameBudget, StreamingIoDenial,
    StreamingPhysicsHook, StreamingTickBudget, StreamingTickConfig,
};
use prism_world_frame::{
    WorldFrameBudget, WorldFrameCause, WorldFrameDriver, WorldFramePassKind, WorldFrameReport,
    WorldFrameRollback, WorldFrameStage, WorldFrameStageError, WorldFrameStreaming,
    WorldFrameStreamingPhase,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_residency::ResidencyState;
use prism_world_stream::SectorId;

use crate::{
    streaming_pass_work, tick_caps_are_unbounded, InterimPassPolicy, IoTickHook,
    StreamingStageCause, StreamingStageError, StreamingStagePolicy, StreamingTickStage,
    DEFAULT_CELL_PAYLOAD_CAP_BYTES,
};

/// Fixed step of the frame clock, in nanoseconds.
const STEP_NANOS: u64 = 10_000_000;
/// Bytes one fixture cell read delivers.
///
/// Small enough to stay inside a single 64 KiB pool unit, which keeps the
/// expected work numbers readable.
const PAYLOAD_BYTES: usize = 4 * 1024;
/// The one sector the fixture loads and demands.
const SECTOR: SectorId = SectorId::new(0, 1, 0, 0);
/// Nothing at all, for the frames that demand no cell.
const NOTHING: [SectorId; 0] = [];

/// Failure of a test fixture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TestError {
    /// The fixed-step clock rejected the fixture budget.
    Clock,
    /// The fixture host refused to load a cell.
    Load,
}

/// Failure surface of the in-memory cell provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IoFault {
    /// The provider refuses every submission.
    Submit,
    /// The handle names no payload the provider holds.
    UnknownHandle,
}

/// Failure surface of the failing physics hook.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HookFault {
    /// The hook refuses the post-commit pass.
    AfterCommit,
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
        _entity: Entity,
        _from: ResidencyState,
        _to: ResidencyState,
    ) -> Result<(), Self::Error> {
        Ok(())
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
        // The driver only captures when it owns a persistence log, which this
        // fixture does not install.
        Err(())
    }

    fn replay_cell_persistence(
        &mut self,
        _world: &mut World,
        _sector: SectorId,
        _states: &[CellPersistenceState],
        _scene_snapshot: Option<&prism_scene::SceneInstancePersistence>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Tree-side fixture: the scenario demands no nested candidates.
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

/// Cell provider that completes every read on the first poll.
///
/// The payload lives in the provider's own buffer, so `payload` hands back a
/// borrow instead of a copy and the fixture exercises the real
/// borrow-then-release contract rather than an owned-bytes shortcut.
struct InstantCellIo {
    next_token: u64,
    in_flight: BTreeMap<u64, SectorId>,
    ready: BTreeMap<u64, SectorId>,
    payload: Vec<u8>,
    refuse_submit: bool,
    /// Tick numbers the installed [`IoTickHook`] reported, in call order.
    begins: Vec<u64>,
}

impl InstantCellIo {
    /// A provider that completes reads of [`PAYLOAD_BYTES`] bytes.
    fn new() -> Self {
        Self {
            next_token: 0,
            in_flight: BTreeMap::new(),
            ready: BTreeMap::new(),
            payload: vec![0x5a; PAYLOAD_BYTES],
            refuse_submit: false,
            begins: Vec::new(),
        }
    }

    /// The same provider, but every submission fails.
    fn refusing() -> Self {
        Self {
            refuse_submit: true,
            ..Self::new()
        }
    }
}

impl StreamingCellIo for InstantCellIo {
    type Error = IoFault;

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, IoFault> {
        if self.refuse_submit {
            return Err(IoFault::Submit);
        }
        let token = self.next_token;
        self.next_token = self.next_token.saturating_add(1);
        self.in_flight.insert(token, request.sector());
        Ok(token)
    }

    fn poll(&mut self, request: u64) -> Option<Result<StreamingCellCompletion, IoFault>> {
        let sector = self.in_flight.remove(&request)?;
        self.ready.insert(request, sector);
        Some(Ok(StreamingCellCompletion::new(
            sector,
            StreamingCellHandle::new(request),
        )))
    }

    fn payload(&self, handle: StreamingCellHandle) -> Result<StreamingCellPayload<'_>, IoFault> {
        let sector = self
            .ready
            .get(&handle.get())
            .copied()
            .ok_or(IoFault::UnknownHandle)?;
        Ok(StreamingCellPayload::new(
            sector,
            Cow::Borrowed(self.payload.as_slice()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        self.ready.remove(&handle.get()).is_some()
    }

    fn cancel(&mut self, request: u64) -> bool {
        self.in_flight.remove(&request).is_some()
    }

    fn classify_submit_error(&self, _error: &Self::Error) -> StreamingIoDenial {
        StreamingIoDenial::Other
    }
}

/// Records the tick number the stage announces before each tick.
///
/// A plain `fn` item, not a closure: [`IoTickHook`] is a function pointer, so a
/// host composes it without allocating.
fn record_begin(io: &mut InstantCellIo, tick: u64) {
    io.begins.push(tick);
}

/// Physics hook that refuses the post-commit pass.
struct FailingHook;

impl StreamingPhysicsHook for FailingHook {
    type Error = HookFault;

    fn after_commit(
        &mut self,
        _world: &World,
        _tick: u64,
        _committed: &[SectorId],
        _trees: &[SceneTreeKey],
    ) -> Result<(), Self::Error> {
        Err(HookFault::AfterCommit)
    }
}

/// The tick configuration every fixture uses.
fn tick_config() -> StreamingTickConfig {
    StreamingTickConfig::new(
        ObserverPose::new(SECTOR),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::new(8, 4, 4),
    )
}

/// The fixed-step clock the frame driver runs on.
fn clock() -> Result<FixedStepClock, TestError> {
    FixedStepClock::new(STEP_NANOS, FixedStepBudget::new(4, 4_096, 250_000_000, 1))
        .map_err(|_| TestError::Clock)
}

/// A frame pass of `frame` with one executed sub-step.
fn pass(frame: u64) -> FramePass {
    FramePass {
        frame,
        steps: 1,
        alpha: prism_world::fixed_step::FixedAlpha::ZERO,
        presentation_nanos: 0,
    }
}

/// The declared cost must be a real ceiling derived from the two tick ledgers.
///
/// Intent: `pass_work` may not be a made-up constant. The expected numbers below
/// are the module's documented formula evaluated by hand, so the test fails if
/// the formula and the documentation ever drift apart.
#[test]
fn declared_work_is_derived_from_the_tick_ledgers() {
    let config = tick_config();
    let policy = StreamingStagePolicy::DEFAULT;
    let final_pass = WorldFramePassKind::Final;

    // Tick caps (8 reads, 4 cells, 4 trees) against an unbounded frame budget:
    // io=8, cells=4, trees=4, bytes=4x256=1024 (payload cap 16 MiB is 256 pool
    // units), physics=min(4+4, unbounded)=8, so 8+1024+4+4+8 = 1048.
    assert_eq!(
        streaming_pass_work(&config, &policy, final_pass, true),
        1_048
    );

    // A bounded frame budget takes the smaller ceiling per dimension: io=3,
    // cells=2, trees=1, bytes=min(2, 2x256)=2, physics=min(3, 6)=3, so 11.
    let bounded = config.with_frame(StreamingFrameBudget {
        max_work_units: 64,
        max_io_units: 3,
        max_decode_bytes: 128 * 1024,
        max_cell_commits: 2,
        max_tree_units: 1,
        max_physics_touches: 6,
    });
    assert_eq!(streaming_pass_work(&bounded, &policy, final_pass, true), 11);

    // The frame's own total ceiling is the outer bound.
    let capped = bounded.with_frame(StreamingFrameBudget {
        max_work_units: 4,
        ..bounded.frame
    });
    assert_eq!(streaming_pass_work(&capped, &policy, final_pass, true), 4);

    // A mid-frame pass runs no phase, so it may not reserve anything.
    assert_eq!(
        streaming_pass_work(&config, &policy, WorldFramePassKind::Interim, true),
        0
    );
    // A stage that does not take part reserves nothing either.
    assert_eq!(streaming_pass_work(&config, &policy, final_pass, false), 0);

    // A smaller payload ceiling tightens the byte term and leaves the rest.
    let small_payload = policy.with_payload_cap(0);
    assert_eq!(
        streaming_pass_work(&config, &small_payload, final_pass, true),
        8 + 4 + 4 + 8
    );

    // The fixture budget's caps are the explicit ones, not `usize::MAX`.
    assert!(!tick_caps_are_unbounded(&config.budget));
    assert_eq!(DEFAULT_CELL_PAYLOAD_CAP_BYTES, 16 * 1024 * 1024);
}

/// One frame runs exactly one tick and publishes at most once.
#[test]
fn a_frame_runs_one_tick_and_publishes_once() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());

    // The first advance only establishes the time base: no sub-step runs, so the
    // frame never reaches the streaming stage.
    let origin = driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    assert_eq!(origin.streaming.passes, 0);
    assert_eq!(origin.streaming.commits, 0);

    let report = driver
        .advance(STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    assert!(report.stage_visited(WorldFrameStage::Stream));
    // One sub-step, stride 0: exactly one final pass, and the tick's single
    // atomic commit went through.
    assert_eq!(report.streaming.passes, 1);
    assert_eq!(report.streaming.interim, 0);
    assert_eq!(report.streaming.commits, 1);
    assert_eq!(report.streaming.committed_cells, 1);
    assert_eq!(driver.stages().2.ticks(), 1);
    // The tick ran every phase, in the canonical order.
    assert_eq!(
        report.streaming.phases.as_slice(),
        &WorldFrameStreamingPhase::ORDER[..]
    );
    Ok(())
}

/// A stride opens mid-frame passes, and every one of them defers the tick.
///
/// Intent: the adapter must not run the streaming tick more than once per frame,
/// because one tick is one commit. The orchestrator still sees the passes the
/// stride asked for, marked as deferred, and still sees exactly one commit.
#[test]
fn a_stride_defers_every_mid_frame_pass_without_committing() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ())
            .try_with_streaming_stride(2)
            .map_err(|_| TestError::Clock)?;

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    // Four sub-steps at stride 2 open a pass after sub-step 2 and after sub-step
    // 4, which is the frame's final boundary.
    let report = driver
        .advance(4 * STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    assert_eq!(report.steps_executed, 4);
    assert_eq!(report.streaming.passes, 2);
    assert_eq!(report.streaming.interim, 1);
    assert_eq!(report.streaming.commits, 1);
    assert_eq!(report.streaming.committed_cells, 1);
    // One tick, not two: the deferred boundary ran no phase.
    assert_eq!(driver.stages().2.ticks(), 1);
    assert_eq!(driver.stages().2.interim_passes(), 1);
    Ok(())
}

/// A deferred pass reports no phase, no work and no commit.
///
/// This is the property the frame's contract rules read: an interim pass that
/// reported any phase or a commit attempt would be refused as
/// `ContractRule::InterimCommit` or `ContractRule::CommitPhaseMissing`.
#[test]
fn a_deferred_pass_reports_no_phase_and_no_work() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let mut stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );

    assert_eq!(stage.pass_work(&pass(1), WorldFramePassKind::Interim), 0);
    let receipt = stage
        .pass(pass(1), WorldFramePassKind::Interim, &[SECTOR])
        .map_err(|_| TestError::Load)?;
    assert!(!receipt.commit_attempted);
    assert!(receipt.phases.is_empty());
    assert_eq!(receipt.work_units, 0);
    assert_eq!(receipt.deferred, 1);
    assert_eq!(receipt.committed_cells, 0);
    // The tick never ran, so its index and the stage's counter both stand still.
    assert_eq!(stage.driver().tick_index(), 0);
    assert_eq!(stage.ticks(), 0);
    Ok(())
}

/// A second final pass for the same frame is refused, and refused *early*.
///
/// Intent: a frame publishes at most once. The refusal happens before the tick
/// runs, so no second transaction can reach the scene tree, and it reports what
/// the first pass published so the orchestrator keeps that publish instead of
/// retracting it.
#[test]
fn a_second_final_pass_for_the_same_frame_is_refused() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let mut stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );

    let first = stage
        .pass(pass(1), WorldFramePassKind::Final, &[SECTOR])
        .map_err(|_| TestError::Load)?;
    assert!(first.commit_attempted);
    assert_eq!(first.committed_cells, 1);
    let tick_after_first = stage.driver().tick_index();

    let second = stage.pass(pass(1), WorldFramePassKind::Final, &[SECTOR]);
    let Err(error) = second else {
        panic!("a second final pass of the same frame must be refused");
    };
    assert_eq!(error.cause(), StreamingStageCause::DuplicateFinalPass);
    assert_eq!(error.code(), "streaming_duplicate_final_pass");
    // The published state of the first pass is reported, not dropped.
    assert_eq!(
        error.published(),
        Some(prism_world_frame::WorldFramePublished { cells: 1, trees: 0 })
    );
    // No second tick, so no second transaction.
    assert_eq!(stage.driver().tick_index(), tick_after_first);
    assert_eq!(stage.ticks(), 1);
    Ok(())
}

/// A refused read is deferred by the tick, and the adapter reports that, not a
/// failure it invented.
///
/// Intent: `StreamingTickDriver` converts a provider submit error into a
/// `StreamingDeferralCause::Provider` deferral of that sector and keeps the tick
/// alive, so a frame whose IO provider refuses everything still seals — with no
/// commit. Faking a stage failure here would tell the orchestrator to retract
/// sub-steps that were never abandoned.
#[test]
fn a_refused_read_is_deferred_not_turned_into_a_frame_failure() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::refusing(),
        tick_config(),
        NoopPhysicsHook,
    );
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    let report = driver
        .advance(STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    // The pass ran and the tick sealed the frame; it simply had nothing to
    // publish, because the only read it wanted was refused.
    assert_eq!(report.streaming.passes, 1);
    assert_eq!(report.streaming.commits, 0);
    assert_eq!(report.streaming.committed_cells, 0);
    // The deferred sector keeps its demand, so the next frame retries it instead
    // of dropping it.
    assert_eq!(driver.stages().2.driver().demand_count(), 1);
    Ok(())
}

/// Every cause has a stable, machine-readable code.
///
/// Intent: the code string is what `WorldFrameCause::Stage { code }` carries, so
/// it is part of the frame's observable contract. Renaming one is a breaking
/// change and this table is where that shows up.
#[test]
fn every_cause_has_a_stable_code() {
    let table = [
        (StreamingStageCause::Demand, "streaming_demand_failed"),
        (
            StreamingStageCause::IoAdmission,
            "streaming_io_admission_failed",
        ),
        (
            StreamingStageCause::Completion,
            "streaming_completion_failed",
        ),
        (StreamingStageCause::Commit, "streaming_commit_failed"),
        (StreamingStageCause::Physics, "streaming_physics_failed"),
        (
            StreamingStageCause::DuplicateFinalPass,
            "streaming_duplicate_final_pass",
        ),
        (StreamingStageCause::Disabled, "streaming_disabled"),
        (
            StreamingStageCause::InterimRejected,
            "streaming_interim_rejected",
        ),
    ];
    for (cause, code) in table {
        assert_eq!(cause.code(), code);
        assert_eq!(StreamingStageError::new(cause).code(), code);
        // Display repeats the code, so a log line and a receipt agree.
        assert_eq!(format!("{cause}"), code);
    }
    // The first five causes belong to a tick phase, the refusals do not.
    assert_eq!(
        StreamingStageCause::Demand.phase(),
        Some(prism_world::StreamingTickPhase::Demand)
    );
    assert_eq!(
        StreamingStageCause::Physics.phase(),
        Some(prism_world::StreamingTickPhase::Physics)
    );
    assert_eq!(StreamingStageCause::Disabled.phase(), None);
}

/// A physics-hook failure keeps the commit it already published.
///
/// Intent: phase ⑤ runs after the atomic commit, so the frame may not report
/// `NothingPublished` and may not retract the cells it just published. The error
/// carries the published counts, which is what makes the rollback
/// `PublishedRetained` rather than a retraction.
#[test]
fn a_failing_physics_hook_keeps_the_publish() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        FailingHook,
    );
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    let Err(error) = driver.advance(STEP_NANOS, &[SECTOR], &()) else {
        panic!("a hook that fails after a commit must fail the frame");
    };
    assert_eq!(error.stage(), WorldFrameStage::Stream);
    assert_eq!(error.code(), "streaming_physics_failed");
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 1, trees: 0 }
    );
    // A failed pass is never recorded: `record_pass` only runs for a receipt, so
    // the frame summary keeps zero commits. The published counts therefore live
    // in the failure, which is exactly what `resolve_failure` reads.
    assert_eq!(error.report.streaming.commits, 0);
    assert_eq!(error.report.streaming.committed_cells, 0);
    assert!(!matches!(
        error.rollback(),
        WorldFrameRollback::NothingPublished | WorldFrameRollback::SubStepsRetracted { .. }
    ));
    Ok(())
}

/// A frame that cannot pay the declared work is refused before the tick runs.
///
/// Intent: the declared cost is what the orchestrator reserves, so a frame budget
/// below it must stop the frame at the charge. The stage's own tick counter is
/// the proof that no IO was submitted: the tick never ran.
#[test]
fn a_frame_that_cannot_pay_the_declared_work_is_refused() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );
    // 100 units cannot cover the 1048 the pass declares.
    let mut driver = WorldFrameDriver::new(
        clock()?,
        WorldFrameBudget::new(4, u64::MAX, u64::MAX, 100, u64::MAX),
        (),
        (),
        stage,
        (),
    );

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    let Err(error) = driver.advance(STEP_NANOS, &[SECTOR], &()) else {
        panic!("a frame budget below the declared work must refuse the pass");
    };
    assert!(matches!(
        error.failure.cause,
        WorldFrameCause::Budget {
            stage: WorldFrameStage::Stream,
            ..
        }
    ));
    assert_eq!(error.report.streaming.commits, 0);
    assert_eq!(driver.stages().2.ticks(), 0);
    Ok(())
}

/// Two identical frame sequences report field-identical frames.
///
/// Intent: the adapter adds no clock, entropy or iteration-order dependence, so
/// the reprojection of a whole frame is a pure function of its inputs. The
/// scenario mixes an idle frame, a committing frame and a deferred mid-frame
/// boundary, which is the shape a host actually runs.
#[test]
fn two_identical_frame_sequences_report_identical_frames() -> Result<(), TestError> {
    let first = scenario()?;
    let second = scenario()?;
    assert_eq!(first.len(), second.len());
    for (left, right) in first.iter().zip(second.iter()) {
        assert_eq!(left, right);
    }
    Ok(())
}

/// Runs the deterministic three-frame scenario.
fn scenario() -> Result<Vec<WorldFrameReport>, TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut reports = Vec::new();
    {
        let mut host = SceneEcsHost::new(&mut world, Cells);
        SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
        let stage = StreamingTickStage::new(
            host,
            &mut ledger,
            Trees,
            InstantCellIo::new(),
            tick_config(),
            NoopPhysicsHook,
        );
        let mut driver =
            WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ())
                .try_with_streaming_stride(2)
                .map_err(|_| TestError::Clock)?;

        // Frame 1: time base only. Frames 2 and 3: four sub-steps at stride 2,
        // so one deferred boundary and one final commit each, the second on a
        // tick that already carries the previous frame's state.
        reports.push(
            driver
                .advance(0, &NOTHING, &())
                .map_err(|_| TestError::Load)?,
        );
        reports.push(
            driver
                .advance(4 * STEP_NANOS, &[SECTOR], &())
                .map_err(|_| TestError::Load)?,
        );
        reports.push(
            driver
                .advance(8 * STEP_NANOS, &[SECTOR], &())
                .map_err(|_| TestError::Load)?,
        );
    }
    Ok(reports)
}

/// The reject policy turns a stride into a configuration error.
///
/// Intent: an adapter that cannot honour a mid-frame boundary must say so when
/// the frame is built, not silently defer it. `Reject` is the fail-closed choice
/// and the frame crate's own rule for it is
/// `WorldFrameConfigRule::StrideRequiresInterimStreaming`.
#[test]
fn the_reject_policy_makes_a_stride_a_configuration_error() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    )
    .with_policy(StreamingStagePolicy::DEFAULT.with_interim(InterimPassPolicy::Reject));
    assert!(!WorldFrameStreaming::supports_interim(&stage));

    let driver = WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());
    let Err(error) = driver.try_with_streaming_stride(1) else {
        panic!("a stage that refuses interim passes must refuse a stride");
    };
    assert_eq!(
        error.rule,
        prism_world_frame::WorldFrameConfigRule::StrideRequiresInterimStreaming { stride: 1 }
    );

    // A policy that defers accepts the same stride, and so does stride 0.
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    );
    let driver = WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());
    assert!(driver.try_with_streaming_stride(1).is_ok());
    Ok(())
}

/// The per-tick hook runs once per final pass and never for an interim one.
///
/// Intent: the share ledger of `StreamingCellIoAdapter` only resets its per-tick
/// metering through `begin_tick`, and the stage cannot call that itself without
/// naming one provider. The hook is where the host wires it, so it must fire
/// exactly once per tick and before the tick runs — not per frame pass.
#[test]
fn the_tick_hook_runs_once_per_final_pass() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    )
    .with_tick_hook(record_begin);
    assert_eq!(
        stage.tick_hook(),
        Some(record_begin as IoTickHook<InstantCellIo>)
    );
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ())
            .try_with_streaming_stride(2)
            .map_err(|_| TestError::Clock)?;

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    driver
        .advance(4 * STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    // Two passes ran, one interim and one final, and only the final one ticked.
    assert_eq!(driver.stages().2.driver().io().begins.as_slice(), &[1]);

    // The next frame ticks again, on the next number.
    driver
        .advance(8 * STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    assert_eq!(driver.stages().2.driver().io().begins.as_slice(), &[1, 2]);
    assert_eq!(driver.stages().2.ticks(), 2);
    Ok(())
}

/// A disabled stage takes no part and reserves nothing.
#[test]
fn a_disabled_stage_takes_no_part() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    )
    .with_policy(StreamingStagePolicy::DEFAULT.with_enabled(false));
    let mut driver =
        WorldFrameDriver::new(clock()?, WorldFrameBudget::UNLIMITED, (), (), stage, ());

    driver
        .advance(0, &NOTHING, &())
        .map_err(|_| TestError::Load)?;
    let report = driver
        .advance(STEP_NANOS, &[SECTOR], &())
        .map_err(|_| TestError::Load)?;
    assert_eq!(report.streaming.passes, 0);
    assert_eq!(report.streaming.commits, 0);
    assert_eq!(
        report.work_used(prism_world_frame::WorldFrameWorkDimension::Streaming),
        0
    );
    Ok(())
}

/// The nested spawn limits the fixture stages no tree for.
#[test]
fn nested_limits_are_configurable() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    SceneHost::load_cell(&mut host, SECTOR).map_err(|_| TestError::Load)?;
    let stage = StreamingTickStage::new(
        host,
        &mut ledger,
        Trees,
        InstantCellIo::new(),
        tick_config(),
        NoopPhysicsHook,
    )
    .with_candidates(Vec::new())
    .with_limits(NestedSpawnLimits {
        max_depth: 2,
        max_instances: 16,
    });
    let debug = format!("{stage:?}");
    assert!(debug.contains("StreamingTickStage"));
    let _ = stage.into_driver();
    Ok(())
}
