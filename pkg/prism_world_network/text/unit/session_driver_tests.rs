//! Executable evidence for the end-to-end session driver.
//!
//! Each case runs the shipped host loop end to end: authoritative state, the AOI
//! filter, the per-tick byte budget, the chunk encoders, the deterministic
//! impairment simulator, the client decoders and assemblers, and `apply`. The
//! assertions compare the replicated state with the authoritative state byte for
//! byte instead of trusting a status flag.

use alloc::vec;
use alloc::vec::Vec;

use prism_world_persist::{DeltaError, EntityBinding, FieldId, LocalInstanceId, TemplateId};
use prism_world_stream::{AabbI64, GlobalPos, SectorId};

use super::*;
use crate::{
    AoiError, AoiTarget, ChunkOutcome, DriverBudget, DriverBudgetKind, DriverError,
    ImpairmentProfile, InstanceState, InstanceVariantState, OverrideDelta, OverrideValue,
    ReplicationBudget, ResidentTree, SceneTreeDelta, SceneTreeEntry, SceneTreeState,
    SceneTreeVersion, SessionId, MIN_TICK_BYTES,
};

/// Failure marker for the `Result`-based test style used by this crate.
enum TestFailure {
    /// The driver refused work that was expected to succeed.
    Driver(DriverError),
    /// The scene tree codec or state machine failed.
    Scene(SceneTreeError),
    /// The residency codec or state machine failed.
    Residency(ResidencyError),
    /// Interest evaluation or an override operation failed.
    Aoi(AoiError),
    /// The override delta of a fixture instance was invalid.
    Delta(DeltaError),
    /// A fixture helper was misused; the string names the broken assumption.
    Fixture(&'static str),
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(error) => write!(formatter, "driver: {error:?}"),
            Self::Scene(error) => write!(formatter, "scene tree: {error:?}"),
            Self::Residency(error) => write!(formatter, "residency: {error:?}"),
            Self::Aoi(error) => write!(formatter, "aoi: {error:?}"),
            Self::Delta(error) => write!(formatter, "delta: {error:?}"),
            Self::Fixture(note) => write!(formatter, "fixture: {note}"),
        }
    }
}

impl From<DriverError> for TestFailure {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

impl From<SceneTreeError> for TestFailure {
    fn from(value: SceneTreeError) -> Self {
        Self::Scene(value)
    }
}

impl From<ResidencyError> for TestFailure {
    fn from(value: ResidencyError) -> Self {
        Self::Residency(value)
    }
}

impl From<AoiError> for TestFailure {
    fn from(value: AoiError) -> Self {
        Self::Aoi(value)
    }
}

impl From<DeltaError> for TestFailure {
    fn from(value: DeltaError) -> Self {
        Self::Delta(value)
    }
}

const TEMPLATE: TemplateId = TemplateId(21);

/// Session of the single replicated client.
const CLIENT: SessionId = SessionId(0x00C1_1E47);

/// Session of a second observer that holds a connection slot but no replica.
const SPECTATOR: SessionId = SessionId(0x005F_EC7A);

/// Seed every deterministic case starts from.
const SEED: u64 = 0x0BAD_C0DE_1234_5678;

fn tree(id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TEMPLATE, id)
}

fn point(x: i64) -> GlobalPos {
    GlobalPos::new(x, 0, 0)
}

/// Bounds of a ten-unit-wide subject centred on `x`.
fn bounds_at(x: i64) -> Result<AabbI64, TestFailure> {
    AabbI64::new(point(x - 5), point(x + 5)).ok_or(TestFailure::Fixture("bounds must be ordered"))
}

/// The observer every case replicates to: everything within the world is inside.
fn observer() -> Result<AoiObserver, TestFailure> {
    Ok(AoiObserver::new(point(0), 1_000, 100)?)
}

/// An instance whose single field tracks `value`.
fn instance(local: u64, value: u64) -> Result<InstanceState, TestFailure> {
    let overrides = OverrideDelta::single(FieldId(1), OverrideValue::Unsigned(value))?;
    Ok(InstanceState::new(
        LocalInstanceId(local),
        overrides,
        InstanceVariantState::none(),
    )?)
}

fn scene(
    version: u64,
    trees: Vec<(SceneTreeKey, Vec<InstanceState>)>,
) -> Result<SceneTreeState, TestFailure> {
    let mut entries = Vec::new();
    for (key, instances) in trees {
        entries.push(SceneTreeEntry::new(key, instances)?);
    }
    Ok(SceneTreeState::new(SceneTreeVersion(version), entries)?)
}

fn residency(
    version: u64,
    trees: Vec<(SceneTreeKey, Vec<EntityBinding>)>,
) -> Result<ResidencyState, TestFailure> {
    let mut residents = Vec::new();
    for (key, bindings) in trees {
        residents.push(ResidentTree::new(key, None, bindings)?);
    }
    Ok(ResidencyState::new(
        ResidencyVersion(version),
        vec![sector()],
        residents,
    )?)
}

fn sector() -> SectorId {
    SectorId::new(0, 0, 0, 0)
}

fn binding(entity: u64, local: u64) -> EntityBinding {
    EntityBinding::new(entity, LocalInstanceId(local))
}

/// Entities the world script binds into tree one.
const ENTITIES: [u64; 4] = [101, 102, 103, 104];

/// Returns the authoritative pair plus the interest list at `tick`.
///
/// Tree one grows one instance per tick and every instance carries a field whose
/// value is the tick, so two consecutive ticks always differ in both streams.
/// Every subject sits at the origin, well inside the enter radius, so the
/// authoritative state is entirely inside the interest band and the projection is
/// the identity: the client can be compared with the authority directly.
fn world(tick: u64) -> Result<(SceneTreeState, ResidencyState, Vec<AoiSubject>), TestFailure> {
    let count = 1 + tick.min(3);
    let mut instances = Vec::new();
    let mut bindings = Vec::new();
    for index in 0..count {
        instances.push(instance(index, tick)?);
        bindings.push(binding(
            ENTITIES[usize::try_from(index).unwrap_or(0)],
            index,
        ));
    }
    let scene_state = scene(
        tick,
        vec![(tree(1), instances), (tree(2), vec![instance(0, tick)?])],
    )?;
    let residency_state = residency(
        tick,
        vec![(tree(1), bindings), (tree(2), vec![binding(9, 0)])],
    )?;
    let mut subjects = vec![
        AoiSubject::new(AoiTarget::Tree(tree(1)), bounds_at(0)?),
        AoiSubject::new(AoiTarget::Tree(tree(2)), bounds_at(0)?),
    ];
    for entity in ENTITIES {
        subjects.push(AoiSubject::new(AoiTarget::Entity(entity), bounds_at(0)?));
    }
    subjects.push(AoiSubject::new(AoiTarget::Entity(9), bounds_at(0)?));
    Ok((scene_state, residency_state, subjects))
}

/// Creates a connected driver holding the state of tick one.
fn connected(profile: ImpairmentProfile) -> Result<SessionDriver, TestFailure> {
    let mut driver = SessionDriver::new(SEED, DriverBudget::DEFAULT, profile)?;
    driver.connect(CLIENT, observer()?)?;
    let (scene_state, residency_state, subjects) = world(1)?;
    driver.set_authority(scene_state, residency_state);
    driver.set_subjects(subjects);
    Ok(driver)
}

/// Creates a connected driver at tick one and settles the initial snapshot.
fn settled(profile: ImpairmentProfile) -> Result<SessionDriver, TestFailure> {
    let mut driver = connected(profile)?;
    for _ in 0..4 {
        driver.tick()?;
    }
    Ok(driver)
}

/// Replaces the authority with the state of `tick`.
fn advance(driver: &mut SessionDriver, tick: u64) -> Result<(), TestFailure> {
    let (scene_state, residency_state, subjects) = world(tick)?;
    driver.set_authority(scene_state, residency_state);
    driver.set_subjects(subjects);
    Ok(())
}

/// Returns `authority` rebuilt at the generation `state` holds.
///
/// The generation of a replicated state is the tick that produced it, so a
/// replica that legitimately stayed put on one stream carries an older
/// generation than the authority. The contents of the two are still comparable,
/// and comparing them at the replica's own generation is exactly the claim under
/// test: every tree, instance, component, binding, and sector is equal.
fn aligned_scene(
    state: &SceneTreeState,
    authority: &SceneTreeState,
) -> Result<SceneTreeState, TestFailure> {
    let entries: Vec<SceneTreeEntry> = authority.trees().cloned().collect();
    Ok(SceneTreeState::new(state.version(), entries)?)
}

/// Returns `authority` rebuilt at the residency generation `state` holds.
fn aligned_residency(
    state: &ResidencyState,
    authority: &ResidencyState,
) -> Result<ResidencyState, TestFailure> {
    let trees: Vec<ResidentTree> = authority.trees().cloned().collect();
    Ok(ResidencyState::new(
        state.version(),
        authority.sectors().collect(),
        trees,
    )?)
}

/// Asserts the replica equals the authoritative state field by field.
fn assert_replicated(driver: &SessionDriver, tick: u64) -> Result<(), TestFailure> {
    let (scene_state, residency_state, _) = world(tick)?;
    let client_scene = driver.client().scene();
    let client_residency = driver.client().residency();
    assert_eq!(
        client_scene,
        &aligned_scene(client_scene, &scene_state)?,
        "every client scene tree field must equal the authority"
    );
    assert_eq!(
        client_residency,
        &aligned_residency(client_residency, &residency_state)?,
        "every client residency field must equal the authority"
    );
    assert!(
        driver.converged(),
        "the replica must equal the published baseline"
    );
    let connection = driver
        .connection()
        .ok_or(TestFailure::Fixture("the client must stay connected"))?;
    assert_eq!(
        client_scene.version(),
        connection.scene().version(),
        "the replica must hold the published scene generation"
    );
    assert_eq!(
        client_residency.version(),
        connection.residency().version(),
        "the replica must hold the published residency generation"
    );
    Ok(())
}

/// A lossless link must replicate every field within ten ticks.
///
/// The world changes on every tick, so this case also proves the incremental path
/// carries the changes instead of a single lucky snapshot.
#[test]
fn lossless_link_replicates_every_field_after_ten_ticks() -> Result<(), TestFailure> {
    let mut driver = connected(ImpairmentProfile::LOSSLESS)?;
    for tick in 1..=10u64 {
        advance(&mut driver, tick)?;
        let report = driver.tick()?;
        assert_eq!(report.tick(), tick);
        assert_eq!(
            report.client_scene_version(),
            tick,
            "the client follows the generation of the tick"
        );
        assert!(
            report.converged(),
            "tick {tick} must already be converged on a lossless link"
        );
        assert!(report.frames_sent() > 0, "tick {tick} must send a change");
    }
    assert_replicated(&driver, 10)?;
    assert_eq!(driver.client().scene_version(), 10);
    assert_eq!(
        driver.client().scene_transitions().len(),
        10,
        "one applied delta per tick after the initial snapshot"
    );
    assert!(
        driver
            .client()
            .scene_transitions()
            .iter()
            .skip(1)
            .all(|transition| transition.base() > 0),
        "no delta after the snapshot restarts from base zero"
    );
    assert_eq!(driver.resync_count(), 1, "only the first tick resyncs");
    assert_eq!(driver.data_counters().dropped(), 0);
    Ok(())
}

/// The initial tick must be a base-zero snapshot.
#[test]
fn first_tick_is_a_full_snapshot() -> Result<(), TestFailure> {
    let mut driver = connected(ImpairmentProfile::LOSSLESS)?;
    let report = driver.tick()?;
    assert_eq!(report.outcome(), TickOutcome::Resynced);
    let transitions = driver.client().scene_transitions();
    assert_eq!(transitions.len(), 1);
    assert!(transitions[0].is_full_snapshot());
    assert_eq!(transitions[0].base(), 0);
    assert_eq!(transitions[0].target(), report.baseline_scene_version());
    assert_replicated(&driver, 1)?;
    Ok(())
}

/// A twenty percent loss link with reordering and duplication must converge.
///
/// The world changes for twenty ticks and is then left alone. Measured on the
/// fixed seed: 36 chunks offered, 7 lost, 2 duplicated, 8 delayed, 31 delivered,
/// nine lost generations repaired by a resync, and the replica equal to the
/// authority at tick 25 — five quiet ticks after the last change.
///
/// The bound: a repair needs one surviving chunk per stream, so one resync
/// attempt fails with probability at most `1 - 0.8 * 0.8 = 0.36`. Stall detection
/// costs at most [`STALL_TICKS`] ticks before an attempt is retried, so `k`
/// attempts fit in `3 * k` ticks and fail with probability at most `0.36^k`: forty
/// attempts (120 ticks) leave less than `1e-17`, and the measured five ticks are
/// three attempts.
#[test]
fn hostile_link_converges_within_a_bounded_number_of_ticks() -> Result<(), TestFailure> {
    let mut driver = connected(ImpairmentProfile::HOSTILE)?;
    for tick in 1..=20u64 {
        advance(&mut driver, tick)?;
        driver.tick()?;
    }
    let mut converged_at = None;
    for step in 0..200u64 {
        driver.tick()?;
        if driver.converged() {
            converged_at = Some(20 + step + 1);
            break;
        }
    }
    let converged_at = converged_at.ok_or(TestFailure::Fixture(
        "the session did not converge within two hundred ticks",
    ))?;
    let counters = driver.data_counters();
    assert_eq!(
        converged_at, 25,
        "measured convergence, see the doc comment"
    );
    assert_eq!(
        counters.offered(),
        36,
        "one chunk per tick per changed stream"
    );
    assert_eq!(counters.dropped(), 7, "seven of thirty-six offers are lost");
    assert_eq!(counters.duplicated(), 2);
    assert_eq!(counters.reordered(), 8);
    assert_eq!(counters.delivered(), 31);
    assert_eq!(
        driver.resync_count(),
        10,
        "nine lost generations are repaired"
    );
    assert_replicated(&driver, 20)?;
    assert!(counters.dropped() > 0, "the hostile link must drop chunks");
    assert!(counters.duplicated() > 0, "the hostile link must duplicate");
    assert!(counters.reordered() > 0, "the hostile link must reorder");
    assert!(
        driver.resync_count() > 1,
        "a lost generation must be repaired by a resync"
    );
    assert!(driver.tick()?.converged(), "convergence is stable");
    Ok(())
}

/// The reconnect path must go through a base-zero snapshot with no version hole.
#[test]
fn reconnect_resumes_from_a_full_snapshot_without_a_version_hole() -> Result<(), TestFailure> {
    let mut driver = settled(ImpairmentProfile::LOSSLESS)?;
    for tick in 2..=5u64 {
        advance(&mut driver, tick)?;
        driver.tick()?;
    }
    let before = driver.client().scene().clone();
    let residency_before = driver.client().residency().clone();
    let version_before = driver.client().scene_version();
    assert!(driver.converged());

    driver.disconnect(CLIENT)?;
    assert!(!driver.converged(), "an offline session is not converged");
    assert!(matches!(
        driver.tick()?,
        report if report.outcome() == TickOutcome::Offline
    ));

    advance(&mut driver, 20)?;
    driver.reconnect(CLIENT, observer()?)?;
    assert_eq!(
        driver.client().scene(),
        &before,
        "the replica keeps its last state until the snapshot lands"
    );
    assert_eq!(driver.client().residency(), &residency_before);

    let report = driver.tick()?;
    assert_eq!(
        report.outcome(),
        TickOutcome::Resynced,
        "the first tick after a reconnect must answer the resync requirement"
    );
    assert_replicated(&driver, 20)?;
    assert!(
        driver.client().scene_version() > version_before,
        "the replica advanced past its pre-disconnect generation"
    );

    let transitions = driver.client().scene_transitions();
    assert!(transitions.len() >= 2);
    assert!(
        transitions[transitions.len() - 1].is_full_snapshot(),
        "the reconnect is repaired by a base-zero snapshot"
    );
    for window in transitions.windows(2) {
        let (previous, next) = (&window[0], &window[1]);
        assert!(
            next.base() == previous.target() || next.base() == 0,
            "generations form a chain: {} -> {} then {} -> {}",
            previous.base(),
            previous.target(),
            next.base(),
            next.target()
        );
    }
    for transition in transitions {
        assert!(
            transition.target() > transition.base(),
            "a transition always moves forward"
        );
    }
    assert_eq!(
        transitions[transitions.len() - 1].target(),
        driver.client().scene_version()
    );
    assert!(driver.resync_count() >= 2, "initial snapshot and reconnect");
    assert_eq!(driver.reconnect_count(), 1);
    Ok(())
}

/// A rejected connection must leave the session untouched.
#[test]
fn connection_budget_minus_one_is_rejected() -> Result<(), TestFailure> {
    let tightened = DriverBudget::DEFAULT.with_replication(ReplicationBudget::new(
        2,
        ReplicationBudget::DEFAULT.max_interest(),
        ReplicationBudget::DEFAULT.max_tick_bytes(),
        ReplicationBudget::DEFAULT.max_pending(),
    ));
    let mut driver = SessionDriver::new(SEED, tightened, ImpairmentProfile::LOSSLESS)?;
    driver.connect(CLIENT, observer()?)?;
    driver.register_observer(SPECTATOR, observer()?)?;
    let (scene_state, residency_state, subjects) = world(1)?;
    driver.set_authority(scene_state, residency_state);
    driver.set_subjects(subjects);
    driver.tick()?;
    let published = driver.connection().map(|c| c.published());
    let scene_before = driver.client().scene().clone();

    let rejected = driver.register_observer(SessionId(0xDEAD), observer()?);
    match rejected {
        Err(DriverError::Budget {
            kind: DriverBudgetKind::Connections,
            limit,
            requested,
        }) => {
            assert_eq!(limit, 2);
            assert_eq!(requested, 3);
        }
        other => {
            return Err(TestFailure::Fixture(match other {
                Ok(()) => "a full hub must reject another connection",
                Err(_) => "unexpected driver error variant",
            }));
        }
    }
    assert_eq!(
        driver.connection_count(),
        2,
        "the hub keeps its connections"
    );
    assert_eq!(driver.connection().map(|c| c.published()), published);
    assert_eq!(driver.client().scene(), &scene_before);
    Ok(())
}

/// A tick byte budget below one mandatory op must be rejected.
#[test]
fn tick_byte_budget_below_one_op_is_rejected() -> Result<(), TestFailure> {
    let trimmed = DriverBudget::DEFAULT.with_replication(ReplicationBudget::new(
        ReplicationBudget::DEFAULT.max_connections(),
        ReplicationBudget::DEFAULT.max_interest(),
        MIN_TICK_BYTES,
        ReplicationBudget::DEFAULT.max_pending(),
    ));
    let mut driver = settled(ImpairmentProfile::LOSSLESS)?;
    let published = driver.connection().map(|c| c.published());
    let scene_before = driver.client().scene().clone();
    let residency_before = driver.client().residency().clone();
    driver.set_budget(trimmed)?;
    advance(&mut driver, 30)?;

    match driver.tick() {
        Err(DriverError::Budget {
            kind: DriverBudgetKind::TickBytes,
            limit,
            requested,
        }) => {
            assert_eq!(limit, MIN_TICK_BYTES);
            assert!(
                requested > MIN_TICK_BYTES,
                "the rejected op costs {requested} bytes"
            );
        }
        other => {
            return Err(TestFailure::Fixture(match other {
                Ok(report) => match report.outcome() {
                    TickOutcome::Planned => "a tick at the minimum byte budget must be rejected",
                    _ => "the tick must plan and then be rejected",
                },
                Err(_) => "unexpected driver error variant",
            }));
        }
    }
    assert_eq!(
        driver.connection().map(|c| c.published()),
        published,
        "a rejected tick must not advance the published generation"
    );
    assert_eq!(driver.client().scene(), &scene_before);
    assert_eq!(driver.client().residency(), &residency_before);
    Ok(())
}

/// An in-flight cap below the frames of one tick must be rejected.
#[test]
fn in_flight_budget_minus_one_is_rejected() -> Result<(), TestFailure> {
    let mut driver = settled(ImpairmentProfile::LOSSLESS)?;
    let published = driver.connection().map(|c| c.published());
    let scene_before = driver.client().scene().clone();
    let offered = driver.data_counters().offered();
    driver.set_budget(DriverBudget::DEFAULT.with_max_in_flight_chunks(1))?;
    advance(&mut driver, 31)?;

    match driver.tick() {
        Err(DriverError::Budget {
            kind: DriverBudgetKind::InFlightChunks,
            limit,
            requested,
        }) => {
            assert_eq!(limit, 1);
            assert_eq!(requested, 2, "one scene and one residency chunk");
        }
        other => {
            return Err(TestFailure::Fixture(match other {
                Ok(report) => match report.frames_sent() {
                    2 => "two frames must not fit a cap of one",
                    _ => "the tick must produce exactly two frames",
                },
                Err(_) => "unexpected driver error variant",
            }));
        }
    }
    assert_eq!(driver.connection().map(|c| c.published()), published);
    assert_eq!(driver.client().scene(), &scene_before);
    assert_eq!(driver.data_counters().offered(), offered);
    Ok(())
}

/// A pending cap below one chunk must be rejected before the state machine runs.
#[test]
fn pending_budget_minus_one_is_rejected() -> Result<(), TestFailure> {
    let mut driver = connected(ImpairmentProfile::LOSSLESS)?;
    assert_eq!(driver.tick()?.outcome(), TickOutcome::Resynced);
    driver.set_budget(DriverBudget::DEFAULT.with_max_pending_chunks(0))?;
    advance(&mut driver, 2)?;
    let datagram = datagram_from_authority()?;
    let published = driver.connection().map(|c| c.published());
    let scene_before = driver.client().scene().clone();

    match driver.receive(&datagram) {
        Err(DriverError::Budget {
            kind: DriverBudgetKind::PendingChunks,
            limit,
            requested,
        }) => {
            assert_eq!(limit, 0);
            assert_eq!(requested, 1);
        }
        other => {
            return Err(TestFailure::Fixture(match other {
                Ok(report) => match report.outcome() {
                    ChunkOutcome::Pending => "a cap of zero must not hold a chunk",
                    _ => "unexpected receive outcome",
                },
                Err(_) => "unexpected driver error variant",
            }));
        }
    }
    assert_eq!(driver.client().pending_chunks(), 0);
    assert_eq!(driver.client().scene(), &scene_before);
    assert_eq!(driver.connection().map(|c| c.published()), published);
    Ok(())
}

/// Half a message must never be applied.
#[test]
fn half_a_message_is_never_applied() -> Result<(), TestFailure> {
    let mut driver = SessionDriver::new(SEED, DriverBudget::DEFAULT, ImpairmentProfile::LOSSLESS)?;
    let (scene_state, _, _) = world(6)?;
    let delta = SceneTreeDelta::between(
        &SceneTreeState::empty(SceneTreeVersion::EMPTY),
        &scene_state,
    )?;
    let body = delta.encode_body()?.len();
    let half = body / 2 + 1;
    let protocol = driver.budget().scene_protocol();
    let chunks = delta.encode_frames(&protocol, half)?;
    assert!(
        chunks.len() >= 2,
        "the fixture must split into at least two chunks, got {}",
        chunks.len()
    );

    let empty = driver.client().scene().clone();
    let first = tag(FRAME_TAG_SCENE_TREE, &chunks[0]);
    let report = driver.receive(&first)?;
    assert_eq!(
        report.outcome(),
        ChunkOutcome::Pending,
        "an incomplete message is not applied"
    );
    assert_eq!(
        driver.client().scene(),
        &empty,
        "the replica must not move on half a message"
    );
    assert_eq!(report.pending_chunks(), 1);
    assert_eq!(driver.client().scene_version(), 0);

    for chunk in &chunks[1..chunks.len() - 1] {
        let report = driver.receive(&tag(FRAME_TAG_SCENE_TREE, chunk))?;
        assert_eq!(report.outcome(), ChunkOutcome::Pending);
        assert_eq!(driver.client().scene(), &empty);
    }
    let last = tag(FRAME_TAG_SCENE_TREE, &chunks[chunks.len() - 1]);
    assert_eq!(driver.receive(&last)?.outcome(), ChunkOutcome::Applied);
    assert_eq!(
        driver.client().scene(),
        &scene_state,
        "the whole message applies the whole state"
    );
    assert_eq!(driver.client().pending_chunks(), 0);
    Ok(())
}

/// A duplicated chunk is absorbed instead of being applied twice.
#[test]
fn a_duplicated_chunk_is_absorbed() -> Result<(), TestFailure> {
    let mut driver = SessionDriver::new(SEED, DriverBudget::DEFAULT, ImpairmentProfile::LOSSLESS)?;
    let (scene_state, _, _) = world(4)?;
    let delta = SceneTreeDelta::between(
        &SceneTreeState::empty(SceneTreeVersion::EMPTY),
        &scene_state,
    )?;
    let body = delta.encode_body()?.len();
    let protocol = driver.budget().scene_protocol();
    let chunks = delta.encode_frames(&protocol, body / 2 + 1)?;
    assert!(chunks.len() >= 2);
    let first = tag(FRAME_TAG_SCENE_TREE, &chunks[0]);
    assert_eq!(driver.receive(&first)?.outcome(), ChunkOutcome::Pending);
    assert_eq!(
        driver.receive(&first)?.outcome(),
        ChunkOutcome::Duplicate,
        "the same bytes are absorbed"
    );
    assert_eq!(driver.client().pending_chunks(), 1);
    let version = driver.client().scene_version();
    assert_eq!(version, 0);
    Ok(())
}

/// The same seed must replay the same world byte for byte.
#[test]
fn same_seed_replays_the_session_byte_for_byte() -> Result<(), TestFailure> {
    let mut first = connected(ImpairmentProfile::HOSTILE)?;
    let mut second = connected(ImpairmentProfile::HOSTILE)?;
    for tick in 1..=24u64 {
        advance(&mut first, tick)?;
        advance(&mut second, tick)?;
        let left = first.tick()?;
        let right = second.tick()?;
        assert_eq!(left, right, "tick {tick} must agree field for field");
    }
    assert_eq!(
        first.transcript(),
        second.transcript(),
        "the transaction transcript must be identical"
    );
    assert_eq!(first.data_counters(), second.data_counters());
    assert_eq!(first.client().scene(), second.client().scene());
    assert_eq!(first.client().residency(), second.client().residency());
    assert!(!first.transcript().is_empty());
    Ok(())
}

/// Two seeds must produce two different injection sequences.
#[test]
fn different_seeds_inject_different_sequences() -> Result<(), TestFailure> {
    let budget = DriverBudget::DEFAULT;
    let mut first = SessionDriver::new(SEED, budget, ImpairmentProfile::HOSTILE)?;
    let mut second = SessionDriver::new(SEED + 1, budget, ImpairmentProfile::HOSTILE)?;
    for driver in [&mut first, &mut second] {
        driver.connect(CLIENT, observer()?)?;
    }
    for tick in 1..=24u64 {
        advance(&mut first, tick)?;
        advance(&mut second, tick)?;
        first.tick()?;
        second.tick()?;
    }
    assert_ne!(
        first.transcript(),
        second.transcript(),
        "two seeds must not replay the same session"
    );
    assert_ne!(
        first.data_counters(),
        second.data_counters(),
        "two seeds must not inject the same sequence"
    );
    assert!(
        first.data_counters().dropped() > 0 && second.data_counters().dropped() > 0,
        "both links must actually drop chunks"
    );
    Ok(())
}

/// A tick with no change reports that it sent nothing.
#[test]
fn a_quiet_tick_sends_nothing() -> Result<(), TestFailure> {
    let mut driver = settled(ImpairmentProfile::LOSSLESS)?;
    let report = driver.tick()?;
    assert_eq!(report.outcome(), TickOutcome::Idle);
    assert_eq!(report.frames_sent(), 0);
    assert_eq!(report.bytes_sent(), 0);
    assert!(report.converged());
    assert!(driver.converged());
    Ok(())
}

/// Tags one encoded chunk with its stream tag.
fn tag(stream: u8, chunk: &[u8]) -> Vec<u8> {
    let mut datagram = Vec::with_capacity(chunk.len() + 1);
    datagram.push(stream);
    datagram.extend_from_slice(chunk);
    datagram
}

/// Encodes the whole authoritative state of tick two as one tagged chunk.
fn datagram_from_authority() -> Result<Vec<u8>, TestFailure> {
    let (scene_state, _, _) = world(2)?;
    let delta = SceneTreeDelta::between(
        &SceneTreeState::empty(SceneTreeVersion::EMPTY),
        &scene_state,
    )?;
    let protocol = DriverBudget::DEFAULT.scene_protocol();
    let frames = delta.encode_frames(&protocol, protocol.max_message_bytes())?;
    let frame = frames.first().ok_or(TestFailure::Fixture(
        "a full snapshot must encode to at least one frame",
    ))?;
    Ok(tag(FRAME_TAG_SCENE_TREE, frame))
}
