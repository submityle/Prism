//! Lifecycle of the composed world session: `open`, three frames, `drain_reports`
//! and `close`.
//!
//! The engine contract these tests observe is the driver's: it streams
//! *refreshes* of live cells, while the first load of a cell stays with
//! `SceneHost::load_cell`. A session therefore installs its mount set at `open`
//! and every frame re-publishes the demanded cells through the unified
//! transaction. "The report agrees with the host" is asserted on both halves:
//! the cell count after `open`, and the instance generation each committed cell
//! received during a frame.

use alloc::vec;
use alloc::vec::Vec;

use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_scene::LocalEntityId;
use prism_world::SceneTreeLedger;

use crate::{
    SessionCloseReport, SessionDisposition, SessionError, SessionFrameReport, SessionSubsystem,
    WorldSession,
};

use crate::session_fixture::{
    cluster, config, demand, empty_reader, far_observer, hlod_host_config, hlod_provider,
    hlod_tick, mount, reader, sector, Cells, MemoryIo, TestError as FixtureError, Trees, PAYLOAD,
};

/// Failure of a fixture or of an expectation that did not hold.
#[derive(Debug)]
enum TestError {
    /// A fixture refused the setup.
    Fixture(FixtureError),
    /// The session refused the step under test.
    Session(SessionError),
    /// An entity or report the test expected was missing.
    Missing,
    /// A step that had to fail succeeded.
    Unexpected,
}

impl From<FixtureError> for TestError {
    fn from(error: FixtureError) -> Self {
        Self::Fixture(error)
    }
}

impl core::fmt::Display for TestError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Fixture(error) => write!(f, "fixture: {error:?}"),
            Self::Session(error) => write!(f, "session: {error}"),
            Self::Missing => f.write_str("missing expectation"),
            Self::Unexpected => f.write_str("unexpected success"),
        }
    }
}

impl From<SessionError> for TestError {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

/// The instance root entity of `sector` in the session's host.
fn root_of<'world, 'state>(
    session: &WorldSession<
        'world,
        'state,
        Cells,
        MemoryIo,
        Trees,
        crate::HlodResidencyProvider<crate::HlodMemoryProxyReader>,
    >,
    sector: prism_world_stream::SectorId,
) -> Result<Entity, TestError> {
    session
        .driver()
        .host()
        .loaded_cell(sector)
        .and_then(|spawn| spawn.resolve(LocalEntityId::new(0)))
        .ok_or(TestError::Missing)
}

/// Three mounts are installed by `open`, every frame republishes exactly what
/// it demanded, and `close` empties the host again.
#[test]
fn open_three_frames_close_leaves_the_host_empty() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 6), mount(2, 6), mount(3, 6)]);
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    )?;

    // ① `open` really installed the mount set: the report and the host agree.
    assert_eq!(session.open_report().mounted_cells, 3);
    assert_eq!(session.open_report().baseline_cells, 0);
    assert_eq!(session.driver().host().loaded_cell_count(), 3);
    assert_eq!(session.open_report().hlod_clusters, 0);
    assert_eq!(session.mounted_sectors().count(), 3);

    let root_one = root_of(&session, sector(1))?;
    let root_three = root_of(&session, sector(3))?;

    // ② Frame one republishes two of the three cells.
    session.tick(&demand(&[1, 2]), far_observer(), 10)?;
    let first = session.drain_reports();
    assert_eq!(first.len(), 1);
    let frame: &SessionFrameReport = &first[0];
    assert_eq!(frame.tick, 1);
    assert_eq!(frame.now_nanos, 10);
    assert_eq!(frame.demanded_cells, 2);
    assert_eq!(frame.bytes_declared, 12);
    assert_eq!(frame.committed_cells, vec![sector(1), sector(2)]);
    assert_eq!(frame.live_cells, 3);
    assert_eq!(frame.mounted_cells, 3);
    assert_eq!(frame.payload_bytes(), 2 * PAYLOAD as u64);
    assert!(frame.made_progress());
    assert!(frame.deferrals.is_empty(), "{:?}", frame.deferrals);
    assert!(frame.hlod.is_some());

    // The IO half of the report is the backend's own accounting.
    let io = frame.io.ok_or(TestError::Missing)?;
    assert!(io.is_balanced(), "{io:?}");
    assert_eq!(io.submitted, 2);
    assert_eq!(io.completed, 2);
    assert_eq!(io.payloads_released, 2);
    assert_eq!(io.retained, 0);

    // The side effect the report claims: the two committed cells got a new
    // instance, the cell the frame did not commit did not.
    assert_ne!(root_of(&session, sector(1))?, root_one);
    assert_eq!(root_of(&session, sector(3))?, root_three);

    // ③ Frame two republishes all three, frame three only the second.
    session.tick(&demand(&[1, 2, 3]), far_observer(), 11)?;
    session.tick(&demand(&[2]), far_observer(), 12)?;
    let rest = session.drain_reports();
    assert_eq!(rest.len(), 2);
    assert_eq!(rest[0].tick, 2);
    assert_eq!(
        rest[0].committed_cells,
        vec![sector(1), sector(2), sector(3)]
    );
    assert_eq!(rest[1].tick, 3);
    assert_eq!(rest[1].committed_cells, vec![sector(2)]);
    assert_eq!(rest[1].now_nanos, 12);
    assert_eq!(session.frames(), 3);

    // ④ Closing releases the whole mount set and proves it.
    let close: SessionCloseReport = session.close()?;
    assert_eq!(close.frames, 3);
    assert_eq!(close.mounted_cells, 3);
    assert_eq!(close.cells_unloaded, 3);
    assert_eq!(close.cells_already_absent, 0);
    assert_eq!(close.live_cells, 0);
    assert_eq!(close.hlod_levels_resident, 0);
    assert_eq!(close.io_handles_retained, 0);
    assert_eq!(close.io_tokens_pending, 0);
    assert!(close.is_clean(), "{close:?}");
    assert!(session.is_closed());
    assert_eq!(session.driver().host().loaded_cell_count(), 0);
    Ok(())
}

/// A second `close` is idempotent and returns the first report unchanged; the
/// frozen session refuses further frames instead of touching anything.
#[test]
fn close_is_idempotent_and_freezes_the_session() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4), mount(2, 4)]);
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    )?;
    session.tick(&demand(&[1]), far_observer(), 1)?;
    let reports = session.drain_reports();
    assert_eq!(reports.len(), 1);

    let first = session.close()?;
    let second = session.close()?;
    assert_eq!(first, second);
    assert_eq!(session.close_report(), Some(first));
    assert_eq!(first.cells_unloaded, 2);
    assert_eq!(first.cells_already_absent, 0);

    match session.tick(&demand(&[1]), far_observer(), 2) {
        Ok(()) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error, SessionError::Closed);
            assert_eq!(error.subsystem(), SessionSubsystem::Session);
            assert_eq!(error.disposition(), SessionDisposition::Continue);
            // The rejected frame left the report chain and the host untouched.
            assert!(session.reports().is_empty());
            assert_eq!(session.frames(), 1);
            assert_eq!(session.driver().host().loaded_cell_count(), 0);
            Ok(())
        }
    }
}

/// One deterministic script over a session with an HLOD cluster.
fn run_script() -> Result<(Vec<SessionFrameReport>, SessionCloseReport), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 6), mount(2, 6)])
        .with_clusters(vec![cluster()?])
        .with_hlod_tick(hlod_tick())
        .with_hlod_host(hlod_host_config());
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(reader()),
        cfg,
    )?;

    session.tick(&demand(&[1, 2]), far_observer(), 0)?;
    session.tick(&demand(&[1]), far_observer(), 5)?;
    session.tick(&demand(&[1, 2]), far_observer(), 9)?;
    let reports = session.drain_reports();
    let close = session.close()?;
    Ok((reports, close))
}

/// The same script produces a field-for-field identical report chain, and the
/// chain really did carry HLOD work instead of empty frames.
#[test]
fn two_runs_produce_the_same_report_chain() -> Result<(), TestError> {
    let (first_reports, first_close) = run_script()?;
    let (second_reports, second_close) = run_script()?;

    assert_eq!(first_reports.len(), 3);
    assert_eq!(first_reports, second_reports);
    assert_eq!(first_close, second_close);

    let loaded: usize = first_reports
        .iter()
        .filter_map(|frame| frame.hlod.as_ref())
        .map(|hlod| hlod.loads.len())
        .sum();
    assert!(
        loaded > 0,
        "the HLOD half never loaded a level: {first_reports:?}"
    );
    // The base level seeded at open and the refined level the frames loaded are
    // both still resident, so close releases both.
    assert_eq!(first_close.hlod_levels_released, 2);
    assert_eq!(first_close.hlod_levels_resident, 0);
    Ok(())
}
