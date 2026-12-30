//! The four fail-closed frame budgets of the world session.
//!
//! Each ceiling is exercised twice on the same demand: once with the ceiling
//! set exactly to the demand (accepted) and once one unit lower (refused). The
//! refusal must be attributed to the budget subsystem and must leave the
//! session untouched — no frame counted, no report appended, no cell published,
//! no handle retained — which is what "fail-closed" means here.

use alloc::vec;
use alloc::vec::Vec;

use prism_ecs::world::World;
use prism_world::SceneTreeLedger;
use prism_world_stream::SectorId;

use crate::session::SessionCellIo;
use crate::{
    SessionBudgetDenial, SessionBudgetKind, SessionBudgets, SessionDisposition, SessionError,
    SessionSubsystem, WorldSession,
};

use crate::session_fixture::{
    budgets, cluster, config, demand, empty_reader, far_observer, hlod_host_config, hlod_provider,
    hlod_tick, mount, reader, sector, Cells, MemoryIo, TestError as FixtureError, Trees,
};

/// Failure of a fixture or of an expectation that did not hold.
#[derive(Debug)]
enum TestError {
    /// A fixture refused the setup.
    Fixture(FixtureError),
    /// The session refused the step under test.
    Session(SessionError),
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
            Self::Unexpected => f.write_str("unexpected success"),
        }
    }
}

impl From<SessionError> for TestError {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

/// What one single-frame session attempt observed.
#[derive(Debug)]
struct Attempt {
    /// Outcome of the frame.
    outcome: Result<(), SessionError>,
    /// Frames the session counted.
    frames: u64,
    /// Reports the session appended.
    reports: usize,
    /// Cells the host holds after the attempt.
    live_cells: usize,
    /// Cells the host held before the frame.
    before_live: usize,
    /// Payload handles the backend still holds.
    retained: usize,
    /// HLOD levels the ledger still holds after the attempt.
    hlod_resident: usize,
    /// HLOD levels the ledger held before the frame.
    before_resident: usize,
    /// Cells the appended report claims it published.
    committed: Vec<SectorId>,
}

impl Attempt {
    /// The refusal the frame produced.
    fn error(&self) -> Result<&SessionError, TestError> {
        match &self.outcome {
            Ok(()) => Err(TestError::Unexpected),
            Err(error) => Ok(error),
        }
    }

    /// Asserts that the frame was accepted.
    fn accepted(&self) -> Result<(), TestError> {
        match &self.outcome {
            Ok(()) => Ok(()),
            Err(_) => Err(TestError::Unexpected),
        }
    }

    /// Asserts that a refused frame changed nothing at all.
    fn unchanged(&self) -> Result<(), TestError> {
        assert_eq!(self.frames, 0);
        assert_eq!(self.reports, 0);
        assert!(self.committed.is_empty());
        assert_eq!(self.live_cells, self.before_live);
        assert_eq!(self.hlod_resident, self.before_resident);
        assert_eq!(self.retained, 0);
        Ok(())
    }
}

/// Opens a session with `budgets` over two mounts, optionally with one HLOD
/// cluster, runs one frame over `demanded` and reports what it observed.
fn attempt(
    budgets: SessionBudgets,
    clusters: bool,
    demanded: &[i64],
) -> Result<Attempt, TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut cfg = config(vec![mount(1, 10), mount(2, 10)]).with_budgets(budgets);
    let provider = if clusters {
        cfg = cfg
            .with_clusters(vec![cluster()?])
            .with_hlod_tick(hlod_tick())
            .with_hlod_host(hlod_host_config());
        hlod_provider(reader())
    } else {
        hlod_provider(empty_reader())
    };
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        provider,
        cfg,
    )?;

    let before_live = session.driver().host().loaded_cell_count();
    let before_resident = session.hlod_host().ledger().resident_len();
    let outcome = session.tick(&demand(demanded), far_observer(), 7);
    let reports = session.drain_reports();
    let committed = match reports.first() {
        Some(frame) => frame.committed_cells.clone(),
        None => Vec::new(),
    };
    Ok(Attempt {
        outcome,
        frames: session.frames(),
        reports: reports.len(),
        live_cells: session.driver().host().loaded_cell_count(),
        before_live,
        retained: session.driver().io().retained_handles().len(),
        hlod_resident: session.hlod_host().ledger().resident_len(),
        before_resident,
        committed,
    })
}

/// The cell ceiling admits two demanded cells and refuses one less.
#[test]
fn cell_budget_is_exact_and_fails_closed() -> Result<(), TestError> {
    let allowed = attempt(budgets(2, u64::MAX, usize::MAX, usize::MAX), false, &[1, 2])?;
    allowed.accepted()?;
    assert_eq!(allowed.frames, 1);
    assert_eq!(allowed.reports, 1);
    assert_eq!(allowed.committed, vec![sector(1), sector(2)]);

    let denied = attempt(budgets(1, u64::MAX, usize::MAX, usize::MAX), false, &[1, 2])?;
    let error = denied.error()?;
    assert_eq!(error.subsystem(), SessionSubsystem::Budget);
    assert_eq!(error.disposition(), SessionDisposition::Continue);
    assert_eq!(
        *error,
        SessionError::Budget(SessionBudgetDenial {
            kind: SessionBudgetKind::Cells,
            limit: 1,
            requested: 2,
        })
    );
    denied.unchanged()
}

/// The byte ceiling admits the declared bytes of the demand and refuses one
/// byte less.
#[test]
fn byte_budget_is_exact_and_fails_closed() -> Result<(), TestError> {
    let allowed = attempt(
        budgets(usize::MAX, 20, usize::MAX, usize::MAX),
        false,
        &[1, 2],
    )?;
    allowed.accepted()?;
    assert_eq!(allowed.committed, vec![sector(1), sector(2)]);

    let denied = attempt(
        budgets(usize::MAX, 19, usize::MAX, usize::MAX),
        false,
        &[1, 2],
    )?;
    let error = denied.error()?;
    assert_eq!(
        *error,
        SessionError::Budget(SessionBudgetDenial {
            kind: SessionBudgetKind::Bytes,
            limit: 19,
            requested: 20,
        })
    );
    assert_eq!(error.disposition(), SessionDisposition::Continue);
    denied.unchanged()
}

/// The HLOD request ceiling admits the one configured cluster and refuses a
/// frame that would plan for zero.
#[test]
fn hlod_request_budget_is_exact_and_fails_closed() -> Result<(), TestError> {
    let allowed = attempt(budgets(usize::MAX, u64::MAX, 1, usize::MAX), true, &[1])?;
    allowed.accepted()?;
    assert_eq!(allowed.frames, 1);

    let denied = attempt(budgets(usize::MAX, u64::MAX, 0, usize::MAX), true, &[1])?;
    let error = denied.error()?;
    assert_eq!(
        *error,
        SessionError::Budget(SessionBudgetDenial {
            kind: SessionBudgetKind::HlodRequests,
            limit: 0,
            requested: 1,
        })
    );
    assert_eq!(error.subsystem(), SessionSubsystem::Budget);
    denied.unchanged()
}

/// The handle ceiling admits the two mounted cells and refuses one less.
#[test]
fn handle_budget_is_exact_and_fails_closed() -> Result<(), TestError> {
    let allowed = attempt(budgets(usize::MAX, u64::MAX, usize::MAX, 2), false, &[1])?;
    allowed.accepted()?;
    assert_eq!(allowed.committed, vec![sector(1)]);

    let denied = attempt(budgets(usize::MAX, u64::MAX, usize::MAX, 1), false, &[1])?;
    let error = denied.error()?;
    assert_eq!(
        *error,
        SessionError::Budget(SessionBudgetDenial {
            kind: SessionBudgetKind::Handles,
            limit: 1,
            requested: 2,
        })
    );
    assert_eq!(error.disposition(), SessionDisposition::Continue);
    denied.unchanged()
}

/// A refused frame is continuable: the same session accepts the next, smaller
/// demand and publishes it.
#[test]
fn a_denied_frame_can_be_retried_with_a_smaller_demand() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 5), mount(2, 5)]).with_budgets(budgets(
        1,
        u64::MAX,
        usize::MAX,
        usize::MAX,
    ));
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    )?;

    match session.tick(&demand(&[1, 2]), far_observer(), 3) {
        Ok(()) => return Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Budget);
            assert_eq!(error.disposition(), SessionDisposition::Continue);
        }
    }
    assert_eq!(session.frames(), 0);
    assert!(session.reports().is_empty());

    // The clock did not advance either, so the retry may reuse the timestamp.
    session.tick(&demand(&[1]), far_observer(), 3)?;
    let reports = session.drain_reports();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].tick, 1);
    assert_eq!(reports[0].committed_cells, vec![sector(1)]);
    assert_eq!(session.frames(), 1);
    Ok(())
}
