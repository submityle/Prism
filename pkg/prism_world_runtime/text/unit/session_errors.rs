//! Error attribution of the composed world session.
//!
//! Each test injects one failure into one subsystem and asserts the session
//! reports *that* subsystem — a typed fault plus the step it happened in — and
//! says whether the session may continue. A failure that the driver absorbs
//! into its own deferral accounting (an IO read the backend refused) must stay a
//! deferral in the frame report instead of becoming a session error.

use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_asset_container::{ContainerReader, ContainerWriter, ManifestMetadata, OverlaySet};
use prism_ecs::world::World;
use prism_scene::{
    encode_template, ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId,
    InstantiationPlan, LocalEntityId, ResidencyPlan, SceneTemplate, SCENE_TEMPLATE_KIND,
    SCENE_TEMPLATE_SCHEMA,
};
use prism_world::SceneTreeLedger;

use crate::session::SessionCellIo;
use crate::{
    SessionDisposition, SessionError, SessionHlodFault, SessionHostFault, SessionHostFrontier,
    SessionSubsystem, SessionTemplateCause, SessionTemplates, WorldSession,
};

use crate::session_fixture::{
    cluster, config, demand, empty_reader, far_observer, hlod_host_config, hlod_provider,
    hlod_tick, host_cells, mount, partial_reader, reader, sector, Cells, MemoryIo,
    TestError as FixtureError, Trees,
};

/// Failure of a fixture or of an expectation that did not hold.
#[derive(Debug)]
enum TestError {
    /// A fixture refused the setup.
    Fixture(FixtureError),
    /// The session refused the step under test.
    Session(SessionError),
    /// A payload, report or fixture the test expected was missing.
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

/// Component id carried by the fixture template column.
#[derive(Debug)]
struct BorrowMarker;

impl prism_ecs::component::Component for BorrowMarker {}

/// Bytes per fixture template row.
const ROW: usize = 8;

/// One fixture template row.
fn row(value: u32) -> [u8; ROW] {
    let mut bytes = [0u8; ROW];
    bytes[..4].copy_from_slice(&value.to_le_bytes());
    bytes
}

/// The fixture template's column blob.
fn column_blob() -> Vec<u8> {
    let mut blob = Vec::with_capacity(2 * ROW);
    blob.extend_from_slice(&row(11));
    blob.extend_from_slice(&row(22));
    blob
}

/// The fixture template's instantiation plan.
fn plan() -> InstantiationPlan {
    let component = ComponentTypeId::of::<BorrowMarker>();
    InstantiationPlan {
        entity_count: 2,
        groups: vec![ArchetypeGroup::new(
            ArchetypeSignature::new(vec![component]),
            vec![LocalEntityId::new(0), LocalEntityId::new(1)].into_boxed_slice(),
            vec![Column::new(component, column_blob())].into_boxed_slice(),
        )]
        .into_boxed_slice(),
        hierarchy: vec![(LocalEntityId::new(1), LocalEntityId::new(0))].into_boxed_slice(),
        entity_valued_fields: Vec::new().into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// A fixture template with `guid` and no dependencies.
fn sample(guid: StableGuid) -> SceneTemplate {
    SceneTemplate {
        guid,
        schema: SCENE_TEMPLATE_SCHEMA,
        plan: plan(),
        names: Default::default(),
        nested: Vec::new().into_boxed_slice(),
        deps: Vec::new().into_boxed_slice(),
        tiers: ResidencyPlan::new(),
    }
}

/// A session template source holding exactly one template, at `guid`.
fn templates(guid: StableGuid) -> Result<SessionTemplates, TestError> {
    let payload = encode_template(&sample(guid)).map_err(|_| TestError::Missing)?;
    let mut writer = ContainerWriter::new();
    writer.add(guid, payload).map_err(|_| TestError::Missing)?;
    let reader = ContainerReader::new(writer.finish().map_err(|_| TestError::Missing)?)
        .map_err(|_| TestError::Missing)?;
    let mut overlays = OverlaySet::new();
    overlays.mount("scene", 10, reader);
    let mut manifest = overlays
        .runtime_manifest()
        .map_err(|_| TestError::Missing)?;
    manifest
        .set_metadata(
            guid,
            ManifestMetadata {
                kind: SCENE_TEMPLATE_KIND,
                hard_dependencies: Vec::new(),
                schema: SCENE_TEMPLATE_SCHEMA,
                ..ManifestMetadata::default()
            },
        )
        .map_err(|_| TestError::Missing)?;
    Ok(SessionTemplates::new(manifest, overlays))
}

/// A read the backend refuses stays a deferral of the IO subsystem inside the
/// frame report; the frame itself succeeds and publishes the healthy cell.
#[test]
fn an_io_submit_failure_is_a_deferral_of_the_io_subsystem() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4), mount(2, 4)]);
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::rejecting(sector(2)),
        hlod_provider(empty_reader()),
        cfg,
    )?;

    session.tick(&demand(&[1, 2]), far_observer(), 1)?;
    let reports = session.drain_reports();
    assert_eq!(reports.len(), 1);
    let frame = &reports[0];
    assert_eq!(frame.committed_cells, vec![sector(1)]);
    assert_eq!(frame.deferrals.io, vec![sector(2)]);
    assert!(frame.deferrals.host.is_empty());
    assert!(frame.deferrals.budget.is_empty());
    assert_eq!(frame.stats.deferrals.len(), 1);
    assert_eq!(
        frame.stats.deferrals[0].cause,
        prism_world::StreamingDeferralCause::Provider
    );
    assert_eq!(session.driver().io().retained_handles().len(), 0);
    Ok(())
}

/// A cell provider that refuses the initial load is a host fault raised at
/// `open`, and the cells loaded before it are rolled back.
#[test]
fn a_provider_that_refuses_the_initial_load_is_a_host_fault_at_open() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4), mount(2, 4)]);
    let outcome = WorldSession::open(
        &mut world,
        Cells::failing(sector(2)),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    );
    match outcome {
        Ok(_) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Host);
            assert_eq!(error.disposition(), SessionDisposition::Abort);
            match &error {
                SessionError::Host {
                    frontier, fault, ..
                } => {
                    assert_eq!(*frontier, SessionHostFrontier::Open);
                    assert_eq!(*fault, SessionHostFault::Provider);
                }
                _ => return Err(TestError::Unexpected),
            }
            // The mount loaded before the failure was rolled back.
            assert_eq!(host_cells(&mut world), 0);
            Ok(())
        }
    }
}

/// A cell provider that refuses a reload is a host fault raised at `tick`; the
/// frame is still recorded, and the session stays usable.
#[test]
fn a_provider_that_refuses_a_reload_is_a_host_fault_at_tick() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4), mount(2, 4)]);
    let mut session = WorldSession::open(
        &mut world,
        Cells::failing_reload(sector(1)),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    )?;

    match session.tick(&demand(&[1]), far_observer(), 1) {
        Ok(()) => return Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Host);
            assert_eq!(error.disposition(), SessionDisposition::Continue);
            match &error {
                SessionError::Host {
                    frontier, fault, ..
                } => {
                    assert_eq!(*frontier, SessionHostFrontier::Tick);
                    assert_eq!(*fault, SessionHostFault::Provider);
                }
                _ => return Err(TestError::Unexpected),
            }
        }
    }
    // The failed frame is evidence, so it is in the chain, and the host kept
    // the cells: nothing of the transaction was published.
    assert_eq!(session.reports().len(), 1);
    assert_eq!(session.frames(), 1);
    assert!(session.reports()[0].committed_cells.is_empty());
    assert_eq!(session.driver().host().loaded_cell_count(), 2);
    // The deferred payload stays retained for the retry instead of being
    // released under a cell that never committed.
    assert!(!session.driver().io().retained_handles().is_empty());

    // A sector the provider can still reload is accepted afterwards.
    session.tick(&demand(&[2]), far_observer(), 2)?;
    let reports = session.drain_reports();
    assert_eq!(reports.len(), 2, "the failed frame stays in the chain");
    assert!(reports[0].committed_cells.is_empty());
    assert_eq!(reports[1].committed_cells, vec![sector(2)]);
    Ok(())
}

/// HLOD assets the proxy cannot deliver fail the base-level seed at `open`, and
/// the HLOD half is blamed — not the cell host.
#[test]
fn hlod_assets_unknown_to_the_proxy_are_a_hlod_fault_at_open() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4)])
        .with_clusters(vec![cluster()?])
        .with_hlod_tick(hlod_tick())
        .with_hlod_host(hlod_host_config());
    let outcome = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    );
    match outcome {
        Ok(_) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Hlod);
            assert_eq!(error.disposition(), SessionDisposition::Abort);
            match &error {
                SessionError::Hlod {
                    frontier, fault, ..
                } => {
                    assert_eq!(*frontier, SessionHostFrontier::Open);
                    assert_eq!(*fault, SessionHlodFault::Provider);
                }
                _ => return Err(TestError::Unexpected),
            }
            // The mount the session had already loaded was released again.
            assert_eq!(host_cells(&mut world), 0);
            Ok(())
        }
    }
}

/// An HLOD asset that is missing only at the level a frame asks for is a
/// recorded failure of the HLOD half of that frame, not a session error.
#[test]
fn an_hlod_asset_missing_at_a_frame_is_recorded_in_the_frame_report() -> Result<(), TestError> {
    // Level 1 is what the far observer asks for; this proxy only has level 0.
    let reader = partial_reader();
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4)])
        .with_clusters(vec![cluster()?])
        .with_hlod_tick(hlod_tick())
        .with_hlod_host(hlod_host_config());
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(reader),
        cfg,
    )?;

    session.tick(&demand(&[1]), far_observer(), 1)?;
    let reports = session.drain_reports();
    let hlod = reports[0].hlod.as_ref().ok_or(TestError::Missing)?;
    assert_eq!(hlod.loads.len(), 0, "the missing level cannot have loaded");
    assert!(
        !hlod.failures.is_empty(),
        "the missing level was never attempted: {reports:?}"
    );
    assert!(
        hlod.failures
            .iter()
            .all(|failure| failure.key == crate::HlodAssetKey::new(1, 1)
                && matches!(failure.error, crate::HlodProviderError::Read(_))),
        "the missing level is a provider read failure, not an empty frame"
    );
    // The frame itself still succeeded: a missing refined level keeps the base
    // level displayed, it does not take the session down.
    assert_eq!(reports[0].committed_cells, vec![sector(1)]);
    assert_eq!(session.hlod_host().ledger().display(1), Some(0));
    Ok(())
}

/// A mount whose template the container cannot deliver blames the template
/// bridge and leaves the world untouched.
#[test]
fn a_missing_mount_template_is_a_template_fault_at_open() -> Result<(), TestError> {
    let present = StableGuid::from_u128(0x5151);
    let absent = StableGuid::from_u128(0x9191);
    let source = templates(present)?;
    let cfg = config(vec![mount(1, 4).with_template(absent)]).with_templates(source);
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let outcome = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    );
    match outcome {
        Ok(_) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Template);
            assert_eq!(error.disposition(), SessionDisposition::Abort);
            match &error {
                SessionError::Template(fault) => {
                    assert_eq!(fault.guid, absent);
                    assert_eq!(fault.cause, SessionTemplateCause::Unresolved);
                    assert!(!fault.detail.is_empty());
                }
                _ => return Err(TestError::Unexpected),
            }
            assert_eq!(host_cells(&mut world), 0);
            Ok(())
        }
    }
}

/// A mount template the container does deliver is resolved at `open`, counted,
/// and the mount still streams afterwards.
#[test]
fn a_resolved_mount_template_is_counted_and_the_mount_still_streams() -> Result<(), TestError> {
    let present = StableGuid::from_u128(0x5151);
    let source = templates(present)?;
    let cfg = config(vec![mount(1, 4).with_template(present)]).with_templates(source);
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut session = WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        cfg,
    )?;
    assert_eq!(session.open_report().templates_resolved, 1);
    session.tick(&demand(&[1]), far_observer(), 1)?;
    let reports = session.drain_reports();
    assert_eq!(reports[0].committed_cells, vec![sector(1)]);
    Ok(())
}

/// Lifecycle misuse is a session error, never a subsystem error, and is always
/// continuable.
#[test]
fn lifecycle_misuse_is_a_continuable_session_error() -> Result<(), TestError> {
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

    // Unmounted demand.
    match session.tick(&demand(&[9]), far_observer(), 1) {
        Ok(()) => return Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error, SessionError::NotMounted { sector: sector(9) });
            assert_eq!(error.subsystem(), SessionSubsystem::Session);
            assert_eq!(error.disposition(), SessionDisposition::Continue);
        }
    }
    assert_eq!(session.frames(), 0);
    assert!(session.reports().is_empty());

    // Accepted frame, then a clock that goes backwards.
    session.tick(&demand(&[1]), far_observer(), 10)?;
    match session.tick(&demand(&[1]), far_observer(), 5) {
        Ok(()) => return Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(
                error,
                SessionError::ClockRegression {
                    previous: 10,
                    requested: 5,
                }
            );
            assert_eq!(error.disposition(), SessionDisposition::Continue);
        }
    }
    assert_eq!(session.frames(), 1);
    assert_eq!(session.reports().len(), 1);

    // A repeated mount is refused before anything is touched.
    let mut other_ledger = SceneTreeLedger::new();
    let duplicate = config(vec![mount(1, 4), mount(1, 8)]);
    match WorldSession::open(
        &mut world,
        Cells::new(),
        &mut other_ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(empty_reader()),
        duplicate,
    ) {
        Ok(_) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error, SessionError::DuplicateMount { sector: sector(1) });
            assert_eq!(error.subsystem(), SessionSubsystem::Session);
            assert_eq!(error.disposition(), SessionDisposition::Continue);
            Ok(())
        }
    }
}

/// A cluster configured while the HLOD section is disabled is refused at `open`
/// instead of silently never loading a level.
#[test]
fn clusters_with_a_disabled_hlod_section_are_refused_at_open() -> Result<(), TestError> {
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let cfg = config(vec![mount(1, 4)]).with_clusters(vec![cluster()?]);
    match WorldSession::open(
        &mut world,
        Cells::new(),
        &mut ledger,
        Trees,
        MemoryIo::new(),
        hlod_provider(reader()),
        cfg,
    ) {
        Ok(_) => Err(TestError::Unexpected),
        Err(error) => {
            assert_eq!(error.subsystem(), SessionSubsystem::Hlod);
            match &error {
                SessionError::Hlod { fault, .. } => {
                    assert_eq!(*fault, SessionHlodFault::Disabled);
                }
                _ => return Err(TestError::Unexpected),
            }
            assert_eq!(host_cells(&mut world), 0);
            Ok(())
        }
    }
}
