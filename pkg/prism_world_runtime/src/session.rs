//! Session-scoped composition of the streaming stack.
//!
//! A [`WorldSession`] binds the five pieces a streaming world needs into one
//! object with one lifecycle:
//!
//! 1. the cell provider behind [`SceneEcsHost`] (the scene/ECS half),
//! 2. the streaming cell IO provider (`I`),
//! 3. the streaming tick driver ([`StreamingTickDriver`]),
//! 4. HLOD proxy residency ([`HlodTickHost`]),
//! 5. the scene-template bridge ([`SessionTemplates`]), optional per mount.
//!
//! # Lifecycle
//!
//! ```text
//! open(config)  -> loads the initial mount set, resolves templates, seeds HLOD
//! tick(..)      -> one frame: budget check, cell + HLOD plan, host load, report
//! drain_reports -> takes the report chain accumulated so far
//! close()       -> unloads every mount, cancels IO, releases HLOD, asserts zero
//! ```
//!
//! `open` is all-or-nothing: a failure rolls back every cell it loaded, so a
//! session that was never returned leaves the world as it found it. `close` is
//! idempotent: the second call returns the same [`SessionCloseReport`] without
//! touching the world again.
//!
//! # Error attribution
//!
//! A session error never collapses the five subsystems into one message. Each
//! failure names the subsystem it came from ([`SessionSubsystem`]), the session
//! step it happened in ([`SessionHostFrontier`]), and a machine-checkable fault
//! ([`SessionHostFault`], [`SessionHlodFault`], [`SessionTemplateFault`],
//! [`SessionBudgetDenial`]) next to a rendered detail string.
//! [`SessionError::disposition`] then states what the failure means for the
//! session: [`SessionDisposition::Continue`] when the session state is untouched
//! and the caller may keep ticking, and [`SessionDisposition::Abort`] when the
//! session must not be used again.
//!
//! Cell IO failures are deliberately *not* session errors: a backend that
//! refuses a read is a normal streaming event, so the driver defers the sector
//! and the session files it under [`SessionDeferrals::io`] with the provider's
//! own reason. That keeps an IO failure from masquerading as a host, budget or
//! HLOD failure.
//!
//! # Determinism
//!
//! [`SessionFrameReport`] is plain data (`Eq`/`PartialEq`) derived only from the
//! frame inputs and the session state, so replaying the same demand script twice
//! produces two report chains that compare equal field by field.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::convert::Infallible;
use core::fmt;

use prism_ecs::world::World;
use prism_scene::{NestedSceneProvider, NestedSpawnLimits};
use prism_world::{
    HlodTickConfig, HlodTickInput, NoopPhysicsHook, ObserverPose, SceneEcsHost, SceneEcsHostError,
    SceneEcsProvider, SceneHost, SceneReloadError, SceneTreeLedger, StreamingCellHandle,
    StreamingCellIo, StreamingDeferralCause, StreamingSectorDeferral, StreamingTickConfig,
    StreamingTickDriver, StreamingTickReport, StreamingTickStats,
};
use prism_world_residency::{HlodStreamingCluster, HlodView};
use prism_world_stream::SectorId;

use crate::hlod_provider::{HlodProviderError, HlodProxyProvider, HlodResidencyError};
use crate::hlod_tick_host::{HlodHostConfig, HlodHostError, HlodHostFrame, HlodTickHost};
#[cfg(feature = "asset_container")]
use crate::streaming_io_adapter::AssetContainerStreamingIo;
use crate::streaming_io_adapter::{
    CellRequestSource, StreamingCellIoAdapter, StreamingCellIoStats,
};
use crate::CellIo;

#[cfg(feature = "scene_templates")]
use crate::scene_template_provider::{
    with_scene_template_body, SceneTemplateBodyError, SceneTemplateLoadError,
    SceneTemplateLoadStats, SceneTemplateRoute,
};
#[cfg(feature = "scene_templates")]
use prism_asset::StableGuid;
#[cfg(feature = "scene_templates")]
use prism_asset_container::{OverlaySet, RuntimeManifest};
#[cfg(feature = "scene_templates")]
use prism_scene::{SchemaMigrationRegistry, TemplateDecodeLimits};

/// Bounded payload a mounted scene template may decode to by default.
#[cfg(feature = "scene_templates")]
pub const DEFAULT_SESSION_TEMPLATE_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;

/// The cell IO surface a session needs on top of [`StreamingCellIo`].
///
/// [`StreamingCellIo`] is deliberately statistics-free: a bare provider only has
/// to move bytes. A session has to report what it released and to prove the
/// release, so it asks for the three optional views below. Every method has a
/// conservative default, so a minimal backend still composes; the backends that
/// do carry counters ([`StreamingCellIoAdapter`],
/// [`AssetContainerStreamingIo`]) override them.
pub trait SessionCellIo: StreamingCellIo {
    /// Provider counters, or `None` when this backend does not keep any.
    fn io_stats(&self) -> Option<StreamingCellIoStats> {
        None
    }

    /// Handles this backend still holds bytes for.
    fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        Vec::new()
    }

    /// Tokens of reads this backend still considers in flight.
    fn pending_tokens(&self) -> Vec<u64> {
        Vec::new()
    }

    /// Releases every retained handle, returning how many were released.
    fn release_all(&mut self) -> usize {
        let mut released = 0usize;
        for handle in self.retained_handles() {
            if self.release(handle) {
                released = released.saturating_add(1);
            }
        }
        released
    }

    /// Cancels every in-flight read, returning how many were cancelled.
    fn cancel_all(&mut self) -> usize {
        let mut cancelled = 0usize;
        for token in self.pending_tokens() {
            if self.cancel(token) {
                cancelled = cancelled.saturating_add(1);
            }
        }
        cancelled
    }
}

impl<I: CellIo, S: CellRequestSource> SessionCellIo for StreamingCellIoAdapter<I, S>
where
    I::Error: fmt::Debug,
{
    fn io_stats(&self) -> Option<StreamingCellIoStats> {
        Some(StreamingCellIoAdapter::stats(self))
    }

    fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        StreamingCellIoAdapter::retained_handles(self)
    }

    fn pending_tokens(&self) -> Vec<u64> {
        StreamingCellIoAdapter::pending_tokens(self)
    }
}

#[cfg(feature = "asset_container")]
impl<S: CellRequestSource> SessionCellIo for AssetContainerStreamingIo<S> {
    fn io_stats(&self) -> Option<StreamingCellIoStats> {
        Some(AssetContainerStreamingIo::stats(self))
    }

    fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        AssetContainerStreamingIo::retained_handles(self)
    }
}

/// Subsystem a [`SessionError`] is attributed to.
///
/// This is the "no kitchen-sink error" half of the session contract: a caller
/// can branch on the subsystem without parsing a message.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SessionSubsystem {
    /// The session itself: lifecycle misuse or a broken session invariant.
    Session,
    /// One of the four fail-closed frame budgets.
    Budget,
    /// The scene/ECS host: cell load, unload, or the unified transaction.
    Host,
    /// HLOD proxy residency: seeding, loading, or the display ledger.
    Hlod,
    /// The scene-template bridge.
    Template,
}

/// The session step a failure happened in.
///
/// Dispositions differ per step, so the step is part of the error rather than
/// something the caller has to remember.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SessionHostFrontier {
    /// `open`: the mount set is being built.
    Open,
    /// `tick`: one frame is being advanced.
    Tick,
    /// `close`: handles are being released.
    Close,
}

/// Whether the session may keep working after a failure.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SessionDisposition {
    /// Nothing changed: fix the input and tick again.
    Continue,
    /// The session is no longer safe to use; drop it and open a new one.
    Abort,
}

/// Machine-checkable cause of a host failure.
///
/// The variants mirror [`SceneEcsHostError`] instead of forwarding it, so a
/// session client does not have to depend on the host's error type and every
/// fault stays comparable (`Eq`) in tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionHostFault {
    /// The cell provider itself rejected the operation.
    Provider,
    /// A load would replace a cell that is already owned.
    AlreadyLoaded {
        /// Offending sector.
        sector: SectorId,
    },
    /// An unload or residency operation addressed a cell that is not loaded.
    NotLoaded {
        /// Offending sector.
        sector: SectorId,
    },
    /// The provider returned a spawn without a live scene anchor.
    NotAttached {
        /// Offending sector.
        sector: SectorId,
    },
    /// A batch reload listed one sector twice.
    DuplicateReload,
    /// A staged replacement was not a distinct anchored scene.
    InvalidReload {
        /// Offending sector.
        sector: SectorId,
    },
    /// A staged replacement aliased entities of the live scene.
    AliasedReload {
        /// Offending sector.
        sector: SectorId,
    },
    /// A residency binding could not be resolved after staging.
    UnavailableBinding {
        /// Cell whose binding was lost.
        sector: SectorId,
    },
    /// A residency operation had no stable scene binding.
    ResidencyNotBound,
    /// The persistence half of the host rejected the batch.
    Persistence,
    /// The nested-tree half of the unified transaction failed to stage.
    Tree,
    /// The tick stopped in a phase that records no host error of its own, which
    /// is what a rejecting post-commit physics hook looks like.
    Aborted,
}

/// Machine-checkable cause of an HLOD failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionHlodFault {
    /// The proxy source failed, or the asset could not be read.
    Provider,
    /// The configured asset is unknown to the proxy, so no level can load.
    UnknownAsset,
    /// A provider budget refused the load before touching state.
    Budget,
    /// The residency provider refused the reservation.
    ResidencyConflict,
    /// The tick section refused the plan.
    Section,
    /// The ledger was handed a handle that belongs to another asset.
    MismatchedHandle,
    /// The ledger refused to seed a level the section did not plan.
    RefusedSeed,
    /// The display ledger has a gap, so residency and display disagree.
    Residency,
    /// A cluster was configured while the HLOD tick section is disabled.
    Disabled,
}

/// Machine-checkable cause of a scene-template failure.
#[cfg(feature = "scene_templates")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionTemplateCause {
    /// The manifest has no route for the guid, or the mounted overlay misses it.
    Unresolved,
    /// The route exists but is not a compiled scene template.
    WrongKind,
    /// The payload exceeds the session's decode bound.
    TooLarge,
    /// The payload is not a valid template (or a known schema that migrates).
    Decode,
    /// The visitor rejected the delivered body.
    Apply,
}

/// A scene-template failure, tied to the mount that asked for it.
#[cfg(feature = "scene_templates")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionTemplateFault {
    /// Template identity the mount declared.
    pub guid: StableGuid,
    /// What went wrong.
    pub cause: SessionTemplateCause,
    /// Rendered detail of the underlying container or codec error.
    pub detail: String,
}

/// The four fail-closed frame budgets.
///
/// Every ceiling is checked *before* the frame touches the driver, the host or
/// the IO backend, so a denied frame leaves the session exactly as it was (see
/// [`SessionError::Budget`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionBudgets {
    /// Distinct cells one frame may demand.
    pub max_cells_per_frame: usize,
    /// Declared payload bytes one frame may demand.
    pub max_bytes_per_frame: u64,
    /// HLOD requests outstanding at frame start plus the clusters that may queue
    /// one this frame.
    pub max_hlod_requests: usize,
    /// Live handles after the frame: mounts, retained cell payloads and
    /// resident HLOD levels.
    pub max_handles: usize,
}

impl SessionBudgets {
    /// Budgets that never deny.
    pub const UNBOUNDED: Self = Self {
        max_cells_per_frame: usize::MAX,
        max_bytes_per_frame: u64::MAX,
        max_hlod_requests: usize::MAX,
        max_handles: usize::MAX,
    };

    /// Explicit ceilings.
    #[must_use]
    pub const fn new(
        max_cells_per_frame: usize,
        max_bytes_per_frame: u64,
        max_hlod_requests: usize,
        max_handles: usize,
    ) -> Self {
        Self {
            max_cells_per_frame,
            max_bytes_per_frame,
            max_hlod_requests,
            max_handles,
        }
    }

    /// Checks `demand` against every ceiling, first denial wins.
    ///
    /// The order (`cells`, `bytes`, `hlod_requests`, `handles`) is fixed so that
    /// a frame breaking two budgets always reports the same one.
    ///
    /// # Errors
    ///
    /// Returns the first [`SessionBudgetDenial`] the demand triggers.
    pub fn check(&self, demand: SessionBudgetDemand) -> Result<(), SessionBudgetDenial> {
        let checks = [
            (
                SessionBudgetKind::Cells,
                widen(self.max_cells_per_frame),
                widen(demand.cells),
            ),
            (
                SessionBudgetKind::Bytes,
                self.max_bytes_per_frame,
                demand.bytes,
            ),
            (
                SessionBudgetKind::HlodRequests,
                widen(self.max_hlod_requests),
                widen(demand.hlod_requests),
            ),
            (
                SessionBudgetKind::Handles,
                widen(self.max_handles),
                widen(demand.handles),
            ),
        ];
        for (kind, limit, requested) in checks {
            if requested > limit {
                return Err(SessionBudgetDenial {
                    kind,
                    limit,
                    requested,
                });
            }
        }
        Ok(())
    }
}

impl Default for SessionBudgets {
    fn default() -> Self {
        Self::UNBOUNDED
    }
}

/// Which ceiling a frame broke.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SessionBudgetKind {
    /// Cells per frame.
    Cells,
    /// Declared payload bytes per frame.
    Bytes,
    /// HLOD requests per frame.
    HlodRequests,
    /// Live handles.
    Handles,
}

/// One frame's demand, as checked against [`SessionBudgets`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionBudgetDemand {
    /// Distinct demanded cells.
    pub cells: usize,
    /// Declared payload bytes of those cells.
    pub bytes: u64,
    /// Outstanding HLOD requests plus the clusters that may queue one.
    pub hlod_requests: usize,
    /// Live handles the frame would run with.
    pub handles: usize,
}

/// A denied frame: `requested` exceeded `limit`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionBudgetDenial {
    /// Ceiling that was broken.
    pub kind: SessionBudgetKind,
    /// Configured ceiling.
    pub limit: u64,
    /// What the frame asked for.
    pub requested: u64,
}

/// One frame's deferrals, split by the subsystem that deferred the sector.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SessionDeferrals {
    /// The IO backend refused or failed the read.
    pub io: Vec<SectorId>,
    /// The unified host transaction failed; nothing of it was published.
    pub host: Vec<SectorId>,
    /// A budget (frame, lane share, shared pool) or a payload mismatch.
    pub budget: Vec<SectorId>,
}

impl SessionDeferrals {
    /// Buckets the driver's deferral records by subsystem.
    #[must_use]
    pub fn from_records(records: &[StreamingSectorDeferral]) -> Self {
        let mut buckets = Self::default();
        for record in records {
            let bucket = match record.cause {
                StreamingDeferralCause::Provider | StreamingDeferralCause::PayloadMismatch => {
                    &mut buckets.io
                }
                StreamingDeferralCause::Commit => &mut buckets.host,
                StreamingDeferralCause::LaneShare
                | StreamingDeferralCause::FrameBudget(_)
                | StreamingDeferralCause::SharedPool => &mut buckets.budget,
            };
            bucket.push(record.sector);
        }
        buckets
    }

    /// Returns `true` when no subsystem deferred anything.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.io.is_empty() && self.host.is_empty() && self.budget.is_empty()
    }
}

/// What one frame did, aggregated across every subsystem.
///
/// The report is the assertion surface: `committed_cells` is what the host
/// actually published, `live_cells` is what the host holds afterwards, and
/// `hlod` is what the HLOD host loaded and displayed, so a report cannot claim a
/// side effect the subsystems did not perform (`WorldSession::tick` verifies
/// exactly that before it returns).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionFrameReport {
    /// One-based frame index inside the session.
    pub tick: u64,
    /// Monotone frame time the caller supplied.
    pub now_nanos: u64,
    /// Distinct cells the frame demanded.
    pub demanded_cells: usize,
    /// Declared payload bytes of those cells.
    pub bytes_declared: u64,
    /// The driver's own per-tick counters and deferral records.
    pub stats: StreamingTickStats,
    /// The HLOD host's frame, or `None` when the frame failed before it ran.
    pub hlod: Option<HlodHostFrame>,
    /// Cell IO counters, when the backend reports them.
    pub io: Option<StreamingCellIoStats>,
    /// Cells the host published this frame, in driver order.
    pub committed_cells: Vec<SectorId>,
    /// Cells the host holds after the frame.
    pub live_cells: usize,
    /// Cells the session mounted for its whole lifetime.
    pub mounted_cells: usize,
    /// Deferrals, split by subsystem.
    pub deferrals: SessionDeferrals,
}

impl SessionFrameReport {
    /// Returns `true` when the frame committed a cell or loaded an HLOD level.
    #[must_use]
    pub fn made_progress(&self) -> bool {
        !self.committed_cells.is_empty()
            || self
                .hlod
                .as_ref()
                .is_some_and(|frame| !frame.loads.is_empty())
    }

    /// Total payload bytes that left the IO backend this frame.
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        widen(self.stats.payload_bytes)
    }
}

/// What `open` mounted, resolved and seeded.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionOpenReport {
    /// Cells loaded into the host.
    pub mounted_cells: usize,
    /// Cells the world already held before the session loaded anything.
    pub baseline_cells: usize,
    /// HLOD clusters the session tracks.
    pub hlod_clusters: usize,
    /// HLOD levels seeded resident before the first frame.
    pub hlod_seeded_levels: usize,
    /// Mounts whose scene template resolved through the container manifest.
    #[cfg(feature = "scene_templates")]
    pub templates_resolved: usize,
}

/// What `close` released, and the counts that prove nothing leaked.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionCloseReport {
    /// Frames the session ran.
    pub frames: u64,
    /// Mounts the session owned.
    pub mounted_cells: usize,
    /// Cells the world already held before the session loaded anything.
    pub baseline_cells: usize,
    /// Cells unloaded by this call.
    pub cells_unloaded: usize,
    /// Mounts whose cell was already gone.
    pub cells_already_absent: usize,
    /// Cell payload handles released.
    pub io_handles_released: usize,
    /// In-flight reads cancelled.
    pub io_tokens_cancelled: usize,
    /// HLOD levels that were resident before the release pass.
    pub hlod_levels_released: usize,
    /// Cell payload handles still retained afterwards (must be zero).
    pub io_handles_retained: usize,
    /// Reads still in flight afterwards (must be zero).
    pub io_tokens_pending: usize,
    /// HLOD levels still resident afterwards (must be zero).
    pub hlod_levels_resident: usize,
    /// Cells the host still holds afterwards (must be at most the baseline).
    pub live_cells: usize,
}

impl SessionCloseReport {
    /// Returns `true` when every subsystem reported a clean release.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.io_handles_retained == 0
            && self.io_tokens_pending == 0
            && self.hlod_levels_resident == 0
            && self.live_cells <= self.baseline_cells
    }
}

/// Handles a session failed to release, by subsystem.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionLeak {
    /// Cell payload handles still retained.
    pub io_handles_retained: usize,
    /// Reads still in flight.
    pub io_tokens_pending: usize,
    /// HLOD levels still resident.
    pub hlod_levels_resident: usize,
    /// Cells the host still holds beyond the pre-session baseline.
    pub live_cells: usize,
    /// Whether the backend's own counters reported an unbalanced ledger.
    pub io_unbalanced: bool,
}

impl SessionLeak {
    /// Returns `true` when at least one subsystem leaked.
    #[must_use]
    pub fn is_leak(&self) -> bool {
        self.io_handles_retained > 0
            || self.io_tokens_pending > 0
            || self.hlod_levels_resident > 0
            || self.live_cells > 0
            || self.io_unbalanced
    }
}

/// A session failure, attributed to one subsystem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionError {
    /// The session was already closed.
    Closed,
    /// `now_nanos` went backwards; frame time must be monotone.
    ClockRegression {
        /// Previously accepted frame time.
        previous: u64,
        /// Rejected frame time.
        requested: u64,
    },
    /// A fail-closed frame budget refused the frame before any state changed.
    Budget(SessionBudgetDenial),
    /// The configuration mounted the same sector twice.
    DuplicateMount {
        /// Repeated sector.
        sector: SectorId,
    },
    /// A demanded sector was never mounted.
    NotMounted {
        /// Unmounted sector.
        sector: SectorId,
    },
    /// The scene/ECS host failed.
    Host {
        /// Session step the failure happened in.
        frontier: SessionHostFrontier,
        /// Machine-checkable cause.
        fault: SessionHostFault,
        /// Rendered detail of the underlying host error.
        detail: String,
    },
    /// HLOD proxy residency failed.
    Hlod {
        /// Session step the failure happened in.
        frontier: SessionHostFrontier,
        /// Machine-checkable cause.
        fault: SessionHlodFault,
        /// Rendered detail of the underlying HLOD error.
        detail: String,
    },
    /// The scene-template bridge failed for one mount.
    #[cfg(feature = "scene_templates")]
    Template(SessionTemplateFault),
    /// The host does not hold a cell the frame's report claims it published.
    ReportMismatch {
        /// Sector the report and the host disagree about.
        sector: SectorId,
    },
    /// `close` found handles a subsystem failed to release.
    Leak(SessionLeak),
}

impl SessionError {
    /// Subsystem this failure is attributed to.
    #[must_use]
    pub const fn subsystem(&self) -> SessionSubsystem {
        match self {
            Self::Closed
            | Self::ClockRegression { .. }
            | Self::DuplicateMount { .. }
            | Self::NotMounted { .. }
            | Self::ReportMismatch { .. }
            | Self::Leak(_) => SessionSubsystem::Session,
            Self::Budget(_) => SessionSubsystem::Budget,
            Self::Host { .. } => SessionSubsystem::Host,
            Self::Hlod { .. } => SessionSubsystem::Hlod,
            #[cfg(feature = "scene_templates")]
            Self::Template(_) => SessionSubsystem::Template,
        }
    }

    /// Whether the caller may keep using the session after this failure.
    ///
    /// A closed session, a refused frame, a clock regression, an unmounted
    /// demand and a failed per-frame transaction all leave the session state
    /// untouched, so they are continuable. Everything else (a failed `open`, a
    /// broken HLOD display ledger, a report that does not match the host, or a
    /// leak) means the session must not be used again.
    #[must_use]
    pub const fn disposition(&self) -> SessionDisposition {
        match self {
            Self::Closed
            | Self::ClockRegression { .. }
            | Self::Budget(_)
            | Self::DuplicateMount { .. }
            | Self::NotMounted { .. } => SessionDisposition::Continue,
            Self::Host {
                frontier: SessionHostFrontier::Tick,
                ..
            } => SessionDisposition::Continue,
            Self::Host { .. } => SessionDisposition::Abort,
            Self::Hlod { .. } => SessionDisposition::Abort,
            #[cfg(feature = "scene_templates")]
            Self::Template(_) => SessionDisposition::Abort,
            Self::ReportMismatch { .. } | Self::Leak(_) => SessionDisposition::Abort,
        }
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => write!(formatter, "world session is already closed"),
            Self::ClockRegression {
                previous,
                requested,
            } => {
                write!(
                    formatter,
                    "frame time went backwards: {requested} < {previous}"
                )
            }
            Self::Budget(denial) => write!(
                formatter,
                "session budget {:?} denied the frame: requested {}, limit {}",
                denial.kind, denial.requested, denial.limit
            ),
            Self::DuplicateMount { sector } => {
                write!(formatter, "sector {sector:?} is mounted twice")
            }
            Self::NotMounted { sector } => write!(formatter, "sector {sector:?} is not mounted"),
            Self::Host {
                frontier,
                fault,
                detail,
            } => write!(
                formatter,
                "host subsystem failed during {frontier:?} ({fault:?}): {detail}"
            ),
            Self::Hlod {
                frontier,
                fault,
                detail,
            } => write!(
                formatter,
                "HLOD subsystem failed during {frontier:?} ({fault:?}): {detail}"
            ),
            #[cfg(feature = "scene_templates")]
            Self::Template(fault) => write!(
                formatter,
                "scene template {} failed ({:?}): {}",
                fault.guid, fault.cause, fault.detail
            ),
            Self::ReportMismatch { sector } => write!(
                formatter,
                "the frame report claims cell {sector:?} but the host does not hold it"
            ),
            Self::Leak(leak) => write!(
                formatter,
                "close leaked handles: {} cell payloads, {} reads, {} HLOD levels, {} cells",
                leak.io_handles_retained,
                leak.io_tokens_pending,
                leak.hlod_levels_resident,
                leak.live_cells
            ),
        }
    }
}

impl core::error::Error for SessionError {}

/// One cell the session mounts for its whole lifetime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionMount {
    sector: SectorId,
    io_bytes: u64,
    #[cfg(feature = "scene_templates")]
    template: Option<StableGuid>,
}

impl SessionMount {
    /// Mounts `sector`, declaring the payload bytes one read of it costs.
    ///
    /// The declaration is what the per-frame byte budget is checked against, so
    /// it has to be the manifest's `io_bytes`, not a guess.
    #[must_use]
    pub const fn new(sector: SectorId, io_bytes: u64) -> Self {
        Self {
            sector,
            io_bytes,
            #[cfg(feature = "scene_templates")]
            template: None,
        }
    }

    /// Declares the scene template this mount publishes.
    ///
    /// The template is resolved through the container manifest during `open`, so
    /// a missing or broken template fails the session instead of a frame.
    #[cfg(feature = "scene_templates")]
    #[must_use]
    pub const fn with_template(mut self, guid: StableGuid) -> Self {
        self.template = Some(guid);
        self
    }

    /// Mounted sector.
    #[must_use]
    pub const fn sector(&self) -> SectorId {
        self.sector
    }

    /// Declared payload bytes of one read of this mount.
    #[must_use]
    pub const fn io_bytes(&self) -> u64 {
        self.io_bytes
    }

    /// Declared scene template, when the mount has one.
    #[cfg(feature = "scene_templates")]
    #[must_use]
    pub const fn template(&self) -> Option<StableGuid> {
        self.template
    }
}

/// Template facts a mount resolved to during `open`.
#[cfg(feature = "scene_templates")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionTemplateFacts {
    /// Content schema of the delivered body.
    pub schema: u32,
    /// Base-segment entities the body instantiates.
    pub entities: u32,
    /// Column payload bytes the body carries.
    pub column_bytes: usize,
}

/// Everything `open` needs.
#[derive(Debug)]
pub struct SessionConfig {
    /// Cells mounted for the session's lifetime.
    pub mounts: Vec<SessionMount>,
    /// Driver configuration: observer seed, demand rules, frame budget.
    pub streaming: StreamingTickConfig,
    /// HLOD tick section configuration; disabled by default.
    pub hlod_tick: HlodTickConfig,
    /// HLOD host retry policy.
    pub hlod_host: HlodHostConfig,
    /// The four fail-closed frame budgets.
    pub budgets: SessionBudgets,
    /// HLOD clusters the session selects over.
    pub clusters: Vec<HlodStreamingCluster>,
    /// Container manifest and overlays the mount templates resolve through.
    #[cfg(feature = "scene_templates")]
    pub templates: Option<SessionTemplates>,
}

impl SessionConfig {
    /// Mounts `mounts` with `streaming` driver configuration.
    #[must_use]
    pub fn new(mounts: Vec<SessionMount>, streaming: StreamingTickConfig) -> Self {
        Self {
            mounts,
            streaming,
            hlod_tick: HlodTickConfig::DISABLED,
            hlod_host: HlodHostConfig::new(0, 0, true),
            budgets: SessionBudgets::UNBOUNDED,
            clusters: Vec::new(),
            #[cfg(feature = "scene_templates")]
            templates: None,
        }
    }

    /// Adds the HLOD clusters the session selects over.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Vec<HlodStreamingCluster>) -> Self {
        self.clusters = clusters;
        self
    }

    /// Enables the HLOD half of the tick with `config`.
    #[must_use]
    pub fn with_hlod_tick(mut self, config: HlodTickConfig) -> Self {
        self.hlod_tick = config;
        self
    }

    /// Sets the HLOD host retry policy.
    #[must_use]
    pub fn with_hlod_host(mut self, config: HlodHostConfig) -> Self {
        self.hlod_host = config;
        self
    }

    /// Sets the four frame budgets.
    #[must_use]
    pub fn with_budgets(mut self, budgets: SessionBudgets) -> Self {
        self.budgets = budgets;
        self
    }

    /// Sets the container manifest and overlays mount templates resolve through.
    #[cfg(feature = "scene_templates")]
    #[must_use]
    pub fn with_templates(mut self, templates: SessionTemplates) -> Self {
        self.templates = Some(templates);
        self
    }
}

/// Container-side template source of a session.
///
/// Holds the manifest, the overlays it was built from, the migration registry
/// and the load counters, so every mount resolves through one container view
/// with one set of decode bounds.
#[cfg(feature = "scene_templates")]
pub struct SessionTemplates {
    manifest: RuntimeManifest,
    overlays: OverlaySet,
    migrations: SchemaMigrationRegistry,
    stats: SceneTemplateLoadStats,
    max_payload_bytes: u64,
    decode_limits: TemplateDecodeLimits,
}

#[cfg(feature = "scene_templates")]
impl SessionTemplates {
    /// Binds a session to `manifest` over `overlays`.
    #[must_use]
    pub fn new(manifest: RuntimeManifest, overlays: OverlaySet) -> Self {
        Self {
            manifest,
            overlays,
            migrations: SchemaMigrationRegistry::new(),
            stats: SceneTemplateLoadStats::default(),
            max_payload_bytes: DEFAULT_SESSION_TEMPLATE_PAYLOAD_BYTES,
            decode_limits: TemplateDecodeLimits::default(),
        }
    }

    /// Overrides the payload byte bound one template may decode to.
    #[must_use]
    pub const fn with_max_payload_bytes(mut self, bytes: u64) -> Self {
        self.max_payload_bytes = bytes;
        self
    }

    /// Overrides the decoder limits.
    #[must_use]
    pub const fn with_decode_limits(mut self, limits: TemplateDecodeLimits) -> Self {
        self.decode_limits = limits;
        self
    }

    /// Load counters accumulated across every resolution.
    #[must_use]
    pub const fn stats(&self) -> &SceneTemplateLoadStats {
        &self.stats
    }

    /// Resolves `guid` and reports the delivered body's dimensions.
    ///
    /// The body is only borrowed for the duration of the visit, which is what
    /// lets a mapped payload serve a template with no copy.
    ///
    /// # Errors
    ///
    /// Returns the [`SessionTemplateFault`] the container or codec reported.
    pub fn resolve(
        &mut self,
        guid: StableGuid,
    ) -> Result<SessionTemplateFacts, SessionTemplateFault> {
        let Self {
            manifest,
            overlays,
            migrations,
            stats,
            max_payload_bytes,
            decode_limits,
        } = self;
        let route = SceneTemplateRoute::new(guid, *max_payload_bytes, *decode_limits);
        let facts = with_scene_template_body(
            manifest,
            overlays,
            route,
            migrations,
            stats,
            |body| -> Result<SessionTemplateFacts, Infallible> {
                Ok(SessionTemplateFacts {
                    schema: body.schema(),
                    entities: body.entity_count(),
                    column_bytes: body.column_byte_len(),
                })
            },
        );
        facts.map_err(|error| template_fault(guid, &error))
    }
}

#[cfg(feature = "scene_templates")]
impl fmt::Debug for SessionTemplates {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionTemplates")
            .field("max_payload_bytes", &self.max_payload_bytes)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "scene_templates")]
fn template_fault(
    guid: StableGuid,
    error: &SceneTemplateBodyError<Infallible>,
) -> SessionTemplateFault {
    let cause = match error {
        SceneTemplateBodyError::Visit(_) => SessionTemplateCause::Apply,
        SceneTemplateBodyError::Load(load) => match load {
            SceneTemplateLoadError::Manifest(_) => SessionTemplateCause::Unresolved,
            SceneTemplateLoadError::Kind { .. } => SessionTemplateCause::WrongKind,
            SceneTemplateLoadError::PayloadTooLarge { .. } => SessionTemplateCause::TooLarge,
            _ => SessionTemplateCause::Decode,
        },
    };
    SessionTemplateFault {
        guid,
        cause,
        detail: format!("{error}"),
    }
}

/// What one mount resolved to.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MountEntry {
    io_bytes: u64,
    #[cfg(feature = "scene_templates")]
    template: Option<SessionTemplateFacts>,
}

/// A streaming world session: one object, one open, one close.
///
/// See the [module documentation](self) for the composition, the lifecycle and
/// the error attribution rules.
pub struct WorldSession<'world, 'state, P, I, T, H>
where
    P: SceneEcsProvider,
    I: SessionCellIo,
    T: NestedSceneProvider,
    H: HlodProxyProvider,
{
    driver: StreamingTickDriver<'world, 'state, P, I, T>,
    hlod_host: HlodTickHost<H>,
    hlod_clusters: Vec<HlodStreamingCluster>,
    mounts: BTreeMap<SectorId, MountEntry>,
    reports: Vec<SessionFrameReport>,
    frames: u64,
    last_nanos: Option<u64>,
    baseline_cells: usize,
    closed: bool,
    close_report: Option<SessionCloseReport>,
    open_report: SessionOpenReport,
    budgets: SessionBudgets,
}

impl<'world, 'state, P, I, T, H> WorldSession<'world, 'state, P, I, T, H>
where
    P: SceneEcsProvider,
    I: SessionCellIo,
    T: NestedSceneProvider,
    H: HlodProxyProvider,
    P::Error: fmt::Debug,
{
    /// Opens a session over `world`, `ledger`, `trees`, `io` and `hlod`.
    ///
    /// The call is all-or-nothing: it resolves every declared template, loads
    /// every mount and seeds the HLOD base levels before it returns, and a
    /// failure at any of those steps releases what it already took so the world
    /// is left as it was found.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::DuplicateMount`] for a repeated mount,
    /// [`SessionError::Hlod`] when clusters are configured with the HLOD section
    /// disabled, [`SessionError::Template`] for a mount template the container
    /// cannot deliver, and [`SessionError::Host`] or [`SessionError::Hlod`] when
    /// the initial load itself fails.
    pub fn open(
        world: &'world mut World,
        provider: P,
        ledger: &'state mut SceneTreeLedger,
        trees: T,
        io: I,
        hlod: H,
        config: SessionConfig,
    ) -> Result<Self, SessionError> {
        let SessionConfig {
            mounts,
            streaming,
            hlod_tick,
            hlod_host,
            budgets,
            clusters,
            #[cfg(feature = "scene_templates")]
            templates,
        } = config;

        let mut declared: BTreeMap<SectorId, MountEntry> = BTreeMap::new();
        #[cfg(feature = "scene_templates")]
        let mut declared_templates: BTreeMap<SectorId, StableGuid> = BTreeMap::new();
        for mount in mounts {
            let entry = MountEntry {
                io_bytes: mount.io_bytes,
                #[cfg(feature = "scene_templates")]
                template: None,
            };
            #[cfg(feature = "scene_templates")]
            if let Some(guid) = mount.template {
                declared_templates.insert(mount.sector, guid);
            }
            if declared.insert(mount.sector, entry).is_some() {
                return Err(SessionError::DuplicateMount {
                    sector: mount.sector,
                });
            }
        }
        if !clusters.is_empty() && !hlod_tick.enabled {
            return Err(SessionError::Hlod {
                frontier: SessionHostFrontier::Open,
                fault: SessionHlodFault::Disabled,
                detail: format!(
                    "{} HLOD clusters configured while the HLOD tick section is disabled",
                    clusters.len()
                ),
            });
        }

        #[cfg(feature = "scene_templates")]
        let mut templates_resolved = 0usize;
        #[cfg(feature = "scene_templates")]
        if let Some(mut source) = templates {
            for (sector, guid) in declared_templates {
                let facts = source.resolve(guid).map_err(SessionError::Template)?;
                if let Some(entry) = declared.get_mut(&sector) {
                    entry.template = Some(facts);
                }
                templates_resolved = templates_resolved.saturating_add(1);
            }
        }

        let mut host = SceneEcsHost::new(world, provider);
        let baseline_cells = host.loaded_cell_count();
        let mut loaded: Vec<SectorId> = Vec::with_capacity(declared.len());
        for sector in declared.keys().copied().collect::<Vec<SectorId>>() {
            match SceneHost::load_cell(&mut host, sector) {
                Ok(()) => loaded.push(sector),
                Err(error) => {
                    rollback_cells(&mut host, &loaded);
                    return Err(host_error(SessionHostFrontier::Open, &error));
                }
            }
        }

        let driver =
            StreamingTickDriver::new(host, ledger, trees, io, streaming).with_hlod(hlod_tick);
        let mut session = Self {
            driver,
            hlod_host: HlodTickHost::with_config(hlod, hlod_host),
            hlod_clusters: clusters,
            mounts: declared,
            reports: Vec::new(),
            frames: 0,
            last_nanos: None,
            baseline_cells,
            closed: false,
            close_report: None,
            open_report: SessionOpenReport {
                mounted_cells: 0,
                baseline_cells,
                hlod_clusters: 0,
                hlod_seeded_levels: 0,
                #[cfg(feature = "scene_templates")]
                templates_resolved,
            },
            budgets,
        };
        session.open_report.mounted_cells = session.mounts.len();
        session.open_report.hlod_clusters = session.hlod_clusters.len();

        match session.seed_hlod() {
            Ok(seeded) => session.open_report.hlod_seeded_levels = seeded,
            Err(error) => {
                session.rollback_open();
                return Err(error);
            }
        }
        Ok(session)
    }

    /// Advances one frame.
    ///
    /// The frame is checked against all four budgets before anything is
    /// touched, so a denial leaves the session exactly as it was. A frame that
    /// fails inside the driver's unified transaction still appends its report to
    /// the chain, because what *did* happen is evidence the caller needs.
    ///
    /// # Errors
    ///
    /// [`SessionError::Closed`] after `close`, [`SessionError::ClockRegression`]
    /// for a non-monotone `now_nanos`, [`SessionError::NotMounted`] for a
    /// demanded sector the session never mounted, [`SessionError::Budget`] when
    /// a ceiling would be exceeded, [`SessionError::Host`] when the unified
    /// transaction failed, and [`SessionError::Hlod`] or
    /// [`SessionError::ReportMismatch`] when the HLOD half or the report/host
    /// agreement check failed.
    pub fn tick(
        &mut self,
        demanded: &[SectorId],
        observer: ObserverPose,
        now_nanos: u64,
    ) -> Result<(), SessionError> {
        if self.closed {
            return Err(SessionError::Closed);
        }
        if let Some(previous) = self.last_nanos
            && now_nanos < previous
        {
            return Err(SessionError::ClockRegression {
                previous,
                requested: now_nanos,
            });
        }

        let (sectors, demand) = self.plan_demand(demanded)?;
        self.budgets.check(demand).map_err(SessionError::Budget)?;

        self.frames = self.frames.saturating_add(1);
        self.last_nanos = Some(now_nanos);
        self.driver.set_observer(observer);
        let view = HlodView::new([
            axis(observer.sector.x),
            axis(observer.sector.y),
            axis(observer.sector.z),
        ]);

        let outcome = {
            let clusters: &[HlodStreamingCluster] = &self.hlod_clusters;
            self.driver.tick_with_hlod(
                &sectors,
                &[],
                HlodTickInput { view, clusters },
                NestedSpawnLimits::default(),
                &mut NoopPhysicsHook,
            )
        };

        match outcome {
            Ok(report) => self.finish_ok_frame(report, demand, now_nanos),
            Err(failure) => self.finish_failed_frame(failure, demand, now_nanos),
        }
    }

    /// Takes the report chain accumulated since the last drain.
    pub fn drain_reports(&mut self) -> Vec<SessionFrameReport> {
        core::mem::take(&mut self.reports)
    }

    /// Borrows the report chain accumulated since the last drain.
    #[must_use]
    pub fn reports(&self) -> &[SessionFrameReport] {
        &self.reports
    }

    /// Releases every cell, payload handle and HLOD level the session owns.
    ///
    /// The release is verified, not assumed: the counts a leak would show are
    /// measured after the pass and a non-zero one is reported as
    /// [`SessionError::Leak`] instead of a quiet success.
    ///
    /// # Errors
    ///
    /// [`SessionError::Host`] when the host refuses an unload,
    /// [`SessionError::Hlod`] when the display ledger cannot drop a level, and
    /// [`SessionError::Leak`] when a subsystem still holds handles afterwards.
    pub fn close(&mut self) -> Result<SessionCloseReport, SessionError> {
        if let Some(report) = self.close_report {
            return Ok(report);
        }
        self.closed = true;

        let mounted_cells = self.mounts.len();
        let mut cells_unloaded = 0usize;
        let mut cells_already_absent = 0usize;
        for sector in self.mounts.keys().copied().collect::<Vec<SectorId>>() {
            match SceneHost::unload_cell(self.driver.host_mut(), sector) {
                Ok(()) => cells_unloaded = cells_unloaded.saturating_add(1),
                Err(SceneEcsHostError::CellNotLoaded(_)) => {
                    cells_already_absent = cells_already_absent.saturating_add(1);
                }
                Err(error) => return Err(host_error(SessionHostFrontier::Close, &error)),
            }
        }

        let hlod_levels_released = self.hlod_host.ledger().resident_len();
        let io_tokens_cancelled = self.driver.io_mut().cancel_all();
        let io_handles_released = self.driver.io_mut().release_all();
        let release_tick = self.frames.saturating_add(1);
        self.hlod_host
            .frame(self.driver.hlod_mut(), release_tick, &[])
            .map_err(|error| hlod_residency_error(SessionHostFrontier::Close, &error))?;

        let io_handles_retained = self.driver.io().retained_handles().len();
        let io_tokens_pending = self.driver.io().pending_tokens().len();
        let hlod_levels_resident = self.hlod_host.ledger().resident_len();
        let live_cells = self.driver.host().loaded_cell_count();
        let io_unbalanced = match self.driver.io().io_stats() {
            Some(stats) => !stats.is_balanced(),
            None => false,
        };
        let leak = SessionLeak {
            io_handles_retained,
            io_tokens_pending,
            hlod_levels_resident,
            live_cells: live_cells.saturating_sub(self.baseline_cells),
            io_unbalanced,
        };
        if leak.is_leak() {
            return Err(SessionError::Leak(leak));
        }

        let report = SessionCloseReport {
            frames: self.frames,
            mounted_cells,
            baseline_cells: self.baseline_cells,
            cells_unloaded,
            cells_already_absent,
            io_handles_released,
            io_tokens_cancelled,
            hlod_levels_released,
            io_handles_retained,
            io_tokens_pending,
            hlod_levels_resident,
            live_cells,
        };
        self.close_report = Some(report);
        Ok(report)
    }

    /// What `open` mounted, resolved and seeded.
    #[must_use]
    pub const fn open_report(&self) -> SessionOpenReport {
        self.open_report
    }

    /// The report of the successful `close`, if the session was closed cleanly.
    #[must_use]
    pub const fn close_report(&self) -> Option<SessionCloseReport> {
        self.close_report
    }

    /// Frames the session has run.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// Returns `true` once `close` started releasing handles.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Mounted sectors, ascending.
    pub fn mounted_sectors(&self) -> impl Iterator<Item = SectorId> + '_ {
        self.mounts.keys().copied()
    }

    /// HLOD clusters the session selects over.
    #[must_use]
    pub fn hlod_clusters(&self) -> &[HlodStreamingCluster] {
        &self.hlod_clusters
    }

    /// The driver the session owns, for inspection between frames.
    #[must_use]
    pub const fn driver(&self) -> &StreamingTickDriver<'world, 'state, P, I, T> {
        &self.driver
    }

    /// HLOD host the session owns, for inspection between frames.
    #[must_use]
    pub const fn hlod_host(&self) -> &HlodTickHost<H> {
        &self.hlod_host
    }

    /// Frame budgets in force.
    #[must_use]
    pub const fn budgets(&self) -> SessionBudgets {
        self.budgets
    }

    /// Derives and checks one frame's demand without touching any state.
    fn plan_demand(
        &self,
        demanded: &[SectorId],
    ) -> Result<(Vec<SectorId>, SessionBudgetDemand), SessionError> {
        let sectors: Vec<SectorId> = demanded
            .iter()
            .copied()
            .collect::<BTreeSet<SectorId>>()
            .into_iter()
            .collect();
        let mut bytes = 0u64;
        for sector in &sectors {
            let Some(entry) = self.mounts.get(sector) else {
                return Err(SessionError::NotMounted { sector: *sector });
            };
            bytes = bytes.saturating_add(entry.io_bytes);
        }
        let hlod_requests = self
            .driver
            .hlod_queue()
            .len()
            .saturating_add(self.hlod_clusters.len());
        let handles = self
            .mounts
            .len()
            .saturating_add(self.driver.io().retained_handles().len())
            .saturating_add(self.hlod_host.ledger().resident_len());
        Ok((
            sectors,
            SessionBudgetDemand {
                cells: demanded_cells(&self.mounts, demanded),
                bytes,
                hlod_requests,
                handles,
            },
        ))
    }

    /// Publishes a successful driver frame plus its HLOD half.
    fn finish_ok_frame(
        &mut self,
        report: StreamingTickReport<P::Error, Infallible>,
        demand: SessionBudgetDemand,
        now_nanos: u64,
    ) -> Result<(), SessionError> {
        let mismatch = report
            .stats
            .committed
            .iter()
            .copied()
            .find(|sector| self.driver.host().loaded_cell(*sector).is_none());
        let committed_cells = report.stats.committed.clone();
        // The driver's own phase ② admitted these loads and marked them
        // in flight, so the host must drain the admitted half, not the
        // untouched pending half: a composed session is exactly the case
        // `frame_admitted` exists for.
        let hlod = match self.hlod_host.frame_admitted(
            self.driver.hlod_mut(),
            self.frames,
            &self.hlod_clusters,
        ) {
            Ok(frame) => Some(frame),
            Err(error) => {
                let entry =
                    self.frame_report(&report.stats, demand, now_nanos, None, &committed_cells);
                self.reports.push(entry);
                return Err(hlod_residency_error(SessionHostFrontier::Tick, &error));
            }
        };
        let entry = self.frame_report(&report.stats, demand, now_nanos, hlod, &committed_cells);
        self.reports.push(entry);
        match mismatch {
            Some(sector) => Err(SessionError::ReportMismatch { sector }),
            None => Ok(()),
        }
    }

    /// Records a failed driver frame and attributes it to the host.
    fn finish_failed_frame(
        &mut self,
        failure: prism_world::StreamingTickFailure<P::Error, Infallible>,
        demand: SessionBudgetDemand,
        now_nanos: u64,
    ) -> Result<(), SessionError> {
        let prism_world::StreamingTickFailure { phase, report } = failure;
        let StreamingTickReport {
            stats,
            commit_error,
            ..
        } = *report;
        let committed_cells = stats.committed.clone();
        let entry = self.frame_report(&stats, demand, now_nanos, None, &committed_cells);
        self.reports.push(entry);
        match commit_error {
            Some(error) => Err(reload_error(SessionHostFrontier::Tick, &error)),
            None => Err(SessionError::Host {
                frontier: SessionHostFrontier::Tick,
                fault: SessionHostFault::Aborted,
                detail: format!("tick stopped in phase {phase:?} without a host error"),
            }),
        }
    }

    /// Assembles one report from the driver stats and the live host gauges.
    fn frame_report(
        &self,
        stats: &StreamingTickStats,
        demand: SessionBudgetDemand,
        now_nanos: u64,
        hlod: Option<HlodHostFrame>,
        committed_cells: &[SectorId],
    ) -> SessionFrameReport {
        SessionFrameReport {
            tick: self.frames,
            now_nanos,
            demanded_cells: demand.cells,
            bytes_declared: demand.bytes,
            stats: stats.clone(),
            hlod,
            io: self.driver.io().io_stats(),
            committed_cells: committed_cells.to_vec(),
            live_cells: self.driver.host().loaded_cell_count(),
            mounted_cells: self.mounts.len(),
            deferrals: SessionDeferrals::from_records(&stats.deferrals),
        }
    }

    /// Seeds the base level of every HLOD cluster before the first frame.
    fn seed_hlod(&mut self) -> Result<usize, SessionError> {
        let mut seeded = 0usize;
        for index in 0..self.hlod_clusters.len() {
            let cluster = &self.hlod_clusters[index];
            self.hlod_host
                .seed(self.driver.hlod_mut(), cluster, 0)
                .map_err(|error| hlod_error(SessionHostFrontier::Open, &error))?;
            seeded = seeded.saturating_add(1);
        }
        Ok(seeded)
    }

    /// Releases what a partially opened session already took.
    fn rollback_open(&mut self) {
        for sector in self.mounts.keys().copied().collect::<Vec<SectorId>>() {
            let _ = SceneHost::unload_cell(self.driver.host_mut(), sector);
        }
        let _ = self.driver.io_mut().cancel_all();
        let _ = self.driver.io_mut().release_all();
        let _ = self.hlod_host.frame(self.driver.hlod_mut(), 0, &[]);
    }
}

/// Counts the distinct demanded sectors the session actually mounted.
fn demanded_cells(mounts: &BTreeMap<SectorId, MountEntry>, demanded: &[SectorId]) -> usize {
    demanded
        .iter()
        .copied()
        .collect::<BTreeSet<SectorId>>()
        .into_iter()
        .filter(|sector| mounts.contains_key(sector))
        .count()
}

/// Narrows an `i64` world coordinate into the selector's `i32` space.
fn axis(value: i64) -> i32 {
    i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
}

fn widen(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Unloads every sector a failed `open` already loaded.
fn rollback_cells<P: SceneEcsProvider>(host: &mut SceneEcsHost<'_, P>, loaded: &[SectorId]) {
    for sector in loaded {
        let _ = SceneHost::unload_cell(host, *sector);
    }
}

/// Attributes a host error to its sector and subsystem.
fn host_error<C>(frontier: SessionHostFrontier, error: &SceneEcsHostError<C>) -> SessionError
where
    C: fmt::Debug,
{
    let fault = match error {
        SceneEcsHostError::Provider(_) => SessionHostFault::Provider,
        SceneEcsHostError::CellAlreadyLoaded(sector) => {
            SessionHostFault::AlreadyLoaded { sector: *sector }
        }
        SceneEcsHostError::CellNotLoaded(sector) => SessionHostFault::NotLoaded { sector: *sector },
        SceneEcsHostError::SceneNotAttached(sector) => {
            SessionHostFault::NotAttached { sector: *sector }
        }
        SceneEcsHostError::DuplicateReloadSector => SessionHostFault::DuplicateReload,
        SceneEcsHostError::InvalidReloadReplacement(sector) => {
            SessionHostFault::InvalidReload { sector: *sector }
        }
        SceneEcsHostError::AliasedReloadReplacement(sector) => {
            SessionHostFault::AliasedReload { sector: *sector }
        }
        SceneEcsHostError::ReloadBindingUnavailable { sector, .. } => {
            SessionHostFault::UnavailableBinding { sector: *sector }
        }
        SceneEcsHostError::ResidencyNotBound(_) => SessionHostFault::ResidencyNotBound,
        SceneEcsHostError::LocalEntityUnavailable { sector, .. } => {
            SessionHostFault::UnavailableBinding { sector: *sector }
        }
        _ => SessionHostFault::Persistence,
    };
    SessionError::Host {
        frontier,
        fault,
        detail: format!("{error:?}"),
    }
}

/// Attributes a unified-transaction failure to the cell or tree half.
fn reload_error<C>(frontier: SessionHostFrontier, error: &SceneReloadError<C>) -> SessionError
where
    C: fmt::Debug,
{
    match error {
        SceneReloadError::Cell(cell) => host_error(frontier, cell),
        SceneReloadError::Tree(_) => SessionError::Host {
            frontier,
            fault: SessionHostFault::Tree,
            detail: format!("{error:?}"),
        },
    }
}

/// Attributes a provider error to the HLOD fault it means.
fn provider_fault(error: &HlodProviderError) -> SessionHlodFault {
    match error {
        HlodProviderError::UnknownAsset { .. } => SessionHlodFault::UnknownAsset,
        other if other.is_budget_denial() => SessionHlodFault::Budget,
        other if other.is_residency_conflict() => SessionHlodFault::ResidencyConflict,
        _ => SessionHlodFault::Provider,
    }
}

/// Attributes an HLOD host or ledger error to its subsystem.
fn hlod_error(frontier: SessionHostFrontier, error: &HlodHostError) -> SessionError {
    let fault = match error {
        HlodHostError::Provider(provider) => provider_fault(provider),
        HlodHostError::Section(_) => SessionHlodFault::Section,
        HlodHostError::MismatchedHandle { .. } => SessionHlodFault::MismatchedHandle,
        HlodHostError::LedgerRefusedSeed { .. } => SessionHlodFault::RefusedSeed,
        HlodHostError::Residency(_) => SessionHlodFault::Residency,
    };
    SessionError::Hlod {
        frontier,
        fault,
        detail: format!("{error}"),
    }
}

/// Attributes a display-ledger gap to the HLOD subsystem.
fn hlod_residency_error(frontier: SessionHostFrontier, error: &HlodResidencyError) -> SessionError {
    SessionError::Hlod {
        frontier,
        fault: SessionHlodFault::Residency,
        detail: format!("{error}"),
    }
}
