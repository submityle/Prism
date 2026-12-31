//! The [`WorldFrameStreaming`] adapter over the world streaming tick.
//!
//! `prism_world_frame` deliberately ships no streaming adapter: the streaming
//! tick borrows the `World` it publishes into and the [`SceneTreeLedger`] it
//! commits through for the whole life of
//! [`StreamingTickDriver`](prism_world::StreamingTickDriver), so the binding has
//! to live where those are owned. This module is that binding, and it lives in
//! `prism_world_runtime` because the dependency direction is
//! `prism_world_runtime → prism_world` and not the other way round.
//!
//! # The binding is borrowed, not owned
//!
//! [`StreamingTickStage`] holds the driver and the driver holds `&mut World` and
//! `&mut SceneTreeLedger`. The stage therefore *borrows* both: the host keeps
//! ownership and lends them for as long as the stage lives, exactly like
//! [`crate::WorldSession`] does. That is the only shape that works, and it works
//! without `unsafe`:
//!
//! - Constructing the driver inside `pass` would need `&mut World` at call time,
//!   which a `WorldFrameStreaming` value cannot produce from a field it does not
//!   own.
//! - Owning `World` and `SceneTreeLedger` *inside* the stage and handing out
//!   `&mut` borrows to a driver stored in the same struct is a self-referential
//!   type, which this crate forbids (`#![forbid(unsafe_code)]`).
//! - Rebuilding the driver on every pass would reset the tick's own cross-frame
//!   memory — `tick`, `demands`, `prefetch`, `pool`, `hlod` have no
//!   export/import pair, so starvation promotion, prefetch hit windows and the
//!   tick index would restart every frame and the adapter would no longer be
//!   deterministic in the sense the streaming tick defines.
//!
//! The consequence a host must accept: while the stage is alive, nothing else
//! may hold `&mut World` either. A simulation or physics stage that also needs
//! the world therefore runs either through the tick's own
//! [`StreamingPhysicsHook`] (phase ⑤, after the commit) or across a frame
//! boundary where the stage is dropped first.
//!
//! # One commit per frame
//!
//! The streaming tick performs at most one atomic publish, in phase ④, and
//! `StreamingTickPhase::ORDER` is the same five-phase list
//! [`WorldFrameStreamingPhase`](prism_world_frame::WorldFrameStreamingPhase)
//! models. The adapter preserves that contract from both sides:
//!
//! - The first [`WorldFramePassKind::Final`] pass of a frame is the only one
//!   that calls the tick. A second final pass for the same frame number is
//!   refused with [`StreamingStageCause::DuplicateFinalPass`] before the tick
//!   runs, so a mis-composed frame can never publish twice; the refusal reports
//!   what the first pass published, so the orchestrator keeps it instead of
//!   rolling it back.
//! - A mid-frame ([`WorldFramePassKind::Interim`]) pass runs no phase at all
//!   under [`InterimPassPolicy::Defer`] and reports
//!   `commit_attempted == false` with one deferred unit, which satisfies
//!   `WorldFrameContractRule::InterimCommit` by construction. Under
//!   [`InterimPassPolicy::Reject`] the stage declares
//!   `supports_interim() == false`, so `WorldFrameDriver::try_with_streaming_stride`
//!   refuses to build a frame that would open one at all.
//!
//! A failed tick never publishes twice: the driver's phase ④ is one transaction,
//! so a failure before phase ⑤ retracted nothing and published nothing, and the
//! adapter reports `published() == None`. A failure *in* phase ⑤ happens after
//! the commit, so it reports the published cells and trees and the orchestrator
//! resolves `WorldFrameRollback::PublishedRetained` instead of retracting.
//!
//! # Work cost
//!
//! `pass_work` must be a number the pass can really spend, so it is derived from
//! the tick's own two ledgers instead of being written down as a constant. With
//! `B` the [`StreamingTickBudget`](prism_world::StreamingTickBudget) of the
//! driver's config and `F` its
//! [`StreamingFrameBudget`](prism_world::StreamingFrameBudget):
//!
//! ```text
//! io      = min(B.max_io_submissions, F.max_io_units)
//! cells   = min(B.max_cell_commits,   F.max_cell_commits)
//! trees   = min(B.max_tree_commits,   F.max_tree_units)
//! bytes_u = min(ceil(F.max_decode_bytes / 64 KiB), cells * ceil(payload_cap / 64 KiB))
//! physics = min(cells + trees, F.max_physics_touches)   // one contact per unit
//! declared = min(F.max_work_units, io + bytes_u + cells + trees + physics)
//! ```
//!
//! Every term is a real ceiling: the six `B` caps are the per-tick submission
//! and commit caps the tick enforces before it spends anything, the six `F` caps
//! are the per-tick work ceilings its own frame ledger enforces, and 64 KiB per
//! pool unit is the tick's `DECODE_BYTES_PER_UNIT`. `payload_cap` closes the one
//! gap the caps leave open — a byte ceiling says nothing about how bytes are
//! divided into cells — and it must be at least the largest payload the IO
//! provider can deliver for one cell; [`DEFAULT_CELL_PAYLOAD_CAP_BYTES`] is the
//! 16 MiB default.
//!
//! The actual charge of the pass is read back from the tick, never recomputed:
//! `work_units` is `stats.frame.used.total_weight()`, the tick's own ledger for
//! that tick. An interim pass declares and spends `0`.
//!
//! # No double accounting
//!
//! There are three budget objects in play and each keeps exactly one job:
//!
//! - [`StreamingFrameBudget`](prism_world::StreamingFrameBudget) is the tick's
//!   per-tick ceiling and the only authority for *which* unit is admitted. Its
//!   ledger is per tick and this adapter never adds to it.
//! - [`StreamingShareLedger`](crate::StreamingShareLedger) prices *requested
//!   bytes per IO lane* inside the IO adapter, before submission. It is a
//!   different quantity at a different point in the pipeline (admission, not
//!   publication) and the tick never folds it into
//!   [`StreamingWorkUnits`](prism_world::StreamingWorkUnits), so nothing here
//!   has to subtract it either.
//! - `WorldFrameWorkLedger`'s `Streaming` dimension is the frame orchestrator's
//!   reservation, and it is a *projection* of the two caps above: `pass_work`
//!   reads `B` and `F` and charges one number, and the receipt reports the
//!   tick's own total back. One unit of tick work is therefore delivered to the
//!   orchestrator exactly once, and the host must set the frame's
//!   `WorldFrameBudget::streaming_work` to at least the declared value or the
//!   frame is refused with `WorldFrameCause::Budget` before the tick touches IO.
//!
//! The share ledger's per-tick metering resets only when the host calls
//! [`StreamingCellIoAdapter::begin_tick`](crate::StreamingCellIoAdapter::begin_tick),
//! and the stage cannot call it itself without naming one IO provider. [`IoTickHook`]
//! is that seam: install `StreamingCellIoAdapter::begin_tick` and the reset stays
//! once per tick, in one place. A provider with no ledger needs no hook, because
//! `begin_tick` is then a no-op.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use prism_scene::{NestedSceneProvider, NestedSpawnLimits};
use prism_world::fixed_step::FramePass;
use prism_world::streaming_tick::DECODE_BYTES_PER_UNIT;
use prism_world::{
    SceneEcsHost, SceneEcsProvider, SceneTreeKey, SceneTreeLedger, StreamingCellIo,
    StreamingPhysicsHook, StreamingTickBudget, StreamingTickConfig, StreamingTickDriver,
    StreamingTickFailure, StreamingTickPhase, StreamingTickReport,
};
use prism_world_frame::{
    StreamingPassReceipt, WorldFramePassKind, WorldFramePublished, WorldFrameStageError,
    WorldFrameStreaming, WorldFrameStreamingPhase,
};
use prism_world_stream::SectorId;

/// Largest payload of one committed cell the declared work covers by default.
///
/// The per-tick byte ceiling of a
/// [`StreamingFrameBudget`](prism_world::StreamingFrameBudget) bounds payload
/// bytes but says nothing about how many cells they arrive in, so the declared
/// work needs a payload ceiling per cell to stay a sound upper bound. A host
/// whose IO provider can deliver more than 16 MiB for one cell must raise
/// [`StreamingStagePolicy::payload_cap_bytes`]; otherwise the tick can commit a
/// cell heavier than the frame declared and the frame reports
/// `WorldFrameCause::Overspend` with both numbers.
pub const DEFAULT_CELL_PAYLOAD_CAP_BYTES: u64 = 16 * 1024 * 1024;

/// What a mid-frame streaming pass does.
///
/// [`StreamingTickDriver`] has no way to run phases ①–③ without phase ④: one
/// `tick` is one indivisible unit that always attempts the commit. A deferred
/// pass therefore cannot do partial work — it defers the whole tick to the
/// frame's final boundary, and the frame reports the deferral instead of
/// pretending the mid-frame pass streamed anything.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InterimPassPolicy {
    /// Admit a mid-frame pass, run no phase, and defer the whole tick to the
    /// frame's final pass.
    ///
    /// `supports_interim()` reports `true`, so a `streaming_stride` that opens
    /// mid-frame passes is accepted. The frame's `interim` counter records how
    /// many boundaries were deferred, so the host can see that streaming ran
    /// once per frame rather than once per boundary.
    #[default]
    Defer,
    /// Refuse mid-frame passes.
    ///
    /// `supports_interim()` reports `false`, so
    /// `WorldFrameDriver::try_with_streaming_stride` rejects a stride that would
    /// open one with `WorldFrameConfigRule::StrideRequiresInterimStreaming`.
    /// This is the fail-closed choice: a stride the adapter cannot honour is a
    /// configuration error instead of a silently deferred boundary.
    Reject,
}

/// Knobs of [`StreamingTickStage`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingStagePolicy {
    /// Whether the stage takes part in the frame at all.
    ///
    /// A disabled stage reports `is_present() == false`, so the orchestrator
    /// skips it without charging the frame's streaming budget. It exists so a
    /// host can turn streaming off without changing the frame's type.
    pub enabled: bool,
    /// What a mid-frame pass does.
    pub interim: InterimPassPolicy,
    /// Largest payload in bytes one committed cell can carry.
    ///
    /// See [`DEFAULT_CELL_PAYLOAD_CAP_BYTES`] for why the declared work needs it.
    pub payload_cap_bytes: u64,
}

impl StreamingStagePolicy {
    /// Streaming enabled, mid-frame passes deferred, 16 MiB payload ceiling.
    pub const DEFAULT: Self = Self {
        enabled: true,
        interim: InterimPassPolicy::Defer,
        payload_cap_bytes: DEFAULT_CELL_PAYLOAD_CAP_BYTES,
    };

    /// The same value as [`Self::DEFAULT`].
    pub const fn new() -> Self {
        Self::DEFAULT
    }

    /// Replaces the enabled flag.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Replaces the mid-frame pass policy.
    #[must_use]
    pub const fn with_interim(mut self, interim: InterimPassPolicy) -> Self {
        self.interim = interim;
        self
    }

    /// Replaces the per-cell payload ceiling.
    #[must_use]
    pub const fn with_payload_cap(mut self, bytes: u64) -> Self {
        self.payload_cap_bytes = bytes;
        self
    }
}

impl Default for StreamingStagePolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why a streaming pass failed, in machine-checkable form.
///
/// The first five variants are the streaming tick's own phases, so a tick
/// failure keeps the phase it was attributed to and the frame reports a stable
/// code instead of a formatted message. The last three are refusals this adapter
/// makes before the tick runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingStageCause {
    /// Phase ① demand derivation failed.
    Demand,
    /// Phase ② IO admission failed.
    IoAdmission,
    /// Phase ③ completion backfill failed.
    Completion,
    /// Phase ④ atomic commit failed; nothing was published.
    Commit,
    /// Phase ⑤ post-commit hook failed; the commit is published and retained.
    Physics,
    /// A second final pass arrived for a frame that already ran its tick.
    DuplicateFinalPass,
    /// The pass ran while the stage was disabled.
    Disabled,
    /// A mid-frame pass arrived under [`InterimPassPolicy::Reject`].
    InterimRejected,
}

impl StreamingStageCause {
    /// Stable, machine-readable failure code.
    ///
    /// This string is what `WorldFrameCause::Stage { code }` carries, so it is
    /// part of the frame's observable contract and never changes meaning.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Demand => "streaming_demand_failed",
            Self::IoAdmission => "streaming_io_admission_failed",
            Self::Completion => "streaming_completion_failed",
            Self::Commit => "streaming_commit_failed",
            Self::Physics => "streaming_physics_failed",
            Self::DuplicateFinalPass => "streaming_duplicate_final_pass",
            Self::Disabled => "streaming_disabled",
            Self::InterimRejected => "streaming_interim_rejected",
        }
    }

    /// The tick phase this cause belongs to, when it comes from a tick.
    pub const fn phase(self) -> Option<StreamingTickPhase> {
        match self {
            Self::Demand => Some(StreamingTickPhase::Demand),
            Self::IoAdmission => Some(StreamingTickPhase::IoAdmission),
            Self::Completion => Some(StreamingTickPhase::Completion),
            Self::Commit => Some(StreamingTickPhase::Commit),
            Self::Physics => Some(StreamingTickPhase::Physics),
            Self::DuplicateFinalPass | Self::Disabled | Self::InterimRejected => None,
        }
    }

    /// The cause of a tick failure attributed to `phase`.
    const fn of_phase(phase: StreamingTickPhase) -> Self {
        match phase {
            StreamingTickPhase::Demand => Self::Demand,
            StreamingTickPhase::IoAdmission => Self::IoAdmission,
            StreamingTickPhase::Completion => Self::Completion,
            StreamingTickPhase::Commit => Self::Commit,
            StreamingTickPhase::Physics => Self::Physics,
        }
    }
}

impl fmt::Display for StreamingStageCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.code())
    }
}

/// Failure of one streaming pass.
///
/// It carries three things the frame can act on without formatting: the stable
/// [`Self::code`], the tick phase the failure belongs to, and what the tick had
/// already published when it failed. [`Self::detail`] keeps the provider's own
/// error for a human, but it is never the identity of the failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamingStageError {
    cause: StreamingStageCause,
    phase: Option<StreamingTickPhase>,
    published: Option<WorldFramePublished>,
    detail: Option<String>,
}

impl StreamingStageError {
    /// Builds an error from a cause, with no published state and no detail.
    pub const fn new(cause: StreamingStageCause) -> Self {
        Self {
            cause,
            phase: cause.phase(),
            published: None,
            detail: None,
        }
    }

    /// The cause of the failure.
    pub const fn cause(&self) -> StreamingStageCause {
        self.cause
    }

    /// The tick phase the failure belongs to, when it came from a tick.
    pub const fn phase(&self) -> Option<StreamingTickPhase> {
        self.phase
    }

    /// The provider's own error, rendered for a human.
    ///
    /// Present only for a tick failure: the adapter has no error type of its own
    /// to add, and a refusal it makes itself is fully described by its cause.
    pub fn detail(&self) -> Option<&str> {
        self.detail.as_deref()
    }

    /// The same error, reporting what the failing pass had already published.
    #[must_use]
    pub fn with_published(mut self, published: Option<WorldFramePublished>) -> Self {
        self.published = published;
        self
    }
}

impl WorldFrameStageError for StreamingStageError {
    fn code(&self) -> &'static str {
        self.cause.code()
    }

    fn published(&self) -> Option<WorldFramePublished> {
        self.published
    }
}

impl fmt::Display for StreamingStageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "streaming pass failed: {}", self.cause)?;
        match &self.detail {
            Some(detail) => write!(formatter, " ({detail})"),
            None => Ok(()),
        }
    }
}

impl core::error::Error for StreamingStageError {}

/// Callback the host may install to observe the tick number before each tick runs.
///
/// It exists for one concrete composition: [`StreamingCellIoAdapter`] owns a
/// [`StreamingShareLedger`](crate::StreamingShareLedger) whose per-tick metering
/// only resets when `begin_tick` is called, and the stage sees nothing but
/// `I: StreamingCellIo`, so it cannot know whether the provider carries a ledger.
/// A host that composes them passes `StreamingCellIoAdapter::begin_tick` here and
/// keeps the ledger honest without the stage hard-coding one provider.
///
/// A plain function pointer, not a boxed closure: no allocation and no dynamic
/// dispatch on the per-frame path. The number is the frame stage's own 1-based
/// tick counter, which is also what [`StreamingTickStage::ticks`] reports.
///
/// [`StreamingCellIoAdapter`]: crate::StreamingCellIoAdapter
pub type IoTickHook<I> = fn(&mut I, u64);

/// A [`WorldFrameStreaming`] stage over a live [`StreamingTickDriver`].
///
/// The stage owns the driver, and the driver owns the exclusive borrows of the
/// world and the ledger it publishes into. See the [module documentation](self)
/// for why that binding cannot be owned by the stage itself, and for the one
/// consequence a host has to live with: nothing else may hold `&mut World` while
/// the stage lives.
///
/// The stage keeps the driver's cross-frame memory intact — the tick index,
/// demand ages, the prefetch queue and the pool all survive from frame to frame
/// — so a long-lived driver keeps promoting starved demands and hitting its
/// prefetch window the way the streaming tick specifies.
///
/// # Demand
///
/// One frame's demand is the ordered slice of sectors the frame demands, and the
/// frame's `WorldFrameStreaming::Demand` is `[SectorId]`. The tree candidates
/// the tick stages, the nested spawn limits and the physics hook are per-host
/// configuration and live on the stage, not on the frame's demand.
pub struct StreamingTickStage<'world, 'state, P, I, T, H = prism_world::NoopPhysicsHook>
where
    P: SceneEcsProvider,
    I: StreamingCellIo,
    T: NestedSceneProvider,
    H: StreamingPhysicsHook,
{
    driver: StreamingTickDriver<'world, 'state, P, I, T>,
    hook: H,
    policy: StreamingStagePolicy,
    candidates: Vec<SceneTreeKey>,
    limits: NestedSpawnLimits,
    final_frame: Option<u64>,
    last_published: Option<WorldFramePublished>,
    ticks: u64,
    interim_passes: u64,
    tick_hook: Option<IoTickHook<I>>,
}

impl<'world, 'state, P, I, T, H> StreamingTickStage<'world, 'state, P, I, T, H>
where
    P: SceneEcsProvider,
    I: StreamingCellIo,
    T: NestedSceneProvider,
    H: StreamingPhysicsHook,
{
    /// Wraps an already constructed scene host into a frame streaming stage.
    ///
    /// `host` is the same value [`StreamingTickDriver::new`] takes, which is
    /// what lets a host load its cells through `SceneHost::load_cell` *before*
    /// it hands the world over: the streaming tick only streams refreshes of
    /// cells that are already resident.
    ///
    /// The stage starts on [`StreamingStagePolicy::DEFAULT`]; use
    /// [`Self::with_policy`] to disable it, refuse mid-frame passes or change the
    /// payload ceiling.
    pub fn new(
        host: SceneEcsHost<'world, P>,
        ledger: &'state mut SceneTreeLedger,
        trees: T,
        io: I,
        config: StreamingTickConfig,
        hook: H,
    ) -> Self
    where
        P::Error: fmt::Debug,
    {
        Self::from_driver(
            StreamingTickDriver::new(host, ledger, trees, io, config),
            hook,
        )
    }

    /// Wraps a driver the host already owns.
    ///
    /// Use this when the host builds the driver itself — for HLOD input, a
    /// persistence log or a driver that outlives one frame composition — and
    /// only wants the frame contract on top of it.
    pub fn from_driver(driver: StreamingTickDriver<'world, 'state, P, I, T>, hook: H) -> Self {
        Self {
            driver,
            hook,
            policy: StreamingStagePolicy::DEFAULT,
            candidates: Vec::new(),
            limits: NestedSpawnLimits::default(),
            final_frame: None,
            last_published: None,
            ticks: 0,
            interim_passes: 0,
            tick_hook: None,
        }
    }

    /// Sets the scene trees the tick may stage.
    ///
    /// These are per-frame *candidates*, not the frame's demand: the tick
    /// admits the ones it can pay for inside its own commit budget.
    #[must_use]
    pub fn with_candidates(mut self, candidates: Vec<SceneTreeKey>) -> Self {
        self.candidates = candidates;
        self
    }

    /// Replaces the scene trees the tick may stage.
    pub fn set_candidates(&mut self, candidates: Vec<SceneTreeKey>) {
        self.candidates = candidates;
    }

    /// Sets the recursive nested spawn limits of the tree candidates.
    #[must_use]
    pub fn with_limits(mut self, limits: NestedSpawnLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Replaces the recursive nested spawn limits.
    pub fn set_limits(&mut self, limits: NestedSpawnLimits) {
        self.limits = limits;
    }

    /// The stage's policy.
    pub const fn policy(&self) -> StreamingStagePolicy {
        self.policy
    }

    /// Replaces the stage's policy.
    ///
    /// Taking effect mid-frame is allowed and visible: the next `pass_work` and
    /// the next `pass` both read the current policy.
    #[must_use]
    pub fn with_policy(mut self, policy: StreamingStagePolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Replaces the stage's policy in place.
    pub fn set_policy(&mut self, policy: StreamingStagePolicy) {
        self.policy = policy;
    }

    /// The wrapped driver.
    pub const fn driver(&self) -> &StreamingTickDriver<'world, 'state, P, I, T> {
        &self.driver
    }

    /// The wrapped driver, mutably.
    ///
    /// Mutating the driver's configuration between frames is visible to the next
    /// `pass_work`, because the declared cost is derived from the driver's config
    /// rather than cached.
    pub const fn driver_mut(&mut self) -> &mut StreamingTickDriver<'world, 'state, P, I, T> {
        &mut self.driver
    }

    /// Installs the per-tick callback described by [`IoTickHook`].
    ///
    /// The stage calls it once, immediately before the tick of each final pass,
    /// with the 1-based tick number. Interim passes never call it, because they
    /// run no tick.
    #[must_use]
    pub fn with_tick_hook(mut self, hook: IoTickHook<I>) -> Self {
        self.tick_hook = Some(hook);
        self
    }

    /// The installed per-tick callback, if any.
    #[must_use]
    pub const fn tick_hook(&self) -> Option<IoTickHook<I>> {
        self.tick_hook
    }

    /// Removes the per-tick callback.
    pub fn clear_tick_hook(&mut self) {
        self.tick_hook = None;
    }

    /// The physics hook the tick runs as phase ⑤.
    pub const fn hook(&self) -> &H {
        &self.hook
    }

    /// The physics hook, mutably.
    pub const fn hook_mut(&mut self) -> &mut H {
        &mut self.hook
    }

    /// Ticks this stage has run, successful or not.
    pub const fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Mid-frame passes this stage deferred.
    pub const fn interim_passes(&self) -> u64 {
        self.interim_passes
    }

    /// The driver back, dropping the frame contract around it.
    pub fn into_driver(self) -> StreamingTickDriver<'world, 'state, P, I, T> {
        self.driver
    }
}

impl<'world, 'state, P, I, T, H> fmt::Debug for StreamingTickStage<'world, 'state, P, I, T, H>
where
    P: SceneEcsProvider,
    I: StreamingCellIo,
    T: NestedSceneProvider,
    H: StreamingPhysicsHook,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingTickStage")
            .field("policy", &self.policy)
            .field("candidates", &self.candidates.len())
            .field("limits", &self.limits)
            .field("final_frame", &self.final_frame)
            .field("ticks", &self.ticks)
            .field("interim_passes", &self.interim_passes)
            .finish_non_exhaustive()
    }
}

impl<'world, 'state, P, I, T, H> WorldFrameStreaming
    for StreamingTickStage<'world, 'state, P, I, T, H>
where
    P: SceneEcsProvider,
    P::Error: fmt::Debug,
    I: StreamingCellIo,
    T: NestedSceneProvider,
    H: StreamingPhysicsHook,
{
    type Error = StreamingStageError;
    type Demand = [SectorId];

    fn is_present(&self) -> bool {
        self.policy.enabled
    }

    fn supports_interim(&self) -> bool {
        self.policy.enabled && self.policy.interim == InterimPassPolicy::Defer
    }

    fn pass_work(&self, _pass: &FramePass, kind: WorldFramePassKind) -> u64 {
        streaming_pass_work(
            &self.driver.config(),
            &self.policy,
            kind,
            self.policy.enabled,
        )
    }

    fn pass(
        &mut self,
        pass: FramePass,
        kind: WorldFramePassKind,
        demand: &[SectorId],
    ) -> Result<StreamingPassReceipt, Self::Error> {
        if !self.policy.enabled {
            return Err(StreamingStageError::new(StreamingStageCause::Disabled));
        }
        if kind == WorldFramePassKind::Interim {
            if self.policy.interim == InterimPassPolicy::Reject {
                return Err(StreamingStageError::new(
                    StreamingStageCause::InterimRejected,
                ));
            }
            self.interim_passes = self.interim_passes.saturating_add(1);
            let mut receipt = StreamingPassReceipt::empty();
            receipt.deferred = 1;
            return Ok(receipt);
        }
        // The one and only commit of a frame. Recording the attempt *before* the
        // tick runs is what makes a failed final pass refuse a retry: the tick's
        // phase ④ is one transaction, so a second attempt could only publish
        // twice.
        if self.final_frame == Some(pass.frame) {
            return Err(
                StreamingStageError::new(StreamingStageCause::DuplicateFinalPass)
                    .with_published(self.last_published),
            );
        }
        self.final_frame = Some(pass.frame);
        self.ticks = self.ticks.saturating_add(1);
        if let Some(hook) = self.tick_hook {
            hook(self.driver.io_mut(), self.ticks);
        }
        let outcome = self
            .driver
            .tick(demand, &self.candidates, self.limits, &mut self.hook);
        match outcome {
            Ok(report) => {
                let receipt = receipt_of(&report);
                self.last_published = published_of(&receipt);
                Ok(receipt)
            }
            Err(failure) => {
                let error = streaming_failure(&failure);
                self.last_published = error.published();
                Err(error)
            }
        }
    }
}

/// The work a streaming pass declares before it runs.
///
/// The formula is derived, never written down: see the [module
/// documentation](self) for the derivation and for why every term is a real
/// ceiling. An interim pass, and a disabled or absent stage, declare `0`.
pub fn streaming_pass_work(
    config: &StreamingTickConfig,
    policy: &StreamingStagePolicy,
    kind: WorldFramePassKind,
    present: bool,
) -> u64 {
    if !present || kind != WorldFramePassKind::Final {
        return 0;
    }
    let tick = config.budget;
    let frame = config.frame;
    let io = min_u64(cap_usize(tick.max_io_submissions), frame.max_io_units);
    let cells = min_u64(cap_usize(tick.max_cell_commits), frame.max_cell_commits);
    let trees = min_u64(cap_usize(tick.max_tree_commits), frame.max_tree_units);
    let payload_cap_units = decode_units(policy.payload_cap_bytes);
    let bytes = min_u64(
        decode_units(frame.max_decode_bytes),
        cells.saturating_mul(payload_cap_units),
    );
    let physics = min_u64(cells.saturating_add(trees), frame.max_physics_touches);
    let structural = io
        .saturating_add(bytes)
        .saturating_add(cells)
        .saturating_add(trees)
        .saturating_add(physics);
    min_u64(structural, frame.max_work_units)
}

/// Payload bytes expressed in the tick's own 64 KiB pool units, rounded up.
fn decode_units(bytes: u64) -> u64 {
    bytes.div_ceil(DECODE_BYTES_PER_UNIT)
}

/// A cap held as `usize` widened to `u64`.
const fn cap_usize(cap: usize) -> u64 {
    cap as u64
}

/// The smaller of two amounts.
const fn min_u64(left: u64, right: u64) -> u64 {
    if left < right {
        left
    } else {
        right
    }
}

/// The streaming phases one pass ran, as the frame's own prefix.
///
/// The streaming tick reports its phases in canonical order, and a failed tick
/// reports the prefix that ends in the failing phase, so the map is
/// order-preserving by construction. Truncating at the first phase that did not
/// run keeps the result a prefix of
/// [`WorldFrameStreamingPhase::ORDER`](prism_world_frame::WorldFrameStreamingPhase)
/// even if a tick ever reported a subset.
fn phase_prefix(ran: &[StreamingTickPhase]) -> Vec<WorldFrameStreamingPhase> {
    let mut prefix = Vec::with_capacity(WorldFrameStreamingPhase::ORDER.len());
    for phase in WorldFrameStreamingPhase::ORDER {
        if !ran.iter().any(|did| frame_phase(*did) == phase) {
            break;
        }
        prefix.push(phase);
    }
    prefix
}

/// The frame's phase for one tick phase.
const fn frame_phase(phase: StreamingTickPhase) -> WorldFrameStreamingPhase {
    match phase {
        StreamingTickPhase::Demand => WorldFrameStreamingPhase::Demand,
        StreamingTickPhase::IoAdmission => WorldFrameStreamingPhase::IoAdmission,
        StreamingTickPhase::Completion => WorldFrameStreamingPhase::Completion,
        StreamingTickPhase::Commit => WorldFrameStreamingPhase::Commit,
        StreamingTickPhase::Physics => WorldFrameStreamingPhase::Physics,
    }
}

/// The receipt of a successful tick, read back from the tick's own ledger.
fn receipt_of<C, H>(report: &StreamingTickReport<C, H>) -> StreamingPassReceipt {
    let stats = &report.stats;
    StreamingPassReceipt {
        phases: phase_prefix(&stats.phases),
        commit_attempted: stats.commit_attempted,
        committed_cells: saturate_u32(stats.committed.len()),
        committed_trees: saturate_u32(stats.committed_trees.len()),
        work_units: stats.frame.used.total_weight(),
        deferred: saturate_u32(stats.frame.deferred()),
    }
}

/// What a successful receipt published.
fn published_of(receipt: &StreamingPassReceipt) -> Option<WorldFramePublished> {
    if !receipt.commit_attempted {
        return None;
    }
    Some(WorldFramePublished {
        cells: receipt.committed_cells,
        trees: receipt.committed_trees,
    })
}

/// The failure of one tick, with its phase, code and published state.
fn streaming_failure<C, H>(failure: &StreamingTickFailure<C, H>) -> StreamingStageError
where
    C: fmt::Debug,
    H: fmt::Debug,
{
    // Phase ⑤ runs after the commit, and the commit of the same tick is already
    // published — `prism_world` never rolls it back on a hook failure. Every
    // earlier phase leaves the atomic transaction unpublishable, so it reports
    // nothing published and the orchestrator resolves `NothingPublished` or
    // `SubStepsRetracted` instead of a retained publish.
    let published = published_of_failure(failure);
    StreamingStageError {
        cause: StreamingStageCause::of_phase(failure.phase),
        phase: Some(failure.phase),
        published,
        detail: Some(format!("{failure:?}")),
    }
}

/// What a failed tick published before it failed.
fn published_of_failure<C, H>(failure: &StreamingTickFailure<C, H>) -> Option<WorldFramePublished> {
    if failure.phase != StreamingTickPhase::Physics {
        return None;
    }
    Some(WorldFramePublished {
        cells: saturate_u32(failure.report.stats.committed.len()),
        trees: saturate_u32(failure.report.stats.committed_trees.len()),
    })
}

/// A count saturated into the frame's `u32` receipt field.
fn saturate_u32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The tick budget caps as the frame sees them, for a host sizing its frame
/// `streaming_work`.
///
/// It is `streaming_pass_work` specialised to a final pass, so a host can derive
/// the frame's streaming reservation from the same numbers the adapter declares
/// instead of guessing.
pub fn streaming_frame_reservation(config: &StreamingTickConfig) -> u64 {
    streaming_pass_work(
        config,
        &StreamingStagePolicy::DEFAULT,
        WorldFramePassKind::Final,
        true,
    )
}

/// Whether a budget leaves every tick cap to the frame budget.
///
/// Exposed so a host can assert its own composition: a [`StreamingTickBudget`]
/// whose caps are all `usize::MAX` makes the declared work depend on the frame
/// budget alone.
pub const fn tick_caps_are_unbounded(budget: &StreamingTickBudget) -> bool {
    budget.max_io_submissions == usize::MAX
        && budget.max_cell_commits == usize::MAX
        && budget.max_tree_commits == usize::MAX
}
