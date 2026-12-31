//! Bridges navigation's missing-tile demands into the streaming demand slice.
//!
//! [`NavHost`] answers a mover request with `NavHostAnswer::NeedsTiles` and keeps the
//! missing tiles as demands (`NavHost::pending_demands`); it owns no loader, no
//! IO and no phase. The streaming tick driver, in turn, takes the frame's demanded
//! sectors as a *caller-supplied slice* and derives every lane, every queue state and
//! every budget decision from it. This module is the piece between them: it turns the
//! pending tile set into sectors the driver can load, and turns the driver's own
//! report back into a verdict navigation can act on.
//!
//! Four properties shape the design.
//!
//! * **The bridge adds no phase and owns no clock.** It has exactly two insertion
//!   points, both of which already exist: the first load a host performs before its
//!   frame (`SceneHost::load_cell`, reported to this module as
//!   [`NavStreamMounted`]), and the demanded slice that *is* phase ① of the driver.
//!   `StreamingTickPhase::ORDER` therefore stays five entries long, the commit of a
//!   frame still happens exactly once, and nothing here runs on its own.
//! * **The bridge is additive only.** [`NavStreamBridge::want`] returns the union of
//!   the caller's sectors and the navigation ones. It never drops, reorders or
//!   demotes a caller sector, so the observer's own cell — the one that stalls every
//!   mover when it is missing — cannot be crowded out by a navigation demand.
//! * **Every cap is checked before the first mutation.** The load table, the mount
//!   list of one frame, the failure ledger and the IO attempt counter are hard
//!   ceilings. A refusal is reported as a terminal [`NavStreamFailure`] instead of a
//!   silent wait, and a tile that reached a terminal failure is not retried until the
//!   host clears it.
//! * **Determinism is part of the contract.** Every iteration runs over
//!   [`BTreeMap`]/[`BTreeSet`], the priority order is written down, and the same call
//!   sequence produces the same [`NavStreamBridgeState`] field by field.
//!
//! # Why the priority order is what it is
//!
//! A navigation-promoted demand is a *real consumer*: a mover cannot leave a tile
//! whose grid is missing, so the tile is a hard functional dependency, not a guess.
//! That is exactly the difference between the driver's demand queue and its prefetch
//! queue, and the driver enforces it on its own: every demand outranks every prefetch
//! candidate, and an in-flight prefetch read is cancelled to free a submission slot
//! for a demand. The bridge therefore never has to outrank a prefetch candidate — it
//! only has to *enter the demand channel*, which is what it does.
//!
//! Inside the demand channel the driver ranks by lane, and the lane of a sector is
//! derived from its distance to the observer. The bridge mirrors that derivation in
//! [`NavStreamPriority::class_of`] so a host can report, inspect and test the priority
//! a navigation demand is about to receive:
//!
//! | class | score | who | why it is there |
//! |-------|-------|-----|-----------------|
//! | [`NavStreamPriority::Critical`] | 300 | the observer's own sector (`distance == 0`) | without it the frame has no ground under the camera; nothing may delay it |
//! | [`NavStreamPriority::Near`] | 200 | within `near_radius` of the observer | a mover standing next to the camera; ranks above any prefetch, below the camera's own cell |
//! | [`NavStreamPriority::Speculative`] | 100 | everything else the driver still demands | still a demand — it outranks every prefetch candidate — but it is the first to wait for capacity |
//!
//! The bridge never *assigns* a lane to the driver: the driver re-derives it from its
//! own `ObserverPose` every tick. Mirroring the rule here makes
//! the mapping auditable (`NavStreamPriority::rank` is asserted against the driver's
//! `StreamingLane::rank` whenever the `streaming_tick` feature is on) and gives the
//! bridge a total order for the *only* decisions it owns: which navigation tiles fit
//! the mount list of a frame and which ones wait.
//!
//! Anti-starvation stays where it belongs. The driver promotes every demand whose age
//! reaches its starvation deadline ahead of every younger one, which is the only
//! mechanism that lets the last navigation tile of a flood finish. The bridge must not
//! race that mechanism, so its own deadline is derived from it:
//! [`NavStreamConvergence`] states the worst case in the driver's own terms and
//! [`NavStreamBridgeConfig::with_deadline_at_least`] refuses to set a deadline below
//! it.
//!
//! # Convergence
//!
//! Let
//!
//! * `D` be the driver's starvation deadline, in ticks,
//! * `W` the number of sectors the caller demands on top of navigation's `n` tiles,
//! * `a` the reads the frame can actually admit per tick, that is the smallest of the
//!   submission budget, the shared admission pool divided by one read's cost and the
//!   frame budget's read ceiling,
//! * `c` the cells the frame can actually commit per tick, the smallest of the commit
//!   budget and the frame budget's commit ceiling.
//!
//! A navigation demand injected at tick `t0` is served no later than
//! `t0 + D + ceil((W + n) / a) + ceil((W + n) / c) + 2`. The `D` term is promotion: an
//! older demand outranks a younger one, so the tile cannot be served at all until it is
//! promoted. The two ceiling terms are the queue, split by the two ceilings it crosses.
//! The constant is one tick for the mount-to-demand hand-off and one for the
//! submit/complete/commit pipeline. The key observation that makes the queue term
//! bounded by the *set at injection* rather than by what arrives later is that a
//! promoted demand orders by raw age: a demand injected after it is strictly younger
//! and cannot overtake it. See [`NavStreamConvergence`] for the arithmetic in code and
//! `docs/nav_stream_bridge_zh.md` for the derivation.
//!
//! # Failure is a value, not a wait
//!
//! [`NavStreamFailure`] has one variant per way a bridged demand can end badly, and
//! every one of them is observable from the navigation side without polling an
//! internal: a full load table, an expired deadline (carrying the phase it stalled in
//! and the ceiling that blocked it last), a cancellation, and a tile whose reads keep
//! failing. Budget refusals are visible *immediately* through
//! [`NavStreamObservation::deferred`] instead of only at the deadline, and a demand
//! the driver merged with a caller demand of the same sector is booked as
//! [`NavStreamBridgeStats::merged_commits`], which is the dedup evidence.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::fmt;

use prism_world_stream::SectorId;
use prism_world_terrain::{CubeFace, TileKey};

use crate::NavHost;

/// Version of the navigation-to-streaming bridge contract.
pub const NAV_STREAM_BRIDGE_VERSION: u32 = 1;

/// Distance between two consecutive priority classes.
///
/// The step is the driver's own lane spacing: a class is one lane rank, so a class
/// score of `rank * step` can never be confused with a lane-local age bonus.
pub const NAV_STREAM_PRIORITY_STEP: u64 = 100;

/// Default load-table capacity.
pub const NAV_STREAM_DEFAULT_MAX_TILES: usize = 32;

/// Default mount list capacity of one frame.
pub const NAV_STREAM_DEFAULT_MOUNTS_PER_TICK: usize = 4;

/// Default deadline of one bridged load, in ticks.
///
/// Larger than [`NavStreamConvergence`]'s default bound so the bridge only ever
/// reports a deadline the driver really missed. See
/// [`NavStreamBridgeConfig::with_deadline_at_least`].
pub const NAV_STREAM_DEFAULT_DEADLINE_TICKS: u64 = 32;

/// Default failure-ledger capacity.
pub const NAV_STREAM_DEFAULT_MAX_FAILURES: usize = 32;

/// Default consecutive IO failures that turn a bridged load terminal.
pub const NAV_STREAM_DEFAULT_MAX_ATTEMPTS: u32 = 3;

/// Default near radius, matching the driver's own
/// `StreamingDemandRules::DEFAULT.near_radius`.
pub const NAV_STREAM_DEFAULT_NEAR_RADIUS: u64 = 1;

/// Sectors the navigation tiles map to, as a view of what is already resident.
///
/// A streaming driver only *refreshes* cells a host has already loaded, so the first
/// load of a tile's sector stays with the host. A bridge that handed an unmounted
/// sector to the driver would fail that frame's commit, so the bridge asks instead,
/// through [`NavStreamDemandSet::mounts`], and injects the sector only once the host
/// reports it here.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NavStreamMounted {
    sectors: Vec<SectorId>,
}

impl NavStreamMounted {
    /// Builds the view from a sector list of any order.
    #[must_use]
    pub fn new(sectors: &[SectorId]) -> Self {
        let mut owned: Vec<SectorId> = sectors.to_vec();
        owned.sort_unstable();
        owned.dedup();
        Self { sectors: owned }
    }

    /// Empty view, for a host that has mounted nothing yet.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            sectors: Vec::new(),
        }
    }

    /// Whether `sector` is resident.
    #[must_use]
    pub fn contains(&self, sector: SectorId) -> bool {
        self.sectors.binary_search(&sector).is_ok()
    }

    /// Number of resident sectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sectors.len()
    }

    /// Whether no sector is resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sectors.is_empty()
    }

    /// Resident sectors, ascending.
    #[must_use]
    pub fn sectors(&self) -> &[SectorId] {
        &self.sectors
    }
}

/// Priority class of one navigation-promoted demand.
///
/// The classes and their ranks mirror the driver's demand lanes one for one; see the
/// module documentation for why navigation belongs in the middle class.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NavStreamPriority {
    /// The observer's own sector: the frame has no ground without it.
    Critical,
    /// Within the near radius of the observer: a mover next to the camera.
    Near,
    /// Still a demand, but the first to wait for capacity.
    Speculative,
}

impl NavStreamPriority {
    /// Every class, most urgent first.
    pub const ALL: [Self; 3] = [Self::Critical, Self::Near, Self::Speculative];

    /// Numeric urgency rank; higher is more urgent.
    #[must_use]
    pub const fn rank(self) -> u64 {
        match self {
            Self::Critical => 3,
            Self::Near => 2,
            Self::Speculative => 1,
        }
    }

    /// Score of the class, in driver priority units.
    #[must_use]
    pub const fn score(self) -> u64 {
        self.rank() * NAV_STREAM_PRIORITY_STEP
    }

    /// Class of a sector at `distance` Chebyshev sectors from the observer.
    ///
    /// This is the driver's own `StreamingDemandRules::lane_for`, restated so the
    /// mapping exists without the `streaming_tick` feature.
    #[must_use]
    pub const fn class_of(distance: u64, near_radius: u64) -> Self {
        if distance == 0 {
            Self::Critical
        } else if distance <= near_radius {
            Self::Near
        } else {
            Self::Speculative
        }
    }

    /// Stable label, used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::Near => "near",
            Self::Speculative => "speculative",
        }
    }
}

/// Frame-budget dimension of a refusal, mirroring the driver's own enumeration.
///
/// The mirror exists so a failure report can name the ceiling that blocked a load
/// without this module depending on the `streaming_tick` feature. When the feature is
/// on, a test asserts the two enumerations agree variant for variant.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NavStreamWorkDimension {
    /// Weighted total of every dimension.
    Total,
    /// Reads submitted in the admission phase.
    Io,
    /// Payload bytes published by the commit.
    Bytes,
    /// Cells published by the commit.
    Cells,
    /// Tree stages admitted into the commit transaction.
    Trees,
    /// Physics contacts of the committed cells.
    Physics,
}

impl NavStreamWorkDimension {
    /// Every dimension, in the order the driver checks them.
    pub const ALL: [Self; 6] = [
        Self::Total,
        Self::Io,
        Self::Bytes,
        Self::Cells,
        Self::Trees,
        Self::Physics,
    ];

    /// Index of this dimension in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Total => 0,
            Self::Io => 1,
            Self::Bytes => 2,
            Self::Cells => 3,
            Self::Trees => 4,
            Self::Physics => 5,
        }
    }

    /// Stable label, used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Total => "total",
            Self::Io => "io",
            Self::Bytes => "bytes",
            Self::Cells => "cells",
            Self::Trees => "trees",
            Self::Physics => "physics",
        }
    }
}

/// Why a bridged demand could not make progress on the tick it was observed.
///
/// The variants mirror the driver's deferral causes one for one; a deferral is not a
/// failure, it is the ceiling the frame hit, and it is what a deadline report names.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NavStreamBlock {
    /// The IO provider rejected the submission, the poll or the payload.
    Io,
    /// The lane share ledger denied the bytes the read asked for.
    LaneShare,
    /// The completion named a sector that did not match its request.
    PayloadMismatch,
    /// A per-frame work budget could not fit the unit.
    FrameBudget(NavStreamWorkDimension),
    /// The shared admission pool had less credit than the request cost.
    SharedPool,
    /// The unified commit transaction failed; nothing of it was published.
    Commit,
}

impl NavStreamBlock {
    /// Stable label, used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Io => "io",
            Self::LaneShare => "lane-share",
            Self::PayloadMismatch => "payload-mismatch",
            Self::FrameBudget(_) => "frame-budget",
            Self::SharedPool => "shared-pool",
            Self::Commit => "commit",
        }
    }

    /// Frame dimension of a [`Self::FrameBudget`] refusal.
    #[must_use]
    pub const fn dimension(self) -> Option<NavStreamWorkDimension> {
        match self {
            Self::FrameBudget(dimension) => Some(dimension),
            _ => None,
        }
    }
}

/// State of one bridged load.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NavStreamLoadState {
    /// The tile's sector is not resident: the host must first-load it.
    MountPending,
    /// The sector is resident and part of the driver's demanded slice.
    Demanded,
    /// The driver has a read in flight for it.
    Submitted,
    /// The driver published it; the cells of the tile are current.
    Committed,
}

impl NavStreamLoadState {
    /// Stable label, used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MountPending => "mount-pending",
            Self::Demanded => "demanded",
            Self::Submitted => "submitted",
            Self::Committed => "committed",
        }
    }

    /// Whether the load has not reached [`Self::Committed`] yet.
    #[must_use]
    pub const fn is_pending(self) -> bool {
        !matches!(self, Self::Committed)
    }
}

/// Terminal verdict of one bridged load.
///
/// A failure is always reported to the navigation side: the tile leaves the load
/// table, the verdict is recorded in the failure ledger and returned by
/// [`NavStreamBridge::observe`], and the tile is not retried until
/// [`NavStreamBridge::clear_failure`] re-arms it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavStreamFailure {
    /// The load table was full; the tile was never registered.
    TableFull {
        /// Configured capacity.
        limit: usize,
    },
    /// The deadline expired before the load finished.
    Deadline {
        /// State the load was stuck in.
        phase: NavStreamLoadState,
        /// Configured deadline, in ticks.
        deadline_ticks: u64,
        /// Tick the deadline fired on.
        tick: u64,
        /// Last ceiling observed for this load, if any.
        last: Option<NavStreamBlock>,
    },
    /// Navigation stopped needing the tile before it was loaded.
    Cancelled {
        /// Tick the cancellation was observed on.
        tick: u64,
    },
    /// Consecutive IO failures reached the attempt cap.
    IoAttempts {
        /// Failures observed before the load went terminal.
        attempts: u32,
    },
}

impl NavStreamFailure {
    /// Stable label, used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TableFull { .. } => "table-full",
            Self::Deadline { .. } => "deadline",
            Self::Cancelled { .. } => "cancelled",
            Self::IoAttempts { .. } => "io-attempts",
        }
    }

    /// Tick the failure fired on, when it has one.
    #[must_use]
    pub const fn tick(self) -> Option<u64> {
        match self {
            Self::Deadline { tick, .. } | Self::Cancelled { tick } => Some(tick),
            Self::TableFull { .. } | Self::IoAttempts { .. } => None,
        }
    }

    /// Blocking ceiling the failure names, when it has one.
    #[must_use]
    pub const fn block(self) -> Option<NavStreamBlock> {
        match self {
            Self::Deadline { last, .. } => last,
            _ => None,
        }
    }
}

impl fmt::Display for NavStreamFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TableFull { limit } => {
                write!(formatter, "nav stream load table is full ({limit} tiles)")
            }
            Self::Deadline {
                phase,
                deadline_ticks,
                tick,
                last,
            } => {
                write!(
                    formatter,
                    "nav stream load still {} after {deadline_ticks} ticks (tick {tick})",
                    phase.label()
                )?;
                match last {
                    Some(block) => write!(formatter, ", last blocked by {}", block.label()),
                    None => formatter.write_str(", no ceiling observed"),
                }
            }
            Self::Cancelled { tick } => {
                write!(formatter, "nav stream load cancelled at tick {tick}")
            }
            Self::IoAttempts { attempts } => {
                write!(
                    formatter,
                    "nav stream load failed {attempts} times in a row"
                )
            }
        }
    }
}

impl core::error::Error for NavStreamFailure {}

/// One tile whose load failed, as reported in navigation order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamFailureRecord {
    tile: TileKey,
    failure: NavStreamFailure,
}

impl NavStreamFailureRecord {
    const fn new(tile: TileKey, failure: NavStreamFailure) -> Self {
        Self { tile, failure }
    }

    /// Tile the failure belongs to.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The verdict.
    #[must_use]
    pub const fn failure(self) -> NavStreamFailure {
        self.failure
    }
}

/// Observable record of one bridged load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamLoad {
    tile: TileKey,
    sector: SectorId,
    state: NavStreamLoadState,
    priority: NavStreamPriority,
    distance: u64,
    requests: usize,
    commits: u32,
    attempts: u32,
    blocks: u64,
    last_block: Option<NavStreamBlock>,
    first_tick: u64,
    last_tick: u64,
}

impl NavStreamLoad {
    const fn new(
        tile: TileKey,
        sector: SectorId,
        priority: NavStreamPriority,
        distance: u64,
        requests: usize,
        tick: u64,
    ) -> Self {
        Self {
            tile,
            sector,
            state: NavStreamLoadState::MountPending,
            priority,
            distance,
            requests,
            commits: 0,
            attempts: 0,
            blocks: 0,
            last_block: None,
            first_tick: tick,
            last_tick: tick,
        }
    }

    /// Tile this load serves.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// Sector the tile maps to.
    #[must_use]
    pub const fn sector(&self) -> SectorId {
        self.sector
    }

    /// Current state.
    #[must_use]
    pub const fn state(&self) -> NavStreamLoadState {
        self.state
    }

    /// Priority class at the last observation.
    #[must_use]
    pub const fn priority(&self) -> NavStreamPriority {
        self.priority
    }

    /// Chebyshev distance to the observer at the last observation.
    #[must_use]
    pub const fn distance(&self) -> u64 {
        self.distance
    }

    /// Queries navigation has asked for this tile while it was loading.
    #[must_use]
    pub const fn requests(&self) -> usize {
        self.requests
    }

    /// Commit events observed for this tile.
    #[must_use]
    pub const fn commits(&self) -> u32 {
        self.commits
    }

    /// Consecutive IO failures observed for this tile.
    #[must_use]
    pub const fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Deferrals observed for this tile.
    #[must_use]
    pub const fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Last ceiling observed for this tile.
    #[must_use]
    pub const fn last_block(&self) -> Option<NavStreamBlock> {
        self.last_block
    }

    /// Tick the load was registered on.
    #[must_use]
    pub const fn first_tick(&self) -> u64 {
        self.first_tick
    }

    /// Tick of the last observation.
    #[must_use]
    pub const fn last_tick(&self) -> u64 {
        self.last_tick
    }
}

/// One sector of the driver's demanded slice, added by the bridge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamInjection {
    tile: TileKey,
    sector: SectorId,
    priority: NavStreamPriority,
    distance: u64,
    requests: usize,
}

impl NavStreamInjection {
    const fn new(load: &NavStreamLoad) -> Self {
        Self {
            tile: load.tile,
            sector: load.sector,
            priority: load.priority,
            distance: load.distance,
            requests: load.requests,
        }
    }

    /// Tile the sector serves.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Injected sector.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        self.sector
    }

    /// Priority class the driver will derive for it.
    #[must_use]
    pub const fn priority(self) -> NavStreamPriority {
        self.priority
    }

    /// Distance to the observer the class was derived from.
    #[must_use]
    pub const fn distance(self) -> u64 {
        self.distance
    }

    /// Queries navigation has asked for the tile.
    #[must_use]
    pub const fn requests(self) -> usize {
        self.requests
    }
}

/// One sector the host has to first-load before the bridge can stream it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamMount {
    tile: TileKey,
    sector: SectorId,
    priority: NavStreamPriority,
    distance: u64,
}

impl NavStreamMount {
    const fn new(load: &NavStreamLoad) -> Self {
        Self {
            tile: load.tile,
            sector: load.sector,
            priority: load.priority,
            distance: load.distance,
        }
    }

    /// Tile that needs a first load.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Sector to mount through the host's own first-load path.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        self.sector
    }

    /// Priority class of the demand that follows the mount.
    #[must_use]
    pub const fn priority(self) -> NavStreamPriority {
        self.priority
    }

    /// Distance to the observer the class was derived from.
    #[must_use]
    pub const fn distance(self) -> u64 {
        self.distance
    }
}

/// One tile the bridge refused to register on this tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamRefusal {
    tile: TileKey,
    failure: NavStreamFailure,
}

impl NavStreamRefusal {
    const fn new(tile: TileKey, failure: NavStreamFailure) -> Self {
        Self { tile, failure }
    }

    /// Refused tile.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Why it was refused.
    #[must_use]
    pub const fn failure(self) -> NavStreamFailure {
        self.failure
    }
}

/// One frame's worth of bridged demand.
///
/// [`Self::sectors`] is exactly what the driver's tick takes: the caller's sectors
/// plus the navigation ones, ascending. Phase ① of the driver sorts its input into a
/// [`BTreeSet`] anyway, so the union is *equivalent* to handing the caller's slice over
/// with the navigation sectors appended — no caller demand is dropped, reordered in
/// effect or demoted.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NavStreamDemandSet {
    tick: u64,
    caller: usize,
    sectors: Vec<SectorId>,
    injected: Vec<NavStreamInjection>,
    mounts: Vec<NavStreamMount>,
    refusals: Vec<NavStreamRefusal>,
}

impl NavStreamDemandSet {
    /// Demanded slice to pass to the driver this frame, ascending.
    #[must_use]
    pub fn sectors(&self) -> &[SectorId] {
        &self.sectors
    }

    /// Sectors the bridge added, most urgent first.
    #[must_use]
    pub fn injected(&self) -> &[NavStreamInjection] {
        &self.injected
    }

    /// Sectors the host has to first-load, most urgent first.
    #[must_use]
    pub fn mounts(&self) -> &[NavStreamMount] {
        &self.mounts
    }

    /// Tiles the bridge refused to keep loading on this tick, in tile order.
    ///
    /// Both kinds of bad news land here, which is what keeps a stalled mover from
    /// waiting on a load nobody is going to finish: the terminal failures of loads that
    /// were already registered (a cancellation, an expired deadline) and the new tiles
    /// the load table could not take.
    #[must_use]
    pub fn refusals(&self) -> &[NavStreamRefusal] {
        &self.refusals
    }

    /// Tick the set was built for.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Sectors the caller demanded, before the bridge added any.
    #[must_use]
    pub const fn caller_count(&self) -> usize {
        self.caller
    }

    /// Number of sectors the bridge added.
    #[must_use]
    pub fn injected_count(&self) -> usize {
        self.injected.len()
    }

    /// Number of sectors the host has to first-load.
    #[must_use]
    pub fn mount_count(&self) -> usize {
        self.mounts.len()
    }

    /// Whether the bridge added no sector and asked for no mount.
    #[must_use]
    pub fn is_caller_only(&self) -> bool {
        self.injected.is_empty() && self.mounts.is_empty()
    }
}

/// One counted observation of a tick, as the driver reports it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavStreamEvent {
    /// The admission phase submitted a read for this sector.
    Submitted(SectorId),
    /// The commit phase published this sector.
    Committed(SectorId),
    /// A phase deferred this sector; `block` names the ceiling.
    Deferred {
        /// Deferred sector.
        sector: SectorId,
        /// Ceiling that refused it.
        block: NavStreamBlock,
    },
    /// The demand phase evicted this sector because it left the demanded slice.
    Evicted(SectorId),
}

impl NavStreamEvent {
    /// Sector the event is about.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        match self {
            Self::Submitted(sector) | Self::Committed(sector) | Self::Evicted(sector) => sector,
            Self::Deferred { sector, .. } => sector,
        }
    }
}

/// What one [`NavStreamBridge::observe`] call learnt.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NavStreamObservation {
    tick: u64,
    committed: Vec<TileKey>,
    failed: Vec<NavStreamFailureRecord>,
    deferred: usize,
    evicted: usize,
    ignored: usize,
    merged: u32,
}

impl NavStreamObservation {
    /// Tick observed.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Tiles whose cells the driver published: build their grids, then retry.
    #[must_use]
    pub fn committed(&self) -> &[TileKey] {
        &self.committed
    }

    /// Loads that reached a terminal failure on this tick.
    #[must_use]
    pub fn failed(&self) -> &[NavStreamFailureRecord] {
        &self.failed
    }

    /// Deferrals observed: the ceilings this frame hit, reported at once.
    #[must_use]
    pub const fn deferred(&self) -> usize {
        self.deferred
    }

    /// Demand evictions observed.
    #[must_use]
    pub const fn evicted(&self) -> usize {
        self.evicted
    }

    /// Events about sectors the bridge never injected.
    #[must_use]
    pub const fn ignored(&self) -> usize {
        self.ignored
    }

    /// Commits of a navigation tile that the caller's own demand caused.
    #[must_use]
    pub const fn merged(&self) -> u32 {
        self.merged
    }
}

/// Cumulative accounting of one bridge.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NavStreamBridgeStats {
    /// Last tick the bridge was stepped on.
    pub tick: u64,
    /// Loads in the table.
    pub loads: usize,
    /// Loads waiting for the host's first load.
    pub mount_pending: usize,
    /// Loads in the driver's demanded slice.
    pub demanded: usize,
    /// Loads with a read in flight.
    pub submitted: usize,
    /// Loads whose cells were published.
    pub committed: usize,
    /// Recorded failures.
    pub failures: usize,
    /// Sectors injected into a demanded slice, cumulatively.
    pub injected: u64,
    /// Sectors asked of the host's first-load path, cumulatively.
    pub mount_requests: u64,
    /// Tiles refused because the load table was full.
    pub refusals: u64,
    /// Failures that could not be recorded because the ledger was full.
    pub unreported: u64,
    /// Loads that ended because navigation no longer needed the tile.
    pub satisfactions: u64,
    /// Loads cancelled while still pending.
    pub cancellations: u64,
    /// Loads that hit their deadline.
    pub deadlines: u64,
    /// IO failures observed.
    pub io_failures: u64,
    /// Loads made terminal by the attempt cap.
    pub io_attempts: u64,
    /// Deferrals observed, across every ceiling.
    pub deferred: u64,
    /// Demand evictions observed.
    pub evictions: u64,
    /// Commits of a navigation tile owned by a caller demand.
    pub merged_commits: u64,
    /// Pending tiles skipped because their failure was not cleared yet.
    pub suppressed: u64,
    /// Loads that went back from demanded to waiting for a mount.
    pub demotions: u64,
    /// Navigation tiles that did not fit the mount list of a frame.
    pub displaced_mounts: u64,
    /// Events about sectors the bridge never injected.
    pub ignored_events: u64,
}

impl NavStreamBridgeStats {
    /// Loads that are registered but not committed.
    #[must_use]
    pub const fn pending_loads(&self) -> usize {
        self.mount_pending + self.demanded + self.submitted
    }
}

/// Every observable field of one bridge, for equality checks.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NavStreamBridgeState {
    /// Cumulative accounting.
    pub stats: NavStreamBridgeStats,
    /// Loads, in tile order.
    pub loads: Vec<NavStreamLoad>,
    /// Failure ledger, in tile order.
    pub failures: Vec<NavStreamFailureRecord>,
}

/// Worst case a bridged demand can take, in the driver's own terms.
///
/// The bound has exactly three terms plus the constant two ticks everybody forgets:
///
/// * [`Self::promotion_ticks`] — the driver's starvation deadline. Until a demand is
///   promoted it loses to every older demand, and immediately after promotion it
///   orders by raw age, so a demand injected later can never overtake it.
/// * [`Self::admission_ticks`] — `ceil((W + n) / a)`: the read queue, divided by the
///   reads a frame can actually admit.
/// * [`Self::commit_ticks`] — `ceil((W + n) / c)`: the commit queue, divided by the
///   cells a frame can actually commit.
/// * [`Self::slack_ticks`] — the mount-to-demand hand-off plus the
///   submit/complete/commit pipeline.
///
/// A zero `admissions_per_tick` or `commits_per_tick` means the frame can never serve
/// the demand; [`Self::new`] then reports `None` instead of a finite promise, and the
/// bridge fails the load closed at its deadline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamConvergence {
    promotion_ticks: u64,
    admission_ticks: u64,
    commit_ticks: u64,
    slack_ticks: u64,
}

impl NavStreamConvergence {
    /// Ticks nobody can avoid: the mount hand-off and one pipeline round.
    pub const SLACK_TICKS: u64 = 2;

    /// Builds the bound, or `None` when a per-tick capacity is zero.
    #[must_use]
    pub const fn new(
        starvation_deadline: u64,
        competing: usize,
        nav_tiles: usize,
        admissions_per_tick: usize,
        commits_per_tick: usize,
    ) -> Option<Self> {
        if admissions_per_tick == 0 || commits_per_tick == 0 {
            return None;
        }
        let queued = competing.saturating_add(nav_tiles);
        let admission_ticks = divide_ceil(queued, admissions_per_tick);
        let commit_ticks = divide_ceil(queued, commits_per_tick);
        Some(Self {
            promotion_ticks: starvation_deadline,
            admission_ticks,
            commit_ticks,
            slack_ticks: Self::SLACK_TICKS,
        })
    }

    /// The driver's starvation deadline.
    #[must_use]
    pub const fn promotion_ticks(self) -> u64 {
        self.promotion_ticks
    }

    /// Ticks the read queue needs.
    #[must_use]
    pub const fn admission_ticks(self) -> u64 {
        self.admission_ticks
    }

    /// Ticks the commit queue needs.
    #[must_use]
    pub const fn commit_ticks(self) -> u64 {
        self.commit_ticks
    }

    /// Fixed slack of the hand-off and the pipeline.
    #[must_use]
    pub const fn slack_ticks(self) -> u64 {
        self.slack_ticks
    }

    /// Sum of the four terms.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.promotion_ticks
            .saturating_add(self.admission_ticks)
            .saturating_add(self.commit_ticks)
            .saturating_add(self.slack_ticks)
    }
}

/// Ceiling division, saturating instead of overflowing.
const fn divide_ceil(numerator: usize, denominator: usize) -> u64 {
    if denominator == 0 {
        return u64::MAX;
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let whole = quotient as u64;
    if remainder == 0 {
        whole
    } else {
        whole.saturating_add(1)
    }
}

/// Budgets and rules of one bridge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavStreamBridgeConfig {
    /// Maximum loads registered at once.
    pub max_tiles: usize,
    /// Maximum sectors asked of the host's first-load path in one frame.
    pub max_mounts_per_tick: usize,
    /// Maximum recorded failures.
    pub max_failures: usize,
    /// Consecutive IO failures that turn a load terminal.
    pub max_attempts: u32,
    /// Deadline of one load, in ticks.
    pub deadline_ticks: u64,
    /// Near radius the priority class is derived with.
    pub near_radius: u64,
}

impl NavStreamBridgeConfig {
    /// One copy of the default rules with the two headline budgets set.
    #[must_use]
    pub const fn new(max_tiles: usize, deadline_ticks: u64) -> Self {
        Self {
            max_tiles,
            max_mounts_per_tick: NAV_STREAM_DEFAULT_MOUNTS_PER_TICK,
            max_failures: NAV_STREAM_DEFAULT_MAX_FAILURES,
            max_attempts: NAV_STREAM_DEFAULT_MAX_ATTEMPTS,
            deadline_ticks,
            near_radius: NAV_STREAM_DEFAULT_NEAR_RADIUS,
        }
    }

    /// Replaces the mount list capacity of one frame.
    #[must_use]
    pub const fn with_mounts_per_tick(mut self, max_mounts_per_tick: usize) -> Self {
        self.max_mounts_per_tick = max_mounts_per_tick;
        self
    }

    /// Replaces the failure-ledger capacity.
    #[must_use]
    pub const fn with_failures(mut self, max_failures: usize) -> Self {
        self.max_failures = max_failures;
        self
    }

    /// Replaces the IO attempt cap.
    #[must_use]
    pub const fn with_attempts(mut self, max_attempts: u32) -> Self {
        self.max_attempts = max_attempts;
        self
    }

    /// Replaces the near radius the priority class is derived with.
    #[must_use]
    pub const fn with_near_radius(mut self, near_radius: u64) -> Self {
        self.near_radius = near_radius;
        self
    }

    /// Raises the deadline to at least `bound`.
    ///
    /// A deadline below the driver's own worst case would turn a demand the driver
    /// was about to serve into a terminal failure, so a host derives the bound from
    /// its streaming config ([`NavStreamConvergence::new`]) and raises the bridge's
    /// deadline with it. A deadline above the bound is kept: a host may want more
    /// slack, never less.
    #[must_use]
    pub const fn with_deadline_at_least(mut self, bound: NavStreamConvergence) -> Self {
        let total = bound.total();
        if total > self.deadline_ticks {
            self.deadline_ticks = total;
        }
        self
    }

    /// Whether every budget is usable.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.max_tiles > 0
            && self.max_mounts_per_tick > 0
            && self.max_failures > 0
            && self.max_attempts > 0
            && self.deadline_ticks > 0
    }
}

impl Default for NavStreamBridgeConfig {
    fn default() -> Self {
        Self::new(
            NAV_STREAM_DEFAULT_MAX_TILES,
            NAV_STREAM_DEFAULT_DEADLINE_TICKS,
        )
    }
}

/// Failure of a bridge construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavStreamBridgeError {
    /// At least one configured budget is zero.
    BudgetInvalid,
}

impl fmt::Display for NavStreamBridgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetInvalid => formatter.write_str("nav stream bridge budget has a zero field"),
        }
    }
}

impl core::error::Error for NavStreamBridgeError {}

/// Sector a navigation tile maps to.
///
/// The mapping is a bijection, and the cube face becomes the sector's `Z`:
///
/// | tile | sector |
/// |------|--------|
/// | face | `z = face.index()` |
/// | level | `level` |
/// | x | `x` |
/// | y | `y` |
///
/// Keeping the face in its own axis is what makes the driver's Chebyshev distance
/// usable: two tiles that are adjacent across a face seam differ by one in exactly one
/// axis, so a neighbour of the observer is still one sector away instead of being
/// folded onto the same coordinate as an unrelated tile of another face. Folding the
/// face into `x` or `y` would do the opposite — it would make two tiles that share an
/// in-face coordinate look adjacent.
#[must_use]
pub const fn nav_stream_sector(tile: TileKey) -> SectorId {
    SectorId::new(
        tile.level(),
        tile.x() as i64,
        tile.y() as i64,
        tile.face().index() as i64,
    )
}

/// Tile an already mapped sector belongs to.
///
/// `None` when the sector was not produced by [`nav_stream_sector`]: a negative or
/// out-of-range coordinate, or a `Z` outside the six cube faces.
#[must_use]
pub fn nav_stream_tile(sector: SectorId) -> Option<TileKey> {
    let face = usize::try_from(sector.z).ok()?;
    let face = CubeFace::ALL.get(face).copied()?;
    let x = u32::try_from(sector.x).ok()?;
    let y = u32::try_from(sector.y).ok()?;
    TileKey::new(face, sector.level, x, y).ok()
}

/// One streaming bridge: the load table, the failure ledger and its budgets.
///
/// See the module documentation for the contract; [`Self::want`] is the only writer of
/// the load table and [`Self::observe`] the only writer of the state machine.
#[derive(Clone, Debug)]
pub struct NavStreamBridge {
    config: NavStreamBridgeConfig,
    loads: BTreeMap<TileKey, NavStreamLoad>,
    by_sector: BTreeMap<SectorId, TileKey>,
    failures: BTreeMap<TileKey, NavStreamFailure>,
    injected_last: BTreeSet<SectorId>,
    tick: u64,
    counters: NavStreamBridgeStats,
}

impl NavStreamBridge {
    /// Builds a bridge from its budgets.
    ///
    /// # Errors
    ///
    /// [`NavStreamBridgeError::BudgetInvalid`] when a budget is zero; nothing is
    /// allocated in that case.
    pub fn new(config: NavStreamBridgeConfig) -> Result<Self, NavStreamBridgeError> {
        if !config.is_valid() {
            return Err(NavStreamBridgeError::BudgetInvalid);
        }
        Ok(Self {
            config,
            loads: BTreeMap::new(),
            by_sector: BTreeMap::new(),
            failures: BTreeMap::new(),
            injected_last: BTreeSet::new(),
            tick: 0,
            counters: NavStreamBridgeStats::default(),
        })
    }

    /// Budgets in force.
    #[must_use]
    pub const fn config(&self) -> NavStreamBridgeConfig {
        self.config
    }

    /// Replaces the budgets; takes effect on the next [`Self::want`].
    ///
    /// A smaller `max_tiles` or `max_failures` never drops an existing entry: the
    /// ceilings are checked before an insertion, so the existing state stays a valid
    /// (if tighter) table until the next tick resolves it.
    pub fn set_config(
        &mut self,
        config: NavStreamBridgeConfig,
    ) -> Result<(), NavStreamBridgeError> {
        if !config.is_valid() {
            return Err(NavStreamBridgeError::BudgetInvalid);
        }
        self.config = config;
        Ok(())
    }

    /// Sector a tile maps to under this bridge's rules.
    #[must_use]
    pub const fn sector_of(&self, tile: TileKey) -> SectorId {
        nav_stream_sector(tile)
    }

    /// Cumulative accounting.
    #[must_use]
    pub fn stats(&self) -> NavStreamBridgeStats {
        let mut stats = self.counters;
        stats.tick = self.tick;
        stats.loads = self.loads.len();
        stats.failures = self.failures.len();
        stats.mount_pending = 0;
        stats.demanded = 0;
        stats.submitted = 0;
        stats.committed = 0;
        for load in self.loads.values() {
            match load.state {
                NavStreamLoadState::MountPending => stats.mount_pending += 1,
                NavStreamLoadState::Demanded => stats.demanded += 1,
                NavStreamLoadState::Submitted => stats.submitted += 1,
                NavStreamLoadState::Committed => stats.committed += 1,
            }
        }
        stats
    }

    /// Every load, in tile order.
    #[must_use]
    pub fn loads(&self) -> Vec<NavStreamLoad> {
        self.loads.values().copied().collect()
    }

    /// One tile's load, if registered.
    #[must_use]
    pub fn load(&self, tile: TileKey) -> Option<NavStreamLoad> {
        self.loads.get(&tile).copied()
    }

    /// Every recorded failure, in tile order.
    #[must_use]
    pub fn failures(&self) -> Vec<NavStreamFailureRecord> {
        self.failures
            .iter()
            .map(|(tile, failure)| NavStreamFailureRecord::new(*tile, *failure))
            .collect()
    }

    /// One tile's failure, if recorded.
    #[must_use]
    pub fn failure(&self, tile: TileKey) -> Option<NavStreamFailure> {
        self.failures.get(&tile).copied()
    }

    /// Every observable field, for equality checks.
    #[must_use]
    pub fn state(&self) -> NavStreamBridgeState {
        let mut state = NavStreamBridgeState {
            stats: self.stats(),
            loads: self.loads(),
            failures: self.failures(),
        };
        state.stats.tick = self.tick;
        state
    }

    /// Builds one frame's demanded slice from the navigation demand.
    ///
    /// `input.caller` is what the host would have demanded without this bridge; the
    /// returned set contains it unchanged, plus every navigation sector whose cell is
    /// mounted, and a mount list for the tiles whose cell is not. Tiles that would
    /// exceed the load table are refused here and reported in
    /// [`NavStreamDemandSet::refusals`] — the navigation side learns about the refusal
    /// on this tick, not at the deadline.
    pub fn want(&mut self, nav: &NavHost, input: NavStreamTickInput<'_>) -> NavStreamDemandSet {
        let tick = self.tick.max(input.tick);
        self.tick = tick;
        let pending = nav.pending_demands();
        let pending_set: BTreeSet<TileKey> = pending.iter().copied().collect();

        let mut injected: Vec<NavStreamInjection> = Vec::new();
        let mut mounts: Vec<NavStreamMount> = Vec::new();
        // Every tile the bridge refuses to keep loading on this tick: the terminal
        // failures of registered loads first, then the new tiles the table could not
        // take. One list, one place for the navigation side to look.
        let mut refusals: Vec<NavStreamRefusal> = self.release_stale(&pending_set, tick);
        refusals.extend(self.expire(tick));
        let caller: BTreeSet<SectorId> = input.caller.iter().copied().collect();
        let mut sectors: BTreeSet<SectorId> = caller.clone();

        for tile in pending {
            if !self.loads.contains_key(&tile) {
                if self.failures.contains_key(&tile) {
                    self.counters.suppressed = self.counters.suppressed.saturating_add(1);
                    continue;
                }
                if self.loads.len() >= self.config.max_tiles {
                    self.counters.refusals = self.counters.refusals.saturating_add(1);
                    let failure = NavStreamFailure::TableFull {
                        limit: self.config.max_tiles,
                    };
                    if !self.record(tile, failure) {
                        self.counters.unreported = self.counters.unreported.saturating_add(1);
                    }
                    refusals.push(NavStreamRefusal::new(tile, failure));
                    continue;
                }
                let sector = nav_stream_sector(tile);
                let distance = sector.distance(input.observer);
                let priority = NavStreamPriority::class_of(distance, self.config.near_radius);
                let requests = nav.demand(tile).map_or(1, |demand| demand.requests());
                self.loads.insert(
                    tile,
                    NavStreamLoad::new(tile, sector, priority, distance, requests, tick),
                );
                self.by_sector.insert(sector, tile);
            }
            let mounted = input.mounted.contains(nav_stream_sector(tile));
            let Some(load) = self.loads.get_mut(&tile) else {
                continue;
            };
            // The observer may have moved since the previous tick, so the class is
            // re-derived every tick instead of being frozen at registration.
            load.distance = load.sector.distance(input.observer);
            load.priority = NavStreamPriority::class_of(load.distance, self.config.near_radius);
            load.last_tick = tick;
            let requests = nav
                .demand(tile)
                .map_or(load.requests, |demand| demand.requests());
            load.requests = load.requests.max(requests);
            if load.state == NavStreamLoadState::Committed {
                // The cells are current and the driver dropped the sector from its own
                // table; re-injecting it would read the whole cell again.
                continue;
            }
            if mounted {
                if load.state == NavStreamLoadState::MountPending {
                    load.state = NavStreamLoadState::Demanded;
                }
                // A caller sector already covers the same demand. Injecting it again
                // would change nothing — phase ① de-duplicates its input — but the
                // commit would then look like the bridge's own, and the dedup evidence
                // would be lost. Leaving it out is what makes
                // [`NavStreamObservation::merged`] mean something.
                if !caller.contains(&load.sector) {
                    injected.push(NavStreamInjection::new(load));
                }
            } else {
                if load.state != NavStreamLoadState::MountPending {
                    load.state = NavStreamLoadState::MountPending;
                    self.counters.demotions = self.counters.demotions.saturating_add(1);
                }
                mounts.push(NavStreamMount::new(load));
            }
        }

        // Most urgent first: the class of the demand, then the distance within it, then
        // the sector. The order decides which tiles fit the mount list of this frame.
        injected.sort_by(priority_order_injection);
        mounts.sort_by(priority_order_mount);
        if mounts.len() > self.config.max_mounts_per_tick {
            let displaced = mounts.len() - self.config.max_mounts_per_tick;
            self.counters.displaced_mounts = self
                .counters
                .displaced_mounts
                .saturating_add(displaced as u64);
            mounts.truncate(self.config.max_mounts_per_tick);
        }

        self.counters.injected = self.counters.injected.saturating_add(injected.len() as u64);
        self.counters.mount_requests = self
            .counters
            .mount_requests
            .saturating_add(mounts.len() as u64);
        self.injected_last = injected.iter().map(|entry| entry.sector).collect();
        sectors.extend(self.injected_last.iter().copied());

        NavStreamDemandSet {
            tick,
            caller: input.caller.len(),
            sectors: sectors.into_iter().collect(),
            injected,
            mounts,
            refusals,
        }
    }

    /// Folds one frame's driver report into the load table.
    ///
    /// Call this with the events of tick `N` *before* [`Self::want`] for tick `N + 1`:
    /// the commit event is what stops the sector from being demanded again, and a
    /// bridge that skips it reads the cell a second time.
    ///
    /// Loads that fail terminally on this tick are removed from the table and reported
    /// in [`NavStreamObservation::failed`].
    pub fn observe(&mut self, tick: u64, events: &[NavStreamEvent]) -> NavStreamObservation {
        self.tick = self.tick.max(tick);
        let mut observation = NavStreamObservation {
            tick: self.tick,
            ..NavStreamObservation::default()
        };
        let mut terminal: Vec<(TileKey, NavStreamFailure)> = Vec::new();
        for event in events {
            let sector = event.sector();
            let Some(&tile) = self.by_sector.get(&sector) else {
                observation.ignored += 1;
                self.counters.ignored_events = self.counters.ignored_events.saturating_add(1);
                continue;
            };
            match event {
                NavStreamEvent::Submitted(_) => {
                    if let Some(load) = self.loads.get_mut(&tile) {
                        load.last_tick = self.tick;
                        if load.state == NavStreamLoadState::Demanded {
                            load.state = NavStreamLoadState::Submitted;
                        }
                    }
                }
                NavStreamEvent::Committed(_) => {
                    let merged = !self.injected_last.contains(&sector);
                    if let Some(load) = self.loads.get_mut(&tile) {
                        load.last_tick = self.tick;
                        if load.state != NavStreamLoadState::Committed {
                            load.state = NavStreamLoadState::Committed;
                            load.commits = load.commits.saturating_add(1);
                        }
                    }
                    if merged {
                        observation.merged = observation.merged.saturating_add(1);
                        self.counters.merged_commits =
                            self.counters.merged_commits.saturating_add(1);
                    }
                    observation.committed.push(tile);
                }
                NavStreamEvent::Deferred { block, .. } => {
                    observation.deferred += 1;
                    self.counters.deferred = self.counters.deferred.saturating_add(1);
                    let mut attempts = 0;
                    if let Some(load) = self.loads.get_mut(&tile) {
                        load.last_tick = self.tick;
                        load.blocks = load.blocks.saturating_add(1);
                        load.last_block = Some(*block);
                        if *block == NavStreamBlock::Io {
                            load.attempts = load.attempts.saturating_add(1);
                            attempts = load.attempts;
                        }
                    }
                    if *block == NavStreamBlock::Io {
                        self.counters.io_failures = self.counters.io_failures.saturating_add(1);
                        if attempts >= self.config.max_attempts {
                            terminal.push((tile, NavStreamFailure::IoAttempts { attempts }));
                        }
                    }
                }
                NavStreamEvent::Evicted(_) => {
                    observation.evicted += 1;
                    self.counters.evictions = self.counters.evictions.saturating_add(1);
                    if let Some(load) = self.loads.get_mut(&tile) {
                        load.last_tick = self.tick;
                        // The driver forgot the sector; the next slice re-registers it.
                        if load.state == NavStreamLoadState::Submitted {
                            load.state = NavStreamLoadState::Demanded;
                        }
                    }
                }
            }
        }
        for (tile, failure) in terminal {
            if matches!(failure, NavStreamFailure::IoAttempts { .. }) {
                self.counters.io_attempts = self.counters.io_attempts.saturating_add(1);
            }
            if self.remove(tile, failure) {
                observation
                    .failed
                    .push(NavStreamFailureRecord::new(tile, failure));
            }
        }
        observation
    }

    /// Cancels one tile's load, reporting it to the navigation side.
    ///
    /// Returns whether the tile was registered. A cancelled load is removed and booked
    /// as [`NavStreamFailure::Cancelled`], so the mover that asked for the tile sees a
    /// verdict instead of a demand that never completes.
    pub fn cancel(&mut self, tile: TileKey, tick: u64) -> bool {
        let tick = self.tick.max(tick);
        self.tick = tick;
        if !self.loads.contains_key(&tile) {
            return false;
        }
        let failure = NavStreamFailure::Cancelled { tick };
        self.counters.cancellations = self.counters.cancellations.saturating_add(1);
        self.remove(tile, failure)
    }

    /// Clears one tile's failure so a later [`Self::want`] may retry it.
    pub fn clear_failure(&mut self, tile: TileKey) -> bool {
        self.failures.remove(&tile).is_some()
    }

    /// Clears every recorded failure, returning how many were dropped.
    pub fn clear_failures(&mut self) -> usize {
        let count = self.failures.len();
        self.failures.clear();
        count
    }

    /// Drops every load whose tile navigation no longer wants.
    fn release_stale(&mut self, pending: &BTreeSet<TileKey>, tick: u64) -> Vec<NavStreamRefusal> {
        let mut refused: Vec<NavStreamRefusal> = Vec::new();
        let stale: Vec<TileKey> = self
            .loads
            .keys()
            .filter(|tile| !pending.contains(tile))
            .copied()
            .collect();
        for tile in stale {
            let Some(load) = self.loads.get(&tile).copied() else {
                continue;
            };
            if load.state == NavStreamLoadState::Committed {
                self.counters.satisfactions = self.counters.satisfactions.saturating_add(1);
                self.forget(tile);
            } else {
                self.counters.cancellations = self.counters.cancellations.saturating_add(1);
                let failure = NavStreamFailure::Cancelled { tick };
                if self.remove(tile, failure) {
                    refused.push(NavStreamRefusal::new(tile, failure));
                }
            }
        }
        refused
    }

    /// Fails every load that outlived its deadline.
    fn expire(&mut self, tick: u64) -> Vec<NavStreamRefusal> {
        let mut refused: Vec<NavStreamRefusal> = Vec::new();
        let deadline = self.config.deadline_ticks;
        let expired: Vec<(TileKey, NavStreamLoadState, Option<NavStreamBlock>)> = self
            .loads
            .values()
            .filter(|load| tick.saturating_sub(load.first_tick) >= deadline)
            .map(|load| (load.tile, load.state, load.last_block))
            .collect();
        for (tile, phase, last) in expired {
            self.counters.deadlines = self.counters.deadlines.saturating_add(1);
            let failure = NavStreamFailure::Deadline {
                phase,
                deadline_ticks: deadline,
                tick,
                last,
            };
            if self.remove(tile, failure) {
                refused.push(NavStreamRefusal::new(tile, failure));
            }
        }
        refused
    }

    /// Removes one load and records its failure, returning whether it was recorded.
    fn remove(&mut self, tile: TileKey, failure: NavStreamFailure) -> bool {
        if !self.loads.contains_key(&tile) {
            return false;
        }
        self.forget(tile);
        self.record(tile, failure)
    }

    /// Drops one load without recording anything.
    fn forget(&mut self, tile: TileKey) {
        if let Some(load) = self.loads.remove(&tile) {
            self.by_sector.remove(&load.sector);
        }
    }

    /// Records one failure if the ledger has room; the check precedes the write.
    fn record(&mut self, tile: TileKey, failure: NavStreamFailure) -> bool {
        if !self.failures.contains_key(&tile) && self.failures.len() >= self.config.max_failures {
            return false;
        }
        self.failures.insert(tile, failure);
        true
    }
}

/// Total order of the mount and injection lists: class, then distance, then sector.
///
/// The class is reversed because iteration order is most-urgent-first, while the
/// sector stays ascending so two entries that tie on both class and distance — which
/// only happens across faces, since the face is the sector's `Z` — still come out in a
/// stable, reproducible order.
fn priority_order(
    a: (NavStreamPriority, u64, SectorId),
    b: (NavStreamPriority, u64, SectorId),
) -> core::cmp::Ordering {
    (core::cmp::Reverse(a.0.rank()), a.1, a.2).cmp(&(core::cmp::Reverse(b.0.rank()), b.1, b.2))
}

fn priority_order_injection(a: &NavStreamInjection, b: &NavStreamInjection) -> core::cmp::Ordering {
    priority_order(
        (a.priority(), a.distance(), a.sector()),
        (b.priority(), b.distance(), b.sector()),
    )
}

fn priority_order_mount(a: &NavStreamMount, b: &NavStreamMount) -> core::cmp::Ordering {
    priority_order(
        (a.priority(), a.distance(), a.sector()),
        (b.priority(), b.distance(), b.sector()),
    )
}

/// One frame's bridge inputs.
#[derive(Clone, Copy, Debug)]
pub struct NavStreamTickInput<'a> {
    /// One-based tick index the driver will report for this frame.
    pub tick: u64,
    /// Sector the driver will derive lanes from.
    ///
    /// This must be the observer's own sector — the one the driver puts in its
    /// `ObserverPose` — because the bridge mirrors the lane derivation from it.
    pub observer: SectorId,
    /// Sectors the host would demand without this bridge.
    pub caller: &'a [SectorId],
    /// Sectors the host has already first-loaded.
    pub mounted: &'a NavStreamMounted,
}

impl<'a> NavStreamTickInput<'a> {
    /// Builds one frame's inputs.
    #[must_use]
    pub const fn new(
        tick: u64,
        observer: SectorId,
        caller: &'a [SectorId],
        mounted: &'a NavStreamMounted,
    ) -> Self {
        Self {
            tick,
            observer,
            caller,
            mounted,
        }
    }
}

/// Adapts the driver's own report to this bridge, when the driver is compiled in.
///
/// Nothing in this module computes a lane, a budget or a deferral by hand: every value
/// the bridge stores comes from the driver's [`StreamingTickStats`], and the mirrors
/// below are pure functions of the driver's enumerations. The `streaming_tick` feature
/// is what makes this block reachable, exactly as it is what makes the driver reachable
/// in the first place; without it the bridge still works on the enumerated contract.
#[cfg(feature = "streaming_tick")]
mod streaming_adapter {
    use alloc::vec::Vec;

    use prism_world::{
        StreamingDeferralCause, StreamingLane, StreamingTickPhase, StreamingTickStats,
        StreamingWorkDimension,
    };

    use super::{
        NavStreamBlock, NavStreamBridge, NavStreamEvent, NavStreamObservation, NavStreamPriority,
        NavStreamWorkDimension,
    };

    /// Priority class the driver derives for `lane`.
    ///
    /// This is the mirror the module documentation promises: the driver's lane rank and
    /// the class score agree, so a host can report the class of a navigation demand
    /// without asking the driver.
    #[must_use]
    pub const fn nav_stream_class_of_lane(lane: StreamingLane) -> NavStreamPriority {
        match lane {
            StreamingLane::Critical => NavStreamPriority::Critical,
            StreamingLane::Near => NavStreamPriority::Near,
            StreamingLane::Speculative => NavStreamPriority::Speculative,
        }
    }

    /// Lane the driver derives for `class`.
    #[must_use]
    pub const fn nav_stream_lane(class: NavStreamPriority) -> StreamingLane {
        match class {
            NavStreamPriority::Critical => StreamingLane::Critical,
            NavStreamPriority::Near => StreamingLane::Near,
            NavStreamPriority::Speculative => StreamingLane::Speculative,
        }
    }

    /// Frame dimension that mirrors `dimension`.
    #[must_use]
    pub const fn nav_stream_dimension(dimension: StreamingWorkDimension) -> NavStreamWorkDimension {
        match dimension {
            StreamingWorkDimension::Total => NavStreamWorkDimension::Total,
            StreamingWorkDimension::Io => NavStreamWorkDimension::Io,
            StreamingWorkDimension::Bytes => NavStreamWorkDimension::Bytes,
            StreamingWorkDimension::Cells => NavStreamWorkDimension::Cells,
            StreamingWorkDimension::Trees => NavStreamWorkDimension::Trees,
            StreamingWorkDimension::Physics => NavStreamWorkDimension::Physics,
        }
    }

    /// Ceiling a deferral cause names.
    ///
    /// The mapping is total on purpose: every way the driver can defer a sector has a
    /// name on the navigation side, so a stalled load can always report *what* blocked
    /// it instead of only *that* it is stalled.
    #[must_use]
    pub const fn nav_stream_block(cause: StreamingDeferralCause) -> NavStreamBlock {
        match cause {
            StreamingDeferralCause::Provider => NavStreamBlock::Io,
            StreamingDeferralCause::LaneShare => NavStreamBlock::LaneShare,
            StreamingDeferralCause::PayloadMismatch => NavStreamBlock::PayloadMismatch,
            StreamingDeferralCause::FrameBudget(dimension) => {
                NavStreamBlock::FrameBudget(nav_stream_dimension(dimension))
            }
            StreamingDeferralCause::SharedPool => NavStreamBlock::SharedPool,
            StreamingDeferralCause::Commit => NavStreamBlock::Commit,
        }
    }

    /// Whether the frame kept the five-phase order.
    ///
    /// A host can evaluate this on every frame and treat `false` as a contract
    /// violation: the bridge relies on the commit being the fourth phase and the only
    /// one that publishes, so a driver that reordered its phases would invalidate every
    /// convergence bound in this module.
    #[must_use]
    pub fn nav_stream_phases_intact(stats: &StreamingTickStats) -> bool {
        stats.phases == StreamingTickPhase::ORDER
    }

    /// This frame's events, in an order the state machine can fold in one pass.
    ///
    /// Deferrals come first, then submissions, then evictions, and commits last: a cell
    /// is submitted in the admission phase and published in the commit phase of the
    /// same or a later frame, so the commit is the last word about a sector and must not
    /// be overwritten by a later downgrade. Events about sectors the bridge never
    /// injected are not filtered here — [`NavStreamBridge::observe`] counts them, which
    /// is what makes "the driver only did what the bridge asked" observable.
    #[must_use]
    pub fn nav_stream_events(stats: &StreamingTickStats) -> Vec<NavStreamEvent> {
        let mut events: Vec<NavStreamEvent> = Vec::new();
        for deferral in &stats.deferrals {
            events.push(NavStreamEvent::Deferred {
                sector: deferral.sector,
                block: nav_stream_block(deferral.cause),
            });
        }
        for sector in &stats.submitted {
            events.push(NavStreamEvent::Submitted(*sector));
        }
        for sector in &stats.evicted {
            events.push(NavStreamEvent::Evicted(*sector));
        }
        for sector in &stats.committed {
            events.push(NavStreamEvent::Committed(*sector));
        }
        events
    }

    /// Folds one frame of the real driver into the bridge.
    ///
    /// Call this with the stats of tick `N` and then [`NavStreamBridge::want`] for tick
    /// `N + 1`; the report of the frame is what stops a committed sector from being
    /// demanded again, and a bridge that skipped it would read the whole cell twice.
    pub fn nav_stream_observe(
        bridge: &mut NavStreamBridge,
        stats: &StreamingTickStats,
    ) -> NavStreamObservation {
        let events = nav_stream_events(stats);
        bridge.observe(stats.tick, &events)
    }
}

#[cfg(feature = "streaming_tick")]
pub use streaming_adapter::{
    nav_stream_block, nav_stream_class_of_lane, nav_stream_dimension, nav_stream_events,
    nav_stream_lane, nav_stream_observe, nav_stream_phases_intact,
};
