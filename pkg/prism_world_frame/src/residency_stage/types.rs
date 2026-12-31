//! The pure data interface of the frame's residency stage.
//!
//! Nothing here names an engine subsystem. `prism_world_frame` sits *below*
//! `prism_world_runtime` in the dependency graph, so the HLOD provider binds
//! itself to [`ResidencyBackend`] from its own crate; this module only fixes the
//! seam (keys, handles, demands, ceilings, read-back) that both sides agree on.
//! `docs/residency_stage_design_zh.md` records why the seam is data-only.

use alloc::vec::Vec;

use crate::traits::WorldFrameStageError;

/// Identity of one resident payload: a cluster's level asset.
///
/// The pair is the whole identity, because the same level of two clusters is two
/// payloads and one cluster's two levels are two payloads. `cluster` is ordered
/// before `level` in the derived [`Ord`], which is the total order the stage
/// sorts every plan by.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResidencyKey {
    cluster: u64,
    level: u32,
}

impl ResidencyKey {
    /// Names the `level` payload of `cluster`.
    pub const fn new(cluster: u64, level: u32) -> Self {
        Self { cluster, level }
    }

    /// The cluster this payload belongs to.
    pub const fn cluster(self) -> u64 {
        self.cluster
    }

    /// The level of the cluster this payload renders.
    pub const fn level(self) -> u32 {
        self.level
    }
}

/// Opaque token a [`ResidencyBackend`] mints for one resident payload.
///
/// The frame never interprets a handle: it compares handles, stores them and
/// hands them back. A backend may stamp anything into the raw value — a slot
/// index, a generation counter, both — as long as two live payloads never share
/// one.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResidencyHandle(u64);

impl ResidencyHandle {
    /// Wraps a backend-chosen raw token.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// The backend-chosen raw token.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// One cluster's residency demand for a frame.
///
/// A request always *keeps* something: the displayed level (when there is one)
/// and every retained level stay resident. It never asks for a load on its own —
/// the stage derives the loads from the difference between the demand and the
/// ledger, so a host cannot forget to unload or to preload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidencyRequest {
    cluster: u64,
    display: Option<u32>,
    retained: Vec<u32>,
}

impl ResidencyRequest {
    /// Displays `level` on `cluster`.
    pub const fn display(cluster: u64, level: u32) -> Self {
        Self {
            cluster,
            display: Some(level),
            retained: Vec::new(),
        }
    }

    /// Hides `cluster` without releasing it outright.
    ///
    /// The cluster stops being displayed; anything it still retains stays
    /// resident. Hiding a cluster with nothing retained releases it in the same
    /// frame, which is how a host drops an out-of-range cluster.
    pub const fn hidden(cluster: u64) -> Self {
        Self {
            cluster,
            display: None,
            retained: Vec::new(),
        }
    }

    /// Adds levels to keep resident without displaying them.
    ///
    /// Retention protects a payload from the frame's release phase; it does not
    /// ask for a load, because a level worth retaining is a level the cluster is
    /// about to display and the frame that displays it loads it.
    pub fn retaining(mut self, levels: Vec<u32>) -> Self {
        self.retained = levels;
        self
    }

    /// The cluster this request is about.
    pub const fn cluster(&self) -> u64 {
        self.cluster
    }

    /// The level to display this frame, or `None` to hide the cluster.
    pub const fn level(&self) -> Option<u32> {
        self.display
    }

    /// The levels kept resident without being displayed.
    pub fn retained(&self) -> &[u32] {
        &self.retained
    }
}

/// A frame's whole residency demand: what the world wants resident.
///
/// The host's order carries no meaning: the stage sorts display requests by
/// cluster and handles by raw token before it derives anything, so two demands
/// that differ only in the order they were built produce the same plan, the same
/// report and the same digest.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResidencyDemand {
    requests: Vec<ResidencyRequest>,
    releases: Vec<ResidencyHandle>,
}

impl ResidencyDemand {
    /// An empty demand: the frame keeps everything it already holds.
    pub const fn new() -> Self {
        Self {
            requests: Vec::new(),
            releases: Vec::new(),
        }
    }

    /// Adds one cluster's demand.
    pub fn request(mut self, request: ResidencyRequest) -> Self {
        self.requests.push(request);
        self
    }

    /// Replaces the cluster demands.
    pub fn with_requests(mut self, requests: Vec<ResidencyRequest>) -> Self {
        self.requests = requests;
        self
    }

    /// Adds a host-requested release by handle.
    ///
    /// The release is honoured only when the handle's payload is neither
    /// displayed nor retained this frame; otherwise the stage rejects the whole
    /// demand instead of silently dropping a live payload.
    pub fn release(mut self, handle: ResidencyHandle) -> Self {
        self.releases.push(handle);
        self
    }

    /// The cluster demands, in host order.
    pub fn requests(&self) -> &[ResidencyRequest] {
        &self.requests
    }

    /// The host-requested releases, in host order.
    pub fn releases(&self) -> &[ResidencyHandle] {
        &self.releases
    }

    /// Whether the demand asks for nothing at all.
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty() && self.releases.is_empty()
    }
}

/// One dimension a residency frame is sized in.
///
/// The four are what the stage plans before it touches anything and what it reads
/// back after: how many backend requests the frame issues, how many handles it
/// holds afterwards, how many bytes those handles cover, and how many display
/// slots change level.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ResidencyDimension {
    /// Backend requests the frame issues (every acquire and every release).
    Requests,
    /// Handles resident when the frame ends.
    Handles,
    /// Bytes those handles cover.
    Bytes,
    /// Display slots that changed level or were hidden.
    Switches,
}

impl ResidencyDimension {
    /// The dimensions in the order the stage checks them.
    ///
    /// The order is fixed so a demand that breaks two ceilings always reports the
    /// same one: a refusal must be reproducible, not incidental.
    pub const ORDER: [Self; Self::COUNT] =
        [Self::Requests, Self::Handles, Self::Bytes, Self::Switches];

    /// How many dimensions a residency frame is sized in.
    pub const COUNT: usize = 4;

    /// The dimension's name, for reports and test failures.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Requests => "requests",
            Self::Handles => "handles",
            Self::Bytes => "bytes",
            Self::Switches => "switches",
        }
    }

    /// The dimension's position in [`Self::ORDER`].
    pub const fn index(self) -> usize {
        match self {
            Self::Requests => 0,
            Self::Handles => 1,
            Self::Bytes => 2,
            Self::Switches => 3,
        }
    }
}

/// One value per dimension of a residency frame.
///
/// The same type carries the projection (what the stage derived before it ran)
/// and the actual spend (what it read back afterwards), so the two can be
/// compared dimension by dimension without a parallel set of names.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResidencySpend {
    requests: u32,
    handles: u32,
    bytes: u64,
    switches: u32,
}

impl ResidencySpend {
    /// The spend of a frame that does nothing.
    pub const ZERO: Self = Self {
        requests: 0,
        handles: 0,
        bytes: 0,
        switches: 0,
    };

    /// Builds a spend from its four dimension values.
    pub const fn new(requests: u32, handles: u32, bytes: u64, switches: u32) -> Self {
        Self {
            requests,
            handles,
            bytes,
            switches,
        }
    }

    /// Backend requests the frame issues.
    pub const fn requests(self) -> u32 {
        self.requests
    }

    /// Handles resident when the frame ends.
    pub const fn handles(self) -> u32 {
        self.handles
    }

    /// Bytes those handles cover.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Display slots that changed level.
    pub const fn switches(self) -> u32 {
        self.switches
    }

    /// The value of one dimension, widened for comparison against a ceiling.
    pub const fn value(self, dimension: ResidencyDimension) -> u64 {
        match dimension {
            ResidencyDimension::Requests => self.requests as u64,
            ResidencyDimension::Handles => self.handles as u64,
            ResidencyDimension::Bytes => self.bytes,
            ResidencyDimension::Switches => self.switches as u64,
        }
    }
}

/// The per-dimension ceilings a residency frame must fit.
///
/// A ceiling is a refusal threshold, not a target: the stage derives the whole
/// plan, compares it against all four, and rejects the frame before it touches a
/// single payload. [`Self::UNLIMITED`] is the ceiling a host that manages its own
/// residency policy installs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencyLimits {
    requests: u32,
    handles: u32,
    bytes: u64,
    switches: u32,
}

impl ResidencyLimits {
    /// No ceiling on any dimension.
    pub const UNLIMITED: Self = Self {
        requests: u32::MAX,
        handles: u32::MAX,
        bytes: u64::MAX,
        switches: u32::MAX,
    };

    /// Builds a ceiling set from its four dimension values.
    pub const fn new(requests: u32, handles: u32, bytes: u64, switches: u32) -> Self {
        Self {
            requests,
            handles,
            bytes,
            switches,
        }
    }

    /// The ceiling of one dimension.
    pub const fn limit(self, dimension: ResidencyDimension) -> u64 {
        match dimension {
            ResidencyDimension::Requests => self.requests as u64,
            ResidencyDimension::Handles => self.handles as u64,
            ResidencyDimension::Bytes => self.bytes,
            ResidencyDimension::Switches => self.switches as u64,
        }
    }
}

/// What a backend actually holds, read back after the commit.
///
/// The stage compares this against its own projection, so a backend that
/// duplicates a handle or reports more bytes than it declared is caught in the
/// frame that caused it instead of drifting silently.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResidencyUsage {
    handles: u32,
    bytes: u64,
}

impl ResidencyUsage {
    /// Builds a usage read-back.
    pub const fn new(handles: u32, bytes: u64) -> Self {
        Self { handles, bytes }
    }

    /// Handles the backend holds.
    pub const fn handles(self) -> u32 {
        self.handles
    }

    /// Bytes those handles cover, as the backend measures them.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// The residency backend the frame's stage drives.
///
/// Four methods, no engine types: a host adapts an HLOD provider by forwarding
/// [`declare`](Self::declare) to its reader's size query, [`acquire`](Self::acquire)
/// to its load, [`release`](Self::release) to its unload and
/// [`usage`](Self::usage) to its own accounting.
///
/// ## What the stage guarantees a backend
///
/// - `acquire` is called only for a key the stage does not hold, and `release`
///   only for a handle it does hold, so a backend never needs to refcount for the
///   frame's sake;
/// - every `acquire` is paired with a `release` in the same frame when the frame
///   is refused after the acquire, so a refused frame leaves the backend as it
///   found it;
/// - `release` is never called for a payload the frame still displays or retains,
///   which is the ordering that makes a switch gap-free.
///
/// ## What the stage requires of a backend
///
/// - `acquire` must be idempotent per key: acquiring a key the backend already
///   holds returns the handle it already minted, without a second load;
/// - `declare` must answer for exactly the bytes `acquire` will make resident, or
///   the frame reports an overspend;
/// - a failed `acquire` must leave the backend's own resident set unchanged.
pub trait ResidencyBackend {
    /// The backend's own failure surface.
    type Error: WorldFrameStageError;

    /// Declares the byte length of `key` without acquiring it.
    ///
    /// # Errors
    ///
    /// Returns the backend's error when `key` names no loadable payload.
    fn declare(&self, key: ResidencyKey) -> Result<u64, Self::Error>;

    /// Acquires a resident handle for `key`.
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the payload cannot be read. The backend's
    /// resident set must be unchanged when it does.
    fn acquire(&mut self, key: ResidencyKey) -> Result<ResidencyHandle, Self::Error>;

    /// Releases a handle returned by [`Self::acquire`].
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the unload fails. The stage then reports a
    /// failure after the frame's display set was already published.
    fn release(&mut self, handle: ResidencyHandle) -> Result<(), Self::Error>;

    /// Reads back what the backend holds, for the frame's accounting.
    fn usage(&self) -> ResidencyUsage;
}

/// One display change a residency frame made.
///
/// `from` and `to` are levels, not levels' handles: the handle is an
/// implementation detail of the ledger, and a report that carried handles would
/// change shape whenever a backend changed how it mints them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencySwitch {
    cluster: u64,
    from: Option<u32>,
    to: Option<u32>,
}

impl ResidencySwitch {
    /// Records a display slot moving from `from` to `to`.
    pub const fn new(cluster: u64, from: Option<u32>, to: Option<u32>) -> Self {
        Self { cluster, from, to }
    }

    /// The cluster whose slot changed.
    pub const fn cluster(self) -> u64 {
        self.cluster
    }

    /// The level the cluster displayed before the frame.
    pub const fn from(self) -> Option<u32> {
        self.from
    }

    /// The level the cluster displays after the frame; `None` when it was hidden.
    pub const fn to(self) -> Option<u32> {
        self.to
    }
}

/// What one residency frame did, in the order it did it.
///
/// This is the frame's evidence: the projection it was admitted on, the spend it
/// actually incurred, the loads and releases it issued and the display changes it
/// made. A rejected frame has no report — its failure carries the reason instead,
/// so an empty report can never be mistaken for a frame that did nothing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidencyStageReport {
    frame: u64,
    projected: ResidencySpend,
    actual: ResidencySpend,
    loaded: Vec<ResidencyKey>,
    released: Vec<ResidencyKey>,
    switches: Vec<ResidencySwitch>,
    usage: ResidencyUsage,
    digest: u64,
}

impl ResidencyStageReport {
    /// Builds a report from the frame's own numbers.
    pub fn new(
        frame: u64,
        projected: ResidencySpend,
        actual: ResidencySpend,
        loaded: Vec<ResidencyKey>,
        released: Vec<ResidencyKey>,
        switches: Vec<ResidencySwitch>,
        usage: ResidencyUsage,
        digest: u64,
    ) -> Self {
        Self {
            frame,
            projected,
            actual,
            loaded,
            released,
            switches,
            usage,
            digest,
        }
    }

    /// The frame this report belongs to.
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// What the stage derived before it touched anything.
    pub const fn projected(&self) -> ResidencySpend {
        self.projected
    }

    /// What the stage and the backend actually spent.
    pub const fn actual(&self) -> ResidencySpend {
        self.actual
    }

    /// The payloads the frame acquired, sorted by key.
    pub fn loaded(&self) -> &[ResidencyKey] {
        &self.loaded
    }

    /// The payloads the frame released, sorted by key.
    pub fn released(&self) -> &[ResidencyKey] {
        &self.released
    }

    /// The display changes the frame made, sorted by cluster.
    pub fn switches(&self) -> &[ResidencySwitch] {
        &self.switches
    }

    /// The backend's own read-back of what it holds after the frame.
    pub const fn usage(&self) -> ResidencyUsage {
        self.usage
    }

    /// A digest over the frame's plan and outcome, for cross-run comparison.
    pub const fn digest(&self) -> u64 {
        self.digest
    }
}

/// The ledger of one residency stage, as a comparable value.
///
/// Two snapshots are equal exactly when the stage displays the same levels and
/// holds the same handles for the same payloads. Tests compare a snapshot taken
/// before a refusal with one taken after it: equality is the "the resident set is
/// bit-for-bit unchanged" claim, stated as a value instead of as prose.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResidencySnapshot {
    displays: Vec<(u64, u32)>,
    residents: Vec<(ResidencyKey, ResidencyHandle)>,
}

impl ResidencySnapshot {
    /// Builds a snapshot from the ledger's ordered contents.
    pub fn new(displays: Vec<(u64, u32)>, residents: Vec<(ResidencyKey, ResidencyHandle)>) -> Self {
        Self {
            displays,
            residents,
        }
    }

    /// The displayed clusters and their levels, sorted by cluster.
    pub fn displays(&self) -> &[(u64, u32)] {
        &self.displays
    }

    /// The resident payloads and their handles, sorted by key.
    pub fn residents(&self) -> &[(ResidencyKey, ResidencyHandle)] {
        &self.residents
    }
}
