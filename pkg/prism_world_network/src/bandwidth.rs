//! Interest-driven replication planning with a per-connection byte budget.
//!
//! The world network layer already ships two filtered delta encoders,
//! [`crate::residency_delta`] and [`crate::scene_tree_delta`]. This module adds
//! the two pieces they deliberately do not own:
//!
//! * [`crate::aoi`] turns an observer into a set of interested subjects, and
//! * [`ConnectionReplication`] turns that set into *at most one* delta frame per
//!   stream per tick, inside a [`ReplicationBudget`].
//!
//! The planner never rewrites the wire encoders. It projects the authoritative
//! state through [`restrict_scene_state`] / [`restrict_residency_state`], diffs
//! the projection against its own published baseline, retags the resulting ops
//! with a [`TrafficPriority`], and then greedily fills the tick budget.
//!
//! # No phantom removals
//!
//! A diff between the baseline and the AOI projection reports a `remove` for
//! every instance that merely left the interest band. The client must not treat
//! that as destruction, and the server must not send it as one. The planner
//! therefore classifies every removal against the *authoritative* state:
//!
//! * the subject still exists authoritatively but left the band: the op becomes
//!   an [`AoiRetraction`], is removed from the delta, and a matching entry is
//!   removed from the baseline (same version) so the client and the baseline
//!   agree again;
//! * the subject is gone authoritatively: the op stays a real `remove` at
//!   [`TrafficPriority::LeaveNotification`].
//!
//! Because the baseline drops the retracted subject immediately, an entity that
//! re-enters the band does so as a plain `add` — never `add`, `remove`, `add`.
//!
//! # Unknown state
//!
//! A connection that was marked unknown (encoder mismatch, resync request, first
//! contact) is answered with [`AoiTick::ResyncRequired`] and *no* frames. The
//! caller then calls [`ConnectionReplication::resync`], which sends one
//! base-zero full snapshot of the projection.
//!
//! # Terrain edits are the first class
//!
//! Terrain geometry is not an [`AoiSubject`]: it has no tree key, no instance,
//! and no leave threshold. It *does* share the tick byte pool, and it outranks
//! every subject class. Ground that changed under a player makes them fall
//! through it or float above it; a subject that arrives one tick late is merely
//! late, and a subject whose state is one tick stale is merely stale. The order
//! is therefore [`TrafficPriority::TerrainEdit`] first, then the subject
//! classes.
//!
//! A postponed terrain tile is not dropped. The connection keeps the newest
//! change per tile in a pending map and reports the wait through
//! [`AoiTickStats::terrain_deferred`], so the next tick re-offers the tile from
//! its own queue instead of depending on the authority repeating itself. A tile
//! whose increment no longer matches what the client holds is never shipped as a
//! stale patch either: it is parked and counted by
//! [`AoiTickStats::terrain_requires_full`], and the authority answers with a
//! [`TerrainTileChange::full`] replacement.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use prism_world_persist::{LocalInstanceId, SceneTreeKey};

use crate::aoi::{
    classify_scene_instance, classify_tree, replication_subject, restrict_residency_state,
    restrict_scene_state, AoiClass, AoiError, AoiFilter, AoiInterest, AoiObserver, AoiSubject,
    AoiTarget,
};
use crate::delta_common::CHUNK_FRAME_OVERHEAD;
use crate::interest::{InterestError, InterestGrid, InterestPreview};
use crate::terrain_delta::{
    gate_tile, TerrainBudget, TerrainDelta, TerrainError, TerrainRatio, TerrainTileChange,
    TerrainTileGate, TerrainTileKey, TerrainTileVersion,
};
use crate::wire::MAX_TRANSPORT_PAYLOAD;
use crate::{
    ComponentUpdate, InstanceAddition, InstanceRef, ResidencyBudget, ResidencyDelta,
    ResidencyDeltaSections, ResidencyError, ResidencyState, ResidencyVersion, ResidentTree,
    SceneTreeBudget, SceneTreeDelta, SceneTreeDeltaSections, SceneTreeEntry, SceneTreeError,
    SceneTreeState, SceneTreeVersion, SessionId, TreeRebinding, TreeVariantUpdate, VariantUpdate,
    MAX_SCENE_TREE_CHUNKS,
};

/// Bytes of the shared delta body header: six `u16` section counters.
///
/// Both wire encoders start their canonical body with the same twelve bytes, so
/// one op that is the only op of its delta costs `DELTA_BODY_HEADER + op_bytes`
/// inside the chunk payload.
pub const DELTA_BODY_HEADER: usize = 12;

/// Framing overhead of one chunk frame: magic, versions, chunk counters, checksum.
pub const FRAME_OVERHEAD: usize = CHUNK_FRAME_OVERHEAD;

/// Smallest tick budget that can carry a single op.
///
/// A frame needs [`FRAME_OVERHEAD`] bytes plus the [`DELTA_BODY_HEADER`], and at
/// least one op byte must remain. A budget below this value is rejected when it
/// is validated, never silently rounded up.
pub const MIN_TICK_BYTES: usize = FRAME_OVERHEAD + DELTA_BODY_HEADER + 1;

/// Bytes of the terrain delta body header.
///
/// The `PWG1` body opens with one `u16` tile count, so it is ten bytes shorter
/// than the two subject encoders that share [`DELTA_BODY_HEADER`]. The planner
/// charges the larger header anyway: a terrain op is never subsidised by the
/// cheaper framing, and the conservative charge is what keeps a tick's estimate
/// an upper bound of the bytes it actually emits.
pub const TERRAIN_BODY_HEADER: usize = 2;

/// One fail-closed dimension of a [`ReplicationBudget`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReplicationBudgetKind {
    /// Number of connections a hub may hold.
    Connections,
    /// Number of subjects one interest snapshot may name.
    InterestItems,
    /// Bytes one connection may spend per tick.
    TickBytes,
    /// Number of deferred ops one connection may carry between ticks.
    PendingOps,
}

impl ReplicationBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connections => "connections",
            Self::InterestItems => "interest_items",
            Self::TickBytes => "tick_bytes",
            Self::PendingOps => "pending_ops",
        }
    }
}

/// Fail-closed limits for interest-driven replication.
///
/// Every limit is checked *before* any frame is produced. A rejection never
/// leaves a half-encoded plan behind: the connection's baseline, its published
/// generation, and its interest snapshot are untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplicationBudget {
    max_connections: usize,
    max_interest: usize,
    max_tick_bytes: usize,
    max_pending: usize,
}

impl ReplicationBudget {
    /// Default budget: 256 connections, 4096 interest items, 16 KiB per tick,
    /// and 512 deferred ops.
    pub const DEFAULT: Self = Self::new(256, 4096, 16 * 1024, 512);

    /// Ceiling a production host should configure against, derived from the
    /// transport payload limit.
    pub const TRANSPORT_CEILING: Self = Self::new(
        u16::MAX as usize,
        u16::MAX as usize,
        MAX_TRANSPORT_PAYLOAD,
        u16::MAX as usize,
    );

    /// Creates a budget from its four independent limits.
    pub const fn new(
        max_connections: usize,
        max_interest: usize,
        max_tick_bytes: usize,
        max_pending: usize,
    ) -> Self {
        Self {
            max_connections,
            max_interest,
            max_tick_bytes,
            max_pending,
        }
    }

    /// Validates every dimension.
    ///
    /// # Errors
    ///
    /// Returns [`ReplicationError::InvalidBudget`] when a dimension is zero or
    /// when the tick byte budget cannot carry a single op, and
    /// [`ReplicationError::BudgetExceeded`] when the tick byte budget exceeds the
    /// transport payload ceiling.
    pub fn validate(&self) -> Result<(), ReplicationError> {
        for (kind, value) in [
            (ReplicationBudgetKind::Connections, self.max_connections),
            (ReplicationBudgetKind::InterestItems, self.max_interest),
            (ReplicationBudgetKind::PendingOps, self.max_pending),
        ] {
            if value == 0 {
                return Err(ReplicationError::InvalidBudget {
                    kind,
                    minimum: 1,
                    requested: value,
                });
            }
        }
        if self.max_tick_bytes < MIN_TICK_BYTES {
            return Err(ReplicationError::InvalidBudget {
                kind: ReplicationBudgetKind::TickBytes,
                minimum: MIN_TICK_BYTES,
                requested: self.max_tick_bytes,
            });
        }
        if self.max_tick_bytes > MAX_TRANSPORT_PAYLOAD {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::TickBytes,
                limit: MAX_TRANSPORT_PAYLOAD,
                requested: self.max_tick_bytes,
            });
        }
        Ok(())
    }

    /// Returns the maximum number of connections.
    pub const fn max_connections(&self) -> usize {
        self.max_connections
    }

    /// Returns the maximum number of interest items per snapshot.
    pub const fn max_interest(&self) -> usize {
        self.max_interest
    }

    /// Returns the byte budget of one connection for one tick.
    pub const fn max_tick_bytes(&self) -> usize {
        self.max_tick_bytes
    }

    /// Returns the maximum number of deferred ops.
    pub const fn max_pending(&self) -> usize {
        self.max_pending
    }
}

/// Scheduling class of one replicated op.
///
/// Lower variants win. The order is the contract: a terrain edit is replicated
/// before a new subject, a new subject before a state change, a state change
/// before a leave notification, and speculative prefetch is the only class that
/// is dropped under pressure.
///
/// Terrain leads on purpose. The other three classes describe *remote* subjects:
/// seeing one arrive a tick late costs nothing but a little latency. Terrain is
/// the ground the local player stands on, so a tick of delay shows up as a body
/// inside a hill or hovering over a hole — a correctness failure in the client
/// view, not a latency one.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TrafficPriority {
    /// A terrain tile changed geometry this tick.
    TerrainEdit,
    /// The subject entered the interest band this tick.
    NewlyEntered,
    /// The subject was already known and its state changed.
    StateChanged,
    /// The subject is gone authoritatively; the client must drop it.
    LeaveNotification,
    /// The subject is only inside the prefetch band.
    SpeculativePrefetch,
}

impl TrafficPriority {
    /// Returns the stable rank, `0` being the highest priority.
    pub const fn rank(self) -> u8 {
        match self {
            Self::TerrainEdit => 0,
            Self::NewlyEntered => 1,
            Self::StateChanged => 2,
            Self::LeaveNotification => 3,
            Self::SpeculativePrefetch => 4,
        }
    }

    /// Returns every priority in rank order.
    pub const ALL: [Self; 5] = [
        Self::TerrainEdit,
        Self::NewlyEntered,
        Self::StateChanged,
        Self::LeaveNotification,
        Self::SpeculativePrefetch,
    ];
}

/// Replication stream a planned op belongs to.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ReplicationStream {
    /// The `PWT1` scene tree stream.
    SceneTree,
    /// The `PWR1` residency stream.
    Residency,
    /// The `PWG1` terrain geometry stream.
    Terrain,
}

impl ReplicationStream {
    /// Returns every stream in canonical order.
    pub const ALL: [Self; 3] = [Self::SceneTree, Self::Residency, Self::Terrain];

    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SceneTree => "scene_tree",
            Self::Residency => "residency",
            Self::Terrain => "terrain",
        }
    }
}

/// Client-visible instruction that removes a subject from the connection's
/// view *without* treating it as destroyed.
///
/// Retractions travel beside the delta frames. They carry no encoded payload of
/// their own: the client already has every byte it needs to forget the subject.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AoiRetraction {
    /// One instance left the interest band but still exists authoritatively.
    Instance {
        /// Tree that owns the instance.
        tree: SceneTreeKey,
        /// Local instance identity inside `tree`.
        local: LocalInstanceId,
    },
    /// One tree left the interest band but is still registered authoritatively.
    Tree(SceneTreeKey),
}

impl AoiRetraction {
    /// Returns the tree the retraction applies to.
    pub const fn tree(self) -> SceneTreeKey {
        match self {
            Self::Instance { tree, .. } | Self::Tree(tree) => tree,
        }
    }
}

/// Tells the caller which streams must be re-synchronised for a connection.
///
/// The planner emits one of these instead of frames when the client view is
/// unknown. The caller answers with [`ConnectionReplication::resync`], which
/// sends a base-zero snapshot, so the client never sees a delta it cannot apply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AoiResyncDirective {
    scene_tree: bool,
    residency: bool,
    terrain: bool,
}

impl AoiResyncDirective {
    /// Creates a directive with explicit stream flags.
    ///
    /// Terrain is opt-in through [`Self::with_terrain`]: a caller that rebuilds
    /// only the subject streams must not silently ask for a terrain snapshot it
    /// does not intend to send.
    pub const fn new(scene_tree: bool, residency: bool) -> Self {
        Self {
            scene_tree,
            residency,
            terrain: false,
        }
    }

    /// Requests the terrain stream as well.
    pub const fn with_terrain(self) -> Self {
        Self {
            scene_tree: self.scene_tree,
            residency: self.residency,
            terrain: true,
        }
    }

    /// Requests every stream.
    pub const fn both() -> Self {
        Self::new(true, true).with_terrain()
    }

    /// Requests no stream.
    pub const fn none() -> Self {
        Self::new(false, false)
    }

    /// Returns whether the scene tree stream needs a full snapshot.
    pub const fn scene_tree(&self) -> bool {
        self.scene_tree
    }

    /// Returns whether the residency stream needs a full snapshot.
    pub const fn residency(&self) -> bool {
        self.residency
    }

    /// Returns whether the terrain stream needs a full snapshot.
    pub const fn terrain(&self) -> bool {
        self.terrain
    }

    /// Returns whether any stream needs a full snapshot.
    pub const fn any(&self) -> bool {
        self.scene_tree || self.residency || self.terrain
    }
}

/// Observable counters of one planning round.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AoiTickStats {
    offered_ops: usize,
    selected_ops: usize,
    deferred_ops: usize,
    dropped_ops: usize,
    rate_limited_ops: usize,
    bytes_used: usize,
    byte_budget: usize,
    retractions: usize,
    terrain_deferred: usize,
    terrain_requires_full: usize,
    terrain_superseded: usize,
    terrain_stale: usize,
    selected_by_priority: [usize; TrafficPriority::ALL.len()],
}

impl AoiTickStats {
    /// Returns how many ops the AOI projection produced.
    pub const fn offered_ops(&self) -> usize {
        self.offered_ops
    }

    /// Returns how many ops fit the budget.
    pub const fn selected_ops(&self) -> usize {
        self.selected_ops
    }

    /// Returns how many mandatory ops were postponed to the next tick.
    ///
    /// Terrain tiles are included: a postponed tile is an op that did not fit,
    /// exactly like a postponed subject op. [`Self::terrain_deferred`] says how
    /// much of that total is terrain.
    pub const fn deferred_ops(&self) -> usize {
        self.deferred_ops
    }

    /// Returns how many speculative ops were dropped instead of postponed.
    pub const fn dropped_ops(&self) -> usize {
        self.dropped_ops
    }

    /// Returns how many ops the interest grid held back this tick.
    ///
    /// These ops are neither deferred nor dropped: they never entered the
    /// selection at all, because their subject's update-rate ring had no
    /// window open. The work is recollected from the authoritative state on the
    /// next tick, so a rate-limited op always ships the newest version once
    /// its ring reopens.
    pub const fn rate_limited_ops(&self) -> usize {
        self.rate_limited_ops
    }

    /// Returns the bytes charged against the tick budget.
    pub const fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    /// Returns the tick byte budget this round was planned against.
    pub const fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    /// Returns how many subjects were retracted from the client view.
    pub const fn retractions(&self) -> usize {
        self.retractions
    }

    /// Returns how many terrain tiles the tick budget postponed.
    ///
    /// A postponed tile is not lost. Its newest change stays pending inside the
    /// connection, so the next tick re-offers it without the authority having to
    /// repeat itself.
    pub const fn terrain_deferred(&self) -> usize {
        self.terrain_deferred
    }

    /// Returns how many pending tiles need a full replacement, not an increment.
    ///
    /// The planner can schedule a change but cannot fabricate the missing
    /// geometry, so a tile whose increment no longer matches the client is
    /// parked and counted here. The authority answers with
    /// [`TerrainTileChange::full`] on the next tick.
    pub const fn terrain_requires_full(&self) -> usize {
        self.terrain_requires_full
    }

    /// Returns how many offered tiles were older than the change already queued.
    pub const fn terrain_superseded(&self) -> usize {
        self.terrain_superseded
    }

    /// Returns how many offered tiles were older than what the client holds.
    ///
    /// These are refused, never sent: rolling a tile backwards would diverge the
    /// client from the authority on bytes, not just on timing.
    pub const fn terrain_stale(&self) -> usize {
        self.terrain_stale
    }

    /// Returns how many ops of `priority` were selected.
    pub const fn selected(&self, priority: TrafficPriority) -> usize {
        self.selected_by_priority[priority.rank() as usize]
    }
}

/// One successful replication round for one connection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AoiPlan {
    scene_frames: Vec<Vec<u8>>,
    residency_frames: Vec<Vec<u8>>,
    terrain_frames: Vec<Vec<u8>>,
    scene_tree: Option<SceneTreeDelta>,
    residency: Option<ResidencyDelta>,
    terrain: Option<TerrainDelta>,
    retractions: BTreeSet<AoiRetraction>,
    stats: AoiTickStats,
}

impl AoiPlan {
    /// Iterates every encoded frame, terrain first.
    ///
    /// The order is the scheduling order. A transport that only manages to put
    /// the first frames of a tick on the wire has then already delivered the
    /// highest class, which is the whole point of ranking terrain first.
    pub fn frames(&self) -> impl Iterator<Item = &[u8]> + '_ {
        self.terrain_frames
            .iter()
            .map(|frame| frame.as_slice())
            .chain(self.scene_frames.iter().map(|frame| frame.as_slice()))
            .chain(self.residency_frames.iter().map(|frame| frame.as_slice()))
    }

    /// Returns the encoded scene tree frames.
    pub fn scene_frames(&self) -> &[Vec<u8>] {
        &self.scene_frames
    }

    /// Returns the encoded residency frames.
    pub fn residency_frames(&self) -> &[Vec<u8>] {
        &self.residency_frames
    }

    /// Returns the encoded terrain frames.
    pub fn terrain_frames(&self) -> &[Vec<u8>] {
        &self.terrain_frames
    }

    /// Returns the scene tree payload carried by the frames, when any.
    pub fn scene_tree(&self) -> Option<&SceneTreeDelta> {
        self.scene_tree.as_ref()
    }

    /// Returns the residency payload carried by the frames, when any.
    pub fn residency(&self) -> Option<&ResidencyDelta> {
        self.residency.as_ref()
    }

    /// Returns the terrain payload carried by the frames, when any.
    ///
    /// The returned delta is re-spanned to the connection's own terrain
    /// generation: the planner merges changes across ticks, so the span it emits
    /// is the one the client receives, not whichever authority batch carried the
    /// newest edit.
    pub fn terrain(&self) -> Option<&TerrainDelta> {
        self.terrain.as_ref()
    }

    /// Returns the subjects the client must forget without destroying them.
    pub fn retractions(&self) -> &BTreeSet<AoiRetraction> {
        &self.retractions
    }

    /// Returns the counters of this round.
    pub const fn stats(&self) -> AoiTickStats {
        self.stats
    }

    /// Returns whether this round carries nothing at all.
    pub fn is_empty(&self) -> bool {
        self.scene_frames.is_empty()
            && self.residency_frames.is_empty()
            && self.terrain_frames.is_empty()
            && self.retractions.is_empty()
    }

    /// Returns the encoded byte total of this round.
    pub fn total_bytes(&self) -> usize {
        self.scene_frames
            .iter()
            .chain(self.residency_frames.iter())
            .chain(self.terrain_frames.iter())
            .map(Vec::len)
            .sum()
    }
}

/// Outcome of one planning attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AoiTick {
    /// The connection view is known; frames and retractions may be sent.
    Plan(Box<AoiPlan>),
    /// The connection view is unknown; no frame may be sent until the caller
    /// sends a full snapshot with [`ConnectionReplication::resync`].
    ResyncRequired(AoiResyncDirective),
}

impl AoiTick {
    /// Returns the plan, when this round produced one.
    pub fn plan(&self) -> Option<&AoiPlan> {
        match self {
            Self::Plan(plan) => Some(plan.as_ref()),
            Self::ResyncRequired(_) => None,
        }
    }

    /// Returns true when this round requires a full snapshot.
    pub const fn needs_resync(&self) -> bool {
        matches!(self, Self::ResyncRequired(_))
    }
}

/// Errors produced while planning a replication round.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplicationError {
    /// Interest evaluation failed.
    Aoi(AoiError),
    /// A budget dimension is below its fail-closed minimum.
    InvalidBudget {
        /// Rejected dimension.
        kind: ReplicationBudgetKind,
        /// Smallest accepted value.
        minimum: usize,
        /// Requested value.
        requested: usize,
    },
    /// A limit was exceeded; no output was produced.
    BudgetExceeded {
        /// Exceeded dimension.
        kind: ReplicationBudgetKind,
        /// Configured limit.
        limit: usize,
        /// Value that did not fit.
        requested: usize,
    },
    /// A tick did not advance the connection's replication generation.
    TickNotMonotonic {
        /// Published generation.
        base: u64,
        /// Requested generation.
        tick: u64,
    },
    /// The connection id is not registered in the hub.
    UnknownConnection(SessionId),
    /// The scene tree encoder rejected a delta.
    SceneTree(SceneTreeError),
    /// The residency encoder rejected a delta.
    Residency(ResidencyError),
    /// The interest grid rejected a rate round.
    Interest(InterestError),
    /// The terrain encoder rejected a delta or a tile.
    Terrain(TerrainError),
}

impl From<AoiError> for ReplicationError {
    fn from(error: AoiError) -> Self {
        Self::Aoi(error)
    }
}

impl From<InterestError> for ReplicationError {
    fn from(error: InterestError) -> Self {
        Self::Interest(error)
    }
}

impl From<TerrainError> for ReplicationError {
    fn from(error: TerrainError) -> Self {
        Self::Terrain(error)
    }
}

/// One op selected for encoding, paired with its scheduling metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
enum PlannedOp {
    Scene(SceneOp),
    Residency(ResidencyOp),
    Terrain(TerrainTileChange),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SceneOp {
    TreeAdd(SceneTreeKey),
    TreeRemove(SceneTreeKey),
    InstanceAdd(InstanceAddition),
    InstanceRemove(InstanceRef),
    ComponentUpdate(ComponentUpdate),
    VariantUpdate(VariantUpdate),
}

impl SceneOp {
    const fn section(&self) -> u8 {
        match self {
            Self::TreeAdd(_) => 0,
            Self::InstanceAdd(_) => 1,
            Self::ComponentUpdate(_) => 2,
            Self::VariantUpdate(_) => 3,
            Self::InstanceRemove(_) => 4,
            Self::TreeRemove(_) => 5,
        }
    }

    const fn tree(&self) -> SceneTreeKey {
        match self {
            Self::TreeAdd(key) | Self::TreeRemove(key) => *key,
            Self::InstanceAdd(add) => add.tree(),
            Self::InstanceRemove(reference) => reference.tree(),
            Self::ComponentUpdate(update) => update.tree(),
            Self::VariantUpdate(update) => update.tree(),
        }
    }

    const fn local(&self) -> u64 {
        match self {
            Self::TreeAdd(_) | Self::TreeRemove(_) => 0,
            Self::InstanceAdd(add) => add.local().0,
            Self::InstanceRemove(reference) => reference.local().0,
            Self::ComponentUpdate(update) => update.local().0,
            Self::VariantUpdate(update) => update.local().0,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ResidencyOp {
    TreeRegister(SceneTreeKey),
    TreeRemove(SceneTreeKey),
    Rebinding(TreeRebinding),
    Variant(TreeVariantUpdate),
}

impl ResidencyOp {
    const fn section(&self) -> u8 {
        match self {
            Self::TreeRegister(_) => 0,
            Self::Rebinding(_) => 1,
            Self::Variant(_) => 2,
            Self::TreeRemove(_) => 3,
        }
    }

    const fn tree(&self) -> SceneTreeKey {
        match self {
            Self::TreeRegister(key) | Self::TreeRemove(key) => *key,
            Self::Rebinding(rebinding) => rebinding.key(),
            Self::Variant(update) => update.key(),
        }
    }
}

/// One schedulable unit: an op plus everything needed to order and charge it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Item {
    priority: TrafficPriority,
    stream: ReplicationStream,
    terrain: Option<TerrainTileKey>,
    section: u8,
    tree: Option<SceneTreeKey>,
    local: u64,
    cost: usize,
    op: PlannedOp,
}

impl Item {
    fn sort_key(
        &self,
    ) -> (
        u8,
        ReplicationStream,
        Option<TerrainTileKey>,
        Option<SceneTreeKey>,
        u8,
        u64,
    ) {
        (
            self.priority.rank(),
            self.stream,
            self.terrain,
            self.tree,
            self.section,
            self.local,
        )
    }
}

/// One connection's replication state: interest filter, published baseline, and
/// the generation the client is known to hold.
///
/// The baseline is *not* a copy of the whole world. It is the last projection
/// this connection successfully received, advanced by exactly the ops that were
/// actually selected for encoding. That is what makes a deferred op reappear,
/// unchanged, in the next tick.
///
/// # Update-rate gating
///
/// Attaching an [`InterestGrid`] makes this connection release far subjects
/// less often. The grid runs *after* the AOI projection and *before*
/// [`select`], so it only decides which subjects are eligible this tick: the
/// byte budget still decides what actually fits. A subject postponed by the
/// budget keeps its ring untouched, and a subject held back by its ring is
/// simply recollected from the authoritative state next tick. The two limits
/// therefore never account for the same op twice, and a refusal from either side
/// leaves this connection byte-identical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConnectionReplication {
    filter: AoiFilter,
    scene: SceneTreeState,
    residency: ResidencyState,
    grid: Option<InterestGrid>,
    terrain_held: BTreeMap<TerrainTileKey, TerrainTileVersion>,
    terrain_pending: BTreeMap<TerrainTileKey, Vec<TerrainTileChange>>,
    terrain_generation: u64,
    known: bool,
    published: u64,
    planned: u64,
}

impl ConnectionReplication {
    /// Creates a connection whose client view is unknown.
    pub fn new(observer: AoiObserver) -> Self {
        Self {
            filter: AoiFilter::new(observer),
            scene: SceneTreeState::empty(SceneTreeVersion::EMPTY),
            residency: ResidencyState::empty(ResidencyVersion::EMPTY),
            grid: None,
            terrain_held: BTreeMap::new(),
            terrain_pending: BTreeMap::new(),
            terrain_generation: 0,
            known: false,
            published: 0,
            planned: 0,
        }
    }

    /// Creates a known connection from an initial subject list.
    ///
    /// # Errors
    ///
    /// Returns the interest evaluation errors of [`AoiFilter::preview`].
    pub fn from_subjects(observer: AoiObserver, subjects: &[AoiSubject]) -> Result<Self, AoiError> {
        let mut connection = Self::new(observer);
        let preview = connection.filter.preview(subjects)?;
        connection.filter.commit(preview);
        Ok(connection)
    }

    /// Returns whether the client view is considered known.
    pub const fn known(&self) -> bool {
        self.known
    }

    /// Returns the last generation the client is known to hold.
    pub const fn published(&self) -> u64 {
        self.published
    }

    /// Returns the interest filter.
    pub const fn filter(&self) -> &AoiFilter {
        &self.filter
    }

    /// Returns the mutable interest filter, for pin and unpin overrides.
    pub const fn filter_mut(&mut self) -> &mut AoiFilter {
        &mut self.filter
    }

    /// Returns the published scene tree baseline.
    pub const fn scene(&self) -> &SceneTreeState {
        &self.scene
    }

    /// Returns the published residency baseline.
    pub const fn residency(&self) -> &ResidencyState {
        &self.residency
    }

    /// Returns the terrain revision this connection believes the client holds.
    pub fn terrain_held(&self, key: TerrainTileKey) -> Option<TerrainTileVersion> {
        self.terrain_held.get(&key).copied()
    }

    /// Returns how many terrain tiles are waiting for the byte budget.
    pub fn terrain_pending(&self) -> usize {
        self.terrain_pending.len()
    }

    /// Returns the last terrain generation this connection emitted.
    pub const fn terrain_generation(&self) -> u64 {
        self.terrain_generation
    }

    /// Returns the attached interest grid, if any.
    pub const fn grid(&self) -> Option<&InterestGrid> {
        self.grid.as_ref()
    }

    /// Attaches an interest grid, replacing any existing one.
    ///
    /// A fresh grid has no history, so every subject is classified with its
    /// full enter thresholds and is eligible on its first tick with work. When
    /// attaching to a connection that already replicated something, follow the
    /// next [`Self::resync`] (or call [`InterestGrid::preview_snapshot`]
    /// yourself) if you do not want that first tick to burst.
    pub fn set_interest_grid(&mut self, grid: InterestGrid) {
        self.grid = Some(grid);
    }

    /// Detaches the interest grid, restoring every-tick replication.
    pub fn clear_interest_grid(&mut self) -> Option<InterestGrid> {
        self.grid.take()
    }

    /// Forgets the client view; the next plan answers
    /// [`AoiTick::ResyncRequired`] and sends nothing.
    pub fn mark_unknown(&mut self) {
        self.known = false;
    }

    /// Plans one tick for this connection.
    ///
    /// `terrain` is the authoritative list of terrain changes published since
    /// the previous call. It is merged into the connection's pending set, so a
    /// tile that appears in two batches is scheduled once, at its newest
    /// revision, and a tile postponed by the budget stays queued until it fits.
    ///
    /// # Errors
    ///
    /// Returns [`ReplicationError::InvalidBudget`] for a fail-closed budget,
    /// [`ReplicationError::BudgetExceeded`] when the interest snapshot, the
    /// deferred queue, or a single mandatory op cannot fit, and
    /// [`ReplicationError::TickNotMonotonic`] when `tick` does not advance the
    /// last planned generation. A single terrain change bigger than a whole tick
    /// is one of those mandatory-op failures rather than a silent drop. On any
    /// error this connection is left byte-identical.
    pub fn plan(
        &mut self,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
        terrain: &[TerrainTileChange],
        subjects: &[AoiSubject],
    ) -> Result<AoiTick, ReplicationError> {
        budget.validate()?;
        let preview = self.filter.preview(subjects)?;
        if preview.member_count() > budget.max_interest() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::InterestItems,
                limit: budget.max_interest(),
                requested: preview.member_count(),
            });
        }
        if tick <= self.planned {
            return Err(ReplicationError::TickNotMonotonic {
                base: self.planned,
                tick,
            });
        }
        if !self.known {
            return Ok(AoiTick::ResyncRequired(AoiResyncDirective::both()));
        }

        let scene_view =
            restrict_scene_state(scene, residency, preview.interest(), SceneTreeVersion(tick))
                .map_err(ReplicationError::SceneTree)?;
        let residency_view =
            restrict_residency_state(residency, preview.interest(), ResidencyVersion(tick))
                .map_err(ReplicationError::Residency)?;

        let scene_raw = SceneTreeDelta::between(&self.scene, &scene_view)
            .map_err(ReplicationError::SceneTree)?;
        let residency_raw = ResidencyDelta::between(&self.residency, &residency_view)
            .map_err(ReplicationError::Residency)?;

        let scene_new_trees: BTreeSet<SceneTreeKey> = scene_raw
            .sections()
            .tree_additions
            .iter()
            .copied()
            .collect();
        let residency_new_trees: BTreeSet<SceneTreeKey> = residency_raw
            .sections()
            .tree_registrations
            .iter()
            .copied()
            .collect();

        let mut retractions = BTreeSet::new();
        let scene_delta = filter_scene_delta(scene_raw, scene, &mut retractions)?;
        let residency_delta = filter_residency_delta(residency_raw, residency, &mut retractions)?;

        let interest: &AoiInterest = preview.interest();
        let mut items = Vec::new();
        if let Some(delta) = &scene_delta {
            collect_scene_items(delta, residency, interest, &mut items)?;
        }
        if let Some(delta) = &residency_delta {
            collect_residency_items(delta, residency, interest, &mut items)?;
        }
        // Terrain is merged and gated before the sort, so the items list is the
        // single place where the four classes meet and compete for bytes.
        let mut terrain_pending = self.terrain_pending.clone();
        let terrain_admission = admit_terrain(&mut terrain_pending, &self.terrain_held, terrain);
        collect_terrain_items(&terrain_admission.ready, &mut items);
        items.sort_by_key(Item::sort_key);
        let offered_ops = items.len();

        for item in &items {
            if item.priority == TrafficPriority::SpeculativePrefetch {
                continue;
            }
            let needed = FRAME_OVERHEAD + DELTA_BODY_HEADER + item.cost;
            if needed > budget.max_tick_bytes() {
                return Err(ReplicationError::BudgetExceeded {
                    kind: ReplicationBudgetKind::TickBytes,
                    limit: budget.max_tick_bytes(),
                    requested: needed,
                });
            }
        }

        let rate_preview = self.rate_gate(tick, residency, interest, &items, subjects)?;
        if let Some(preview) = &rate_preview {
            items = apply_rate_gate(items, interest, residency, preview);
        }
        let rate_limited_ops = offered_ops.saturating_sub(items.len());

        let selection = select(&items, budget, &scene_new_trees, &residency_new_trees);
        if selection.deferred > budget.max_pending() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::PendingOps,
                limit: budget.max_pending(),
                requested: selection.deferred,
            });
        }

        let terrain_selected =
            build_terrain_delta(self.terrain_generation, tick, &selection.terrain_ops)?;
        let terrain_frames = match &terrain_selected {
            Some(delta) => encode_terrain_frames(delta, budget)?,
            None => Vec::new(),
        };
        let scene_selected = build_scene_delta(
            self.scene.version(),
            SceneTreeVersion(tick),
            &selection.scene_ops,
        )?;
        let residency_selected = build_residency_delta(
            self.residency.version(),
            ResidencyVersion(tick),
            &selection.residency_ops,
        )?;

        let scene_frames = match &scene_selected {
            Some(delta) => encode_scene_frames(delta, budget)?,
            None => Vec::new(),
        };
        let residency_frames = match &residency_selected {
            Some(delta) => encode_residency_frames(delta, budget)?,
            None => Vec::new(),
        };
        let bytes_used = terrain_frames
            .iter()
            .chain(scene_frames.iter())
            .chain(residency_frames.iter())
            .map(Vec::len)
            .sum::<usize>();
        if bytes_used > budget.max_tick_bytes() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::TickBytes,
                limit: budget.max_tick_bytes(),
                requested: bytes_used,
            });
        }

        self.scene = retract_scene(&self.scene, &retractions)?;
        if let Some(delta) = &scene_selected {
            self.scene
                .apply(delta)
                .map_err(ReplicationError::SceneTree)?;
        }
        self.residency = retract_residency(&self.residency, &retractions)?;
        if let Some(delta) = &residency_selected {
            self.residency
                .apply(delta)
                .map_err(ReplicationError::Residency)?;
        }
        // The terrain belief advances only for the tiles this tick emitted, and
        // only after everything else succeeded: a refusal must not leave the
        // connection believing the client holds bytes it never received.
        for change in &selection.terrain_ops {
            self.terrain_held
                .insert(change.key(), change.target_version());
            if let Some(queue) = terrain_pending.get_mut(&change.key()) {
                // Only the head was schedulable, so only the head is retired.
                queue.remove(0);
                if queue.is_empty() {
                    terrain_pending.remove(&change.key());
                }
            }
        }
        if terrain_selected.is_some() {
            self.terrain_generation = tick;
        }
        self.terrain_pending = terrain_pending;
        if scene_selected.is_some() || residency_selected.is_some() || terrain_selected.is_some() {
            self.published = tick;
        }
        self.planned = tick;
        self.filter.commit(preview);
        self.commit_rate_preview(rate_preview);

        let stats = AoiTickStats {
            offered_ops,
            selected_ops: selection.scene_ops.len()
                + selection.residency_ops.len()
                + selection.terrain_ops.len(),
            deferred_ops: selection.deferred,
            dropped_ops: selection.dropped,
            rate_limited_ops,
            bytes_used,
            byte_budget: budget.max_tick_bytes(),
            retractions: retractions.len(),
            terrain_deferred: selection.terrain_deferred,
            terrain_requires_full: terrain_admission.requires_full,
            terrain_superseded: terrain_admission.superseded,
            terrain_stale: terrain_admission.stale,
            selected_by_priority: selection.selected_by_priority,
        };
        if terrain_frames.is_empty()
            && scene_frames.is_empty()
            && residency_frames.is_empty()
            && retractions.is_empty()
        {
            return Ok(AoiTick::Plan(Box::new(AoiPlan {
                scene_frames,
                residency_frames,
                terrain_frames,
                scene_tree: None,
                residency: None,
                terrain: None,
                retractions,
                stats,
            })));
        }
        Ok(AoiTick::Plan(Box::new(AoiPlan {
            terrain_frames,
            scene_frames,
            residency_frames,
            terrain: terrain_selected,
            scene_tree: scene_selected,
            residency: residency_selected,
            retractions,
            stats,
        })))
    }

    /// Sends one base-zero full snapshot of the current AOI projection.
    ///
    /// This is the only way out of [`AoiTick::ResyncRequired`]: the client
    /// discards its view and rebuilds it from the snapshot, so no later delta can
    /// reference state the client never had.
    ///
    /// # Errors
    ///
    /// Returns the same budget, interest, and encoder errors as [`Self::plan`],
    /// plus [`TerrainError::TileRefused`] when an offered tile is an increment
    /// rather than a full replacement.
    pub fn resync(
        &mut self,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
        terrain: &[TerrainTileChange],
        subjects: &[AoiSubject],
    ) -> Result<AoiPlan, ReplicationError> {
        budget.validate()?;
        let preview = self.filter.preview(subjects)?;
        if preview.member_count() > budget.max_interest() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::InterestItems,
                limit: budget.max_interest(),
                requested: preview.member_count(),
            });
        }
        if tick <= self.planned {
            return Err(ReplicationError::TickNotMonotonic {
                base: self.planned,
                tick,
            });
        }
        let rate_snapshot = match self.grid.as_ref() {
            Some(grid) => {
                Some(grid.preview_snapshot(tick, self.filter.observer().position(), subjects)?)
            }
            None => None,
        };
        let scene_view =
            restrict_scene_state(scene, residency, preview.interest(), SceneTreeVersion(tick))
                .map_err(ReplicationError::SceneTree)?;
        let residency_view =
            restrict_residency_state(residency, preview.interest(), ResidencyVersion(tick))
                .map_err(ReplicationError::Residency)?;

        let scene_snapshot =
            SceneTreeDelta::between(&SceneTreeState::empty(SceneTreeVersion::EMPTY), &scene_view)
                .map_err(ReplicationError::SceneTree)?;
        let residency_snapshot = ResidencyDelta::between(
            &ResidencyState::empty(ResidencyVersion::EMPTY),
            &residency_view,
        )
        .map_err(ReplicationError::Residency)?;

        // The terrain side rebuilds from zero too: the client dropped every tile
        // it held, so the snapshot has to be the full geometry, not the delta
        // that would have applied on top of the old belief.
        let mut terrain_held = self.terrain_held.clone();
        let terrain_tiles = resync_terrain_tiles(&mut terrain_held, terrain)?;
        let terrain_snapshot = if terrain_tiles.is_empty() {
            None
        } else {
            Some(TerrainDelta::new(0, tick, terrain_tiles).map_err(ReplicationError::Terrain)?)
        };

        let terrain_frames = match &terrain_snapshot {
            Some(delta) => encode_terrain_frames(delta, budget)?,
            None => Vec::new(),
        };
        let scene_frames = encode_scene_frames(&scene_snapshot, budget)?;
        let residency_frames = encode_residency_frames(&residency_snapshot, budget)?;
        let bytes_used = terrain_frames
            .iter()
            .chain(scene_frames.iter())
            .chain(residency_frames.iter())
            .map(Vec::len)
            .sum::<usize>();
        if bytes_used > budget.max_tick_bytes() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::TickBytes,
                limit: budget.max_tick_bytes(),
                requested: bytes_used,
            });
        }

        let retractions = BTreeSet::new();
        let offered = scene_snapshot.op_count()
            + residency_snapshot.op_count()
            + terrain_snapshot.as_ref().map_or(0, TerrainDelta::tile_count);
        let scene_ops = scene_snapshot.op_count();
        let residency_ops = residency_snapshot.op_count();
        let heading_ops = scene_ops + residency_ops;
        let mut selected_by_priority = [0usize; TrafficPriority::ALL.len()];
        selected_by_priority[TrafficPriority::TerrainEdit.rank() as usize] =
            offered.saturating_sub(heading_ops);
        selected_by_priority[TrafficPriority::NewlyEntered.rank() as usize] = heading_ops;

        self.scene = scene_view;
        self.residency = residency_view;
        self.terrain_held = terrain_held;
        self.terrain_pending.clear();
        self.terrain_generation = tick;
        self.published = tick;
        self.planned = tick;
        self.known = true;
        self.filter.commit(preview);
        self.commit_rate_preview(rate_snapshot);

        Ok(AoiPlan {
            terrain_frames,
            scene_frames,
            residency_frames,
            scene_tree: Some(scene_snapshot),
            residency: Some(residency_snapshot),
            terrain: terrain_snapshot,
            retractions,
            stats: AoiTickStats {
                offered_ops: offered,
                selected_ops: offered,
                deferred_ops: 0,
                dropped_ops: 0,
                rate_limited_ops: 0,
                bytes_used,
                byte_budget: budget.max_tick_bytes(),
                retractions: 0,
                terrain_deferred: 0,
                terrain_requires_full: 0,
                terrain_superseded: 0,
                terrain_stale: 0,
                selected_by_priority,
            },
        })
    }

    /// Builds this tick's interest-grid preview, or `None` without a grid.
    ///
    /// Only ops that carry authoritative state changes are reported as work:
    /// removals are never rate limited, because holding one back would let a
    /// destroyed subject linger in the client view.
    fn rate_gate(
        &self,
        tick: u64,
        residency: &ResidencyState,
        interest: &AoiInterest,
        items: &[Item],
        subjects: &[AoiSubject],
    ) -> Result<Option<InterestPreview>, ReplicationError> {
        let Some(grid) = self.grid.as_ref() else {
            return Ok(None);
        };
        let mut worked = BTreeSet::new();
        for item in items {
            if !rate_gated(item.priority) {
                continue;
            }
            if let Some(target) = item_subject(item, interest, residency) {
                worked.insert(target);
            }
        }
        let preview = grid.preview(tick, self.filter.observer().position(), subjects, &worked)?;
        Ok(Some(preview))
    }

    /// Installs a rate preview on the attached grid, if both exist.
    fn commit_rate_preview(&mut self, preview: Option<InterestPreview>) {
        let (Some(preview), Some(grid)) = (preview, self.grid.as_mut()) else {
            return;
        };
        grid.commit(preview);
    }
}

/// A hub of connections that all share one replication budget policy.
///
/// Connections are kept in [`SessionId`] order, so iteration and frame order are
/// deterministic for a given set of connections.
#[derive(Clone, Debug)]
pub struct AoiReplicationHub {
    connections: BTreeMap<SessionId, ConnectionReplication>,
}

impl Default for AoiReplicationHub {
    fn default() -> Self {
        Self::new()
    }
}

impl AoiReplicationHub {
    /// Creates an empty hub.
    pub fn new() -> Self {
        Self {
            connections: BTreeMap::new(),
        }
    }

    /// Returns the number of connections.
    pub fn len(&self) -> usize {
        self.connections.len()
    }

    /// Returns whether the hub has no connection.
    pub fn is_empty(&self) -> bool {
        self.connections.is_empty()
    }

    /// Registers one connection.
    ///
    /// # Errors
    ///
    /// Returns [`ReplicationError::BudgetExceeded`] when the hub already holds
    /// `budget.max_connections()` connections, and
    /// [`ReplicationError::InvalidBudget`] for an invalid budget.
    pub fn register(
        &mut self,
        id: SessionId,
        connection: ConnectionReplication,
        budget: &ReplicationBudget,
    ) -> Result<(), ReplicationError> {
        budget.validate()?;
        if !self.connections.contains_key(&id) && self.connections.len() >= budget.max_connections()
        {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::Connections,
                limit: budget.max_connections(),
                requested: self.connections.len().saturating_add(1),
            });
        }
        self.connections.insert(id, connection);
        Ok(())
    }

    /// Returns one connection.
    pub fn connection(&self, id: SessionId) -> Option<&ConnectionReplication> {
        self.connections.get(&id)
    }

    /// Returns one mutable connection.
    pub fn connection_mut(&mut self, id: SessionId) -> Option<&mut ConnectionReplication> {
        self.connections.get_mut(&id)
    }

    /// Removes one connection, for example when its session closes.
    pub fn remove(&mut self, id: SessionId) -> Option<ConnectionReplication> {
        self.connections.remove(&id)
    }

    /// Plans one connection in place.
    ///
    /// # Errors
    ///
    /// Returns [`ReplicationError::UnknownConnection`] when `id` is not
    /// registered, plus every error of [`ConnectionReplication::plan`].
    pub fn plan_one(
        &mut self,
        id: SessionId,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
        terrain: &[TerrainTileChange],
        subjects: &[AoiSubject],
    ) -> Result<AoiTick, ReplicationError> {
        let connection = self
            .connections
            .get_mut(&id)
            .ok_or(ReplicationError::UnknownConnection(id))?;
        connection.plan(budget, tick, scene, residency, terrain, subjects)
    }

    /// Plans every registered connection in one all-or-nothing pass.
    ///
    /// The pass runs on a snapshot of the connection table and is swapped in
    /// only after every connection succeeded. A rejection therefore advances no
    /// connection, so the caller never has to reason about a partially planned
    /// tick.
    ///
    /// # Errors
    ///
    /// Returns the first connection error, leaving every connection untouched.
    pub fn tick(
        &mut self,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
        terrain: &BTreeMap<SessionId, Vec<TerrainTileChange>>,
        subjects: &BTreeMap<SessionId, Vec<AoiSubject>>,
    ) -> Result<BTreeMap<SessionId, AoiTick>, ReplicationError> {
        budget.validate()?;
        if self.connections.len() > budget.max_connections() {
            return Err(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::Connections,
                limit: budget.max_connections(),
                requested: self.connections.len(),
            });
        }
        let mut working = self.connections.clone();
        let mut plans = BTreeMap::new();
        for (id, connection) in &mut working {
            let connection_subjects = subjects.get(id).map(Vec::as_slice).unwrap_or(&[]);
            let connection_terrain = terrain.get(id).map(Vec::as_slice).unwrap_or(&[]);
            let outcome = connection.plan(
                budget,
                tick,
                scene,
                residency,
                connection_terrain,
                connection_subjects,
            )?;
            plans.insert(*id, outcome);
        }
        self.connections = working;
        Ok(plans)
    }
}

/// Ops selected by the greedy allocator.
struct Selection {
    scene_ops: Vec<SceneOp>,
    residency_ops: Vec<ResidencyOp>,
    terrain_ops: Vec<TerrainTileChange>,
    deferred: usize,
    /// The terrain share of `deferred`, so a caller can tell "the ground moved
    /// late" apart from "a subject arrived late".
    terrain_deferred: usize,
    dropped: usize,
    selected_by_priority: [usize; TrafficPriority::ALL.len()],
}

/// Returns true when an op of this priority obeys the interest grid.
///
/// Removals, speculative prefetches, and terrain edits are exempt. A removal
/// must never wait for a ring window, a prefetch op is already best-effort, and
/// holding back a terrain edit would leave the local player standing on geometry
/// the authority already replaced.
const fn rate_gated(priority: TrafficPriority) -> bool {
    matches!(
        priority,
        TrafficPriority::NewlyEntered | TrafficPriority::StateChanged
    )
}

/// Resolves the interest subject one schedulable op is charged against.
///
/// Tree-level ops resolve through the whole-tree key; instance-level ops resolve
/// through the instance so a per-instance interest member keeps its own ring.
///
/// Terrain ops answer `None`. A tile is not a subject: it is always interested,
/// because the ground under the observer is not something interest can cull.
fn item_subject(item: &Item, interest: &AoiInterest, residency: &ResidencyState) -> Option<AoiTarget> {
    let tree_level = match &item.op {
        PlannedOp::Scene(op) => matches!(op, SceneOp::TreeAdd(_) | SceneOp::TreeRemove(_)),
        PlannedOp::Residency(_) => true,
        PlannedOp::Terrain(_) => return None,
    };
    let tree = item.tree?;
    Some(if tree_level {
        replication_subject(interest, residency, tree, None)
    } else {
        replication_subject(interest, residency, tree, Some(LocalInstanceId(item.local)))
    })
}

/// Drops every op whose subject the interest grid did not admit this tick.
///
/// The removed ops are not queued: the caller's baseline stays where it was, so
/// the next tick recollects them from the authoritative state and ships whatever
/// version is current then.
fn apply_rate_gate(
    items: Vec<Item>,
    interest: &AoiInterest,
    residency: &ResidencyState,
    preview: &InterestPreview,
) -> Vec<Item> {
    items
        .into_iter()
        .filter(|item| {
            !rate_gated(item.priority)
                || item_subject(item, interest, residency)
                    .is_some_and(|target| preview.is_admitted(target))
        })
        .collect()
}

/// Fills the tick budget in canonical priority order.
fn select(
    items: &[Item],
    budget: &ReplicationBudget,
    scene_new_trees: &BTreeSet<SceneTreeKey>,
    residency_new_trees: &BTreeSet<SceneTreeKey>,
) -> Selection {
    let mut selection = Selection {
        scene_ops: Vec::new(),
        residency_ops: Vec::new(),
        terrain_ops: Vec::new(),
        deferred: 0,
        terrain_deferred: 0,
        dropped: 0,
        selected_by_priority: [0usize; TrafficPriority::ALL.len()],
    };
    let mut used = 0usize;
    let mut scene_trees: BTreeSet<SceneTreeKey> = BTreeSet::new();
    let mut residency_trees: BTreeSet<SceneTreeKey> = BTreeSet::new();
    let mut pending: Vec<usize> = (0..items.len()).collect();
    loop {
        let mut progressed = false;
        let mut blocked: Vec<usize> = Vec::with_capacity(pending.len());
        for index in pending.drain(..) {
            let item = &items[index];
            let stream_started = match item.stream {
                ReplicationStream::SceneTree => !selection.scene_ops.is_empty(),
                ReplicationStream::Residency => !selection.residency_ops.is_empty(),
                ReplicationStream::Terrain => !selection.terrain_ops.is_empty(),
            };
            let needs_tree = match &item.op {
                PlannedOp::Scene(
                    SceneOp::InstanceAdd(_)
                    | SceneOp::InstanceRemove(_)
                    | SceneOp::ComponentUpdate(_)
                    | SceneOp::VariantUpdate(_),
                ) => item.tree,
                PlannedOp::Residency(ResidencyOp::Rebinding(_) | ResidencyOp::Variant(_)) => {
                    item.tree
                }
                _ => None,
            };
            if let Some(tree) = needs_tree {
                // A terrain op never reaches this branch: it has no tree to wait
                // for. The defensive arm keeps the match total without dropping
                // the op, should a future op ever carry both.
                let (new_trees, trees) = match item.stream {
                    ReplicationStream::SceneTree => (scene_new_trees, &scene_trees),
                    ReplicationStream::Residency => (residency_new_trees, &residency_trees),
                    ReplicationStream::Terrain => (scene_new_trees, &scene_trees),
                };
                if new_trees.contains(&tree) && !trees.contains(&tree) {
                    blocked.push(index);
                    continue;
                }
            }
            let needed = if stream_started {
                item.cost
            } else {
                // The body header is charged at the widest of the streams.
                // Terrain's own header is narrower, so the estimate stays an
                // upper bound and the encoded tick can never overshoot.
                FRAME_OVERHEAD + DELTA_BODY_HEADER + item.cost
            };
            if used.saturating_add(needed) <= budget.max_tick_bytes() {
                used = used.saturating_add(needed);
                progressed = true;
                selection.selected_by_priority[item.priority.rank() as usize] =
                    selection.selected_by_priority[item.priority.rank() as usize].saturating_add(1);
                match &item.op {
                    PlannedOp::Scene(op) => {
                        if let SceneOp::TreeAdd(key) = op {
                            scene_trees.insert(*key);
                        }
                        selection.scene_ops.push(op.clone());
                    }
                    PlannedOp::Residency(op) => {
                        if let ResidencyOp::TreeRegister(key) = op {
                            residency_trees.insert(*key);
                        }
                        selection.residency_ops.push(op.clone());
                    }
                    PlannedOp::Terrain(change) => selection.terrain_ops.push(change.clone()),
                }
            } else if item.priority == TrafficPriority::SpeculativePrefetch {
                selection.dropped = selection.dropped.saturating_add(1);
            } else {
                blocked.push(index);
            }
        }
        pending = blocked;
        if !progressed {
            break;
        }
    }
    for index in pending {
        let item = &items[index];
        if item.priority == TrafficPriority::SpeculativePrefetch {
            selection.dropped = selection.dropped.saturating_add(1);
        } else {
            selection.deferred = selection.deferred.saturating_add(1);
            if item.stream == ReplicationStream::Terrain {
                selection.terrain_deferred = selection.terrain_deferred.saturating_add(1);
            }
        }
    }
    selection
}

/// Returns a copy of `state` with every retracted subject removed.
pub(crate) fn retract_scene(
    state: &SceneTreeState,
    retractions: &BTreeSet<AoiRetraction>,
) -> Result<SceneTreeState, ReplicationError> {
    if retractions.is_empty() {
        return Ok(state.clone());
    }
    let mut trees = Vec::new();
    for entry in state.trees() {
        if retractions.contains(&AoiRetraction::Tree(entry.key())) {
            continue;
        }
        let mut instances = Vec::new();
        for instance in entry.instances() {
            let target = AoiRetraction::Instance {
                tree: entry.key(),
                local: instance.local(),
            };
            if retractions.contains(&target) {
                continue;
            }
            instances.push(instance.clone());
        }
        trees.push(
            SceneTreeEntry::new(entry.key(), instances).map_err(ReplicationError::SceneTree)?,
        );
    }
    SceneTreeState::new(state.version(), trees).map_err(ReplicationError::SceneTree)
}

/// Returns a copy of `state` with every retracted tree removed.
pub(crate) fn retract_residency(
    state: &ResidencyState,
    retractions: &BTreeSet<AoiRetraction>,
) -> Result<ResidencyState, ReplicationError> {
    if retractions.is_empty() {
        return Ok(state.clone());
    }
    let sectors: Vec<_> = state.sectors().collect();
    let mut trees = Vec::new();
    for entry in state.trees() {
        if retractions.contains(&AoiRetraction::Tree(entry.key())) {
            continue;
        }
        trees.push(
            ResidentTree::new(
                entry.key(),
                entry.variant().cloned(),
                entry.bindings().to_vec(),
            )
            .map_err(ReplicationError::Residency)?,
        );
    }
    ResidencyState::new(state.version(), sectors, trees).map_err(ReplicationError::Residency)
}

/// Keeps only ops that are safe to send, retracting culled removals.
///
/// # Errors
///
/// Returns the canonicalisation errors of [`SceneTreeDelta::new`].
fn filter_scene_delta(
    raw: SceneTreeDelta,
    authoritative: &SceneTreeState,
    retractions: &mut BTreeSet<AoiRetraction>,
) -> Result<Option<SceneTreeDelta>, ReplicationError> {
    let sections = raw.sections();
    let mut filtered = SceneTreeDeltaSections::default();
    for key in &sections.tree_additions {
        filtered.tree_additions.push(*key);
    }
    for add in &sections.instance_additions {
        filtered.instance_additions.push(add.clone());
    }
    for update in &sections.component_updates {
        filtered.component_updates.push(update.clone());
    }
    for update in &sections.variant_updates {
        filtered.variant_updates.push(*update);
    }
    for reference in &sections.instance_removals {
        let exists = authoritative
            .tree(reference.tree())
            .and_then(|entry| entry.instance(reference.local()))
            .is_some();
        if exists {
            retractions.insert(AoiRetraction::Instance {
                tree: reference.tree(),
                local: reference.local(),
            });
        } else {
            filtered.instance_removals.push(*reference);
        }
    }
    for key in &sections.tree_removals {
        if authoritative.tree(*key).is_some() {
            retractions.insert(AoiRetraction::Tree(*key));
        } else {
            filtered.tree_removals.push(*key);
        }
    }
    if scene_sections_empty(&filtered) {
        return Ok(None);
    }
    SceneTreeDelta::new(raw.base(), raw.target(), filtered)
        .map(Some)
        .map_err(ReplicationError::SceneTree)
}

/// Keeps only residency ops that are safe to send, retracting culled removals.
///
/// # Errors
///
/// Returns the canonicalisation errors of [`ResidencyDelta::new`].
fn filter_residency_delta(
    raw: ResidencyDelta,
    authoritative: &ResidencyState,
    retractions: &mut BTreeSet<AoiRetraction>,
) -> Result<Option<ResidencyDelta>, ReplicationError> {
    let sections = raw.sections();
    let mut filtered = ResidencyDeltaSections::default();
    for sector in &sections.sector_additions {
        filtered.sector_additions.push(*sector);
    }
    for sector in &sections.sector_removals {
        filtered.sector_removals.push(*sector);
    }
    for key in &sections.tree_registrations {
        filtered.tree_registrations.push(*key);
    }
    for rebinding in &sections.tree_rebindings {
        filtered.tree_rebindings.push(rebinding.clone());
    }
    for update in &sections.variant_updates {
        filtered.variant_updates.push(update.clone());
    }
    for key in &sections.tree_removals {
        if authoritative.tree(*key).is_some() {
            retractions.insert(AoiRetraction::Tree(*key));
        } else {
            filtered.tree_removals.push(*key);
        }
    }
    if residency_sections_empty(&filtered) {
        return Ok(None);
    }
    ResidencyDelta::new(raw.base(), raw.target(), filtered)
        .map(Some)
        .map_err(ReplicationError::Residency)
}

fn scene_sections_empty(sections: &SceneTreeDeltaSections) -> bool {
    sections.tree_additions.is_empty()
        && sections.tree_removals.is_empty()
        && sections.instance_additions.is_empty()
        && sections.instance_removals.is_empty()
        && sections.component_updates.is_empty()
        && sections.variant_updates.is_empty()
}

fn residency_sections_empty(sections: &ResidencyDeltaSections) -> bool {
    sections.sector_additions.is_empty()
        && sections.sector_removals.is_empty()
        && sections.tree_registrations.is_empty()
        && sections.tree_removals.is_empty()
        && sections.tree_rebindings.is_empty()
        && sections.variant_updates.is_empty()
}

/// Retags each scene op with its priority and exact encoded cost.
fn collect_scene_items(
    delta: &SceneTreeDelta,
    residency: &ResidencyState,
    interest: &AoiInterest,
    items: &mut Vec<Item>,
) -> Result<(), ReplicationError> {
    let sections = delta.sections();
    for key in &sections.tree_additions {
        push_scene(
            SceneOp::TreeAdd(*key),
            priority_of(classify_tree(interest, residency, *key), false),
            items,
        )?;
    }
    for add in &sections.instance_additions {
        push_scene(
            SceneOp::InstanceAdd(add.clone()),
            priority_of(
                classify_scene_instance(interest, residency, add.tree(), add.local()),
                true,
            ),
            items,
        )?;
    }
    for update in &sections.component_updates {
        push_scene(
            SceneOp::ComponentUpdate(update.clone()),
            priority_of(
                classify_scene_instance(interest, residency, update.tree(), update.local()),
                false,
            ),
            items,
        )?;
    }
    for update in &sections.variant_updates {
        push_scene(
            SceneOp::VariantUpdate(*update),
            priority_of(
                classify_scene_instance(interest, residency, update.tree(), update.local()),
                false,
            ),
            items,
        )?;
    }
    for reference in &sections.instance_removals {
        push_scene(
            SceneOp::InstanceRemove(*reference),
            TrafficPriority::LeaveNotification,
            items,
        )?;
    }
    for key in &sections.tree_removals {
        push_scene(
            SceneOp::TreeRemove(*key),
            TrafficPriority::LeaveNotification,
            items,
        )?;
    }
    Ok(())
}

/// Retags each residency op with its priority and exact encoded cost.
fn collect_residency_items(
    delta: &ResidencyDelta,
    residency: &ResidencyState,
    interest: &AoiInterest,
    items: &mut Vec<Item>,
) -> Result<(), ReplicationError> {
    let sections = delta.sections();
    for key in &sections.tree_registrations {
        push_residency(
            ResidencyOp::TreeRegister(*key),
            priority_of(classify_tree(interest, residency, *key), true),
            items,
        )?;
    }
    for rebinding in &sections.tree_rebindings {
        push_residency(
            ResidencyOp::Rebinding(rebinding.clone()),
            priority_of(classify_tree(interest, residency, rebinding.key()), false),
            items,
        )?;
    }
    for update in &sections.variant_updates {
        push_residency(
            ResidencyOp::Variant(update.clone()),
            priority_of(classify_tree(interest, residency, update.key()), false),
            items,
        )?;
    }
    for key in &sections.tree_removals {
        if residency.tree(*key).is_none() {
            push_residency(
                ResidencyOp::TreeRemove(*key),
                TrafficPriority::LeaveNotification,
                items,
            )?;
        }
    }
    Ok(())
}

/// Maps an AOI class onto a scheduling priority.
fn priority_of(class: AoiClass, entering: bool) -> TrafficPriority {
    match class {
        AoiClass::Interested => {
            if entering {
                TrafficPriority::NewlyEntered
            } else {
                TrafficPriority::StateChanged
            }
        }
        AoiClass::Prefetched | AoiClass::Outside => TrafficPriority::SpeculativePrefetch,
    }
}

fn push_scene(
    op: SceneOp,
    priority: TrafficPriority,
    items: &mut Vec<Item>,
) -> Result<(), ReplicationError> {
    let cost = scene_op_cost(&op)?;
    items.push(Item {
        priority,
        stream: ReplicationStream::SceneTree,
        terrain: None,
        section: op.section(),
        tree: Some(op.tree()),
        local: op.local(),
        cost,
        op: PlannedOp::Scene(op),
    });
    Ok(())
}

fn push_residency(
    op: ResidencyOp,
    priority: TrafficPriority,
    items: &mut Vec<Item>,
) -> Result<(), ReplicationError> {
    let cost = residency_op_cost(&op)?;
    items.push(Item {
        priority,
        stream: ReplicationStream::Residency,
        terrain: None,
        section: op.section(),
        tree: Some(op.tree()),
        local: 0,
        cost,
        op: PlannedOp::Residency(op),
    });
    Ok(())
}

/// Retags each terrain change with the highest priority and its exact cost.
///
/// `collect_scene_items` and `collect_residency_items` run the interest grid to
/// decide a class; terrain does not. Every tile is `TerrainEdit`, because a tile
/// the observer's interest does not cover is not a tile worth omitting: it is
/// the ground the observer is standing on, or the ground one step away.
fn collect_terrain_items(changes: &[TerrainTileChange], items: &mut Vec<Item>) {
    for change in changes {
        items.push(Item {
            priority: TrafficPriority::TerrainEdit,
            stream: ReplicationStream::Terrain,
            terrain: Some(change.key()),
            section: 0,
            tree: None,
            local: 0,
            cost: change.encoded_len(),
            op: PlannedOp::Terrain(change.clone()),
        });
    }
}

/// Returns the exact body bytes one scene op adds on top of the body header.
fn scene_op_cost(op: &SceneOp) -> Result<usize, ReplicationError> {
    let mut sections = SceneTreeDeltaSections::default();
    match op {
        SceneOp::TreeAdd(key) => sections.tree_additions.push(*key),
        SceneOp::TreeRemove(key) => sections.tree_removals.push(*key),
        SceneOp::InstanceAdd(add) => sections.instance_additions.push(add.clone()),
        SceneOp::InstanceRemove(reference) => sections.instance_removals.push(*reference),
        SceneOp::ComponentUpdate(update) => sections.component_updates.push(update.clone()),
        SceneOp::VariantUpdate(update) => sections.variant_updates.push(*update),
    }
    let delta = SceneTreeDelta::new(SceneTreeVersion(0), SceneTreeVersion(1), sections)
        .map_err(ReplicationError::SceneTree)?;
    let body = delta.encode_body().map_err(ReplicationError::SceneTree)?;
    Ok(body.len().saturating_sub(DELTA_BODY_HEADER))
}

/// Returns the exact body bytes one residency op adds on top of the body header.
fn residency_op_cost(op: &ResidencyOp) -> Result<usize, ReplicationError> {
    let mut sections = ResidencyDeltaSections::default();
    match op {
        ResidencyOp::TreeRegister(key) => sections.tree_registrations.push(*key),
        ResidencyOp::TreeRemove(key) => sections.tree_removals.push(*key),
        ResidencyOp::Rebinding(rebinding) => sections.tree_rebindings.push(rebinding.clone()),
        ResidencyOp::Variant(update) => sections.variant_updates.push(update.clone()),
    }
    let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)
        .map_err(ReplicationError::Residency)?;
    let body = delta.encode_body().map_err(ReplicationError::Residency)?;
    Ok(body.len().saturating_sub(DELTA_BODY_HEADER))
}

/// Builds the scene delta for the selected ops, or `None` when nothing survived.
fn build_scene_delta(
    base: SceneTreeVersion,
    target: SceneTreeVersion,
    ops: &[SceneOp],
) -> Result<Option<SceneTreeDelta>, ReplicationError> {
    if ops.is_empty() {
        return Ok(None);
    }
    let mut sections = SceneTreeDeltaSections::default();
    for op in ops {
        match op {
            SceneOp::TreeAdd(key) => sections.tree_additions.push(*key),
            SceneOp::TreeRemove(key) => sections.tree_removals.push(*key),
            SceneOp::InstanceAdd(add) => sections.instance_additions.push(add.clone()),
            SceneOp::InstanceRemove(reference) => sections.instance_removals.push(*reference),
            SceneOp::ComponentUpdate(update) => sections.component_updates.push(update.clone()),
            SceneOp::VariantUpdate(update) => sections.variant_updates.push(*update),
        }
    }
    SceneTreeDelta::new(base, target, sections)
        .map(Some)
        .map_err(ReplicationError::SceneTree)
}

/// Builds the residency delta for the selected ops, or `None` when nothing survived.
fn build_residency_delta(
    base: ResidencyVersion,
    target: ResidencyVersion,
    ops: &[ResidencyOp],
) -> Result<Option<ResidencyDelta>, ReplicationError> {
    if ops.is_empty() {
        return Ok(None);
    }
    let mut sections = ResidencyDeltaSections::default();
    for op in ops {
        match op {
            ResidencyOp::TreeRegister(key) => sections.tree_registrations.push(*key),
            ResidencyOp::TreeRemove(key) => sections.tree_removals.push(*key),
            ResidencyOp::Rebinding(rebinding) => sections.tree_rebindings.push(rebinding.clone()),
            ResidencyOp::Variant(update) => sections.variant_updates.push(update.clone()),
        }
    }
    ResidencyDelta::new(base, target, sections)
        .map(Some)
        .map_err(ReplicationError::Residency)
}

/// Encodes a scene delta into frames that fit the tick budget.
fn encode_scene_frames(
    delta: &SceneTreeDelta,
    budget: &ReplicationBudget,
) -> Result<Vec<Vec<u8>>, ReplicationError> {
    let protocol = SceneTreeBudget::new(
        budget.max_tick_bytes(),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(MAX_SCENE_TREE_CHUNKS),
    );
    delta
        .encode_frames(&protocol, budget.max_tick_bytes())
        .map_err(ReplicationError::SceneTree)
}

/// Encodes a residency delta into frames that fit the tick budget.
fn encode_residency_frames(
    delta: &ResidencyDelta,
    budget: &ReplicationBudget,
) -> Result<Vec<Vec<u8>>, ReplicationError> {
    let protocol = ResidencyBudget::new(
        budget.max_tick_bytes(),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
    );
    delta
        .encode_frames(&protocol, budget.max_tick_bytes())
        .map_err(ReplicationError::Residency)
}

/// Terrain work one planning round admitted, and what it refused.
#[derive(Debug, Default)]
struct TerrainAdmission {
    /// Queued tiles that may be scheduled this tick, in key order.
    ready: Vec<TerrainTileChange>,
    /// Offered tiles the queued change already superseded.
    superseded: usize,
    /// Queued tiles the client already moved past.
    stale: usize,
    /// Queued tiles that need a full replacement before they can be sent.
    requires_full: usize,
}

/// Merges this tick's authoritative changes into the pending set and gates them.
///
/// A tile holds a *queue*, not a slot, because terrain revisions form a chain:
/// `v1 -> v2` and `v2 -> v3` must both reach the client, or the second one has no
/// baseline. Three rules make the merge safe:
///
/// 1. Two edits derived from the same baseline collapse to the newest, so a burst
///    inside one tick ships once and the client is never asked to apply a
///    revision twice.
/// 2. An edit that extends the queued head is appended, keeping the chain intact.
/// 3. A full replacement always wins, because it needs no baseline — that is the
///    authority's repair path for exactly the drift an increment cannot cross.
///
/// Only the head of each queue is schedulable. A non-head change would require
/// the head to have been applied, so scheduling it alone would corrupt the tile.
///
/// Parking, not dropping, is the important half: a tile the budget postponed in
/// an earlier tick stays queued, so a cheap tick does not have to wait for the
/// authority to repeat itself.
fn admit_terrain(
    pending: &mut BTreeMap<TerrainTileKey, Vec<TerrainTileChange>>,
    held: &BTreeMap<TerrainTileKey, TerrainTileVersion>,
    offered: &[TerrainTileChange],
) -> TerrainAdmission {
    let mut admission = TerrainAdmission::default();
    for change in offered {
        let key = change.key();
        let queue = pending.entry(key).or_default();
        let newest_queued = queue.last().map(TerrainTileChange::target_version);
        if let Some(newest) = newest_queued {
            if newest >= change.target_version() {
                admission.superseded = admission.superseded.saturating_add(1);
                continue;
            }
        }
        if change.base_version().is_empty() {
            queue.clear();
            queue.push(change.clone());
            continue;
        }
        match queue.last() {
            None => queue.push(change.clone()),
            Some(last) => {
                if last.base_version() == change.base_version() {
                    // Same baseline, newer edit: the queued one is already stale.
                    admission.superseded = admission.superseded.saturating_add(1);
                    queue.pop();
                    queue.push(change.clone());
                } else if last.target_version() == change.base_version() {
                    queue.push(change.clone());
                } else {
                    // A gap the client cannot bridge with increments. Keep the
                    // queue as is and report it: the authority owes a full.
                    admission.requires_full = admission.requires_full.saturating_add(1);
                }
            }
        }
    }

    let mut settled: Vec<TerrainTileKey> = Vec::new();
    for (key, queue) in pending.iter() {
        let Some(head) = queue.first() else {
            settled.push(*key);
            continue;
        };
        match gate_tile(
            held.get(key).copied(),
            head.base_version(),
            head.target_version(),
        ) {
            TerrainTileGate::Apply => admission.ready.push(head.clone()),
            TerrainTileGate::AlreadyCurrent => settled.push(*key),
            TerrainTileGate::Stale { .. } => {
                admission.stale = admission.stale.saturating_add(1);
                settled.push(*key);
            }
            TerrainTileGate::RequiresFull { .. } => {
                admission.requires_full = admission.requires_full.saturating_add(1);
            }
        }
    }
    for key in settled {
        pending.remove(&key);
    }
    admission
}

/// Builds the terrain delta for the selected tiles, or `None` when none survived.
fn build_terrain_delta(
    base: u64,
    target: u64,
    ops: &[TerrainTileChange],
) -> Result<Option<TerrainDelta>, ReplicationError> {
    if ops.is_empty() {
        return Ok(None);
    }
    let mut tiles = ops.to_vec();
    tiles.sort_by_key(|change| change.key());
    TerrainDelta::new(base, target, tiles)
        .map(Some)
        .map_err(ReplicationError::Terrain)
}

/// Encodes a terrain delta into one frame that fits the tick budget.
///
/// The planner already charged every tile, so this only has to make the framing
/// agree: the permitted chunk body is the tick minus one frame overhead and the
/// terrain body header, which leaves exactly one frame for any selection
/// [`select`] accepted. A second frame would mean the accounting and the encoder
/// disagree, and the tick budget check in [`ConnectionReplication::plan`] then
/// rejects the round instead of shipping it.
fn encode_terrain_frames(
    delta: &TerrainDelta,
    budget: &ReplicationBudget,
) -> Result<Vec<Vec<u8>>, ReplicationError> {
    let protocol = TerrainBudget::new(
        budget.max_tick_bytes(),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        u32::MAX,
        TerrainRatio::WHOLE,
    );
    let max_chunk_body = budget
        .max_tick_bytes()
        .saturating_sub(FRAME_OVERHEAD + TERRAIN_BODY_HEADER);
    delta
        .encode_frames(&protocol, max_chunk_body)
        .map_err(ReplicationError::Terrain)
}

/// Records the tiles a resync shipped and returns them in canonical order.
///
/// A resync rebuilds the client from zero, so every tile must be a full
/// replacement with an empty base version. Refusing an incremental one is the
/// point: a client that just dropped its view has no baseline for an increment,
/// and silently skipping it would leave a hole.
fn resync_terrain_tiles(
    held: &mut BTreeMap<TerrainTileKey, TerrainTileVersion>,
    offered: &[TerrainTileChange],
) -> Result<Vec<TerrainTileChange>, ReplicationError> {
    let mut tiles = offered.to_vec();
    tiles.sort_by_key(|change| change.key());
    for change in &tiles {
        match gate_tile(None, change.base_version(), change.target_version()) {
            TerrainTileGate::Apply => {
                held.insert(change.key(), change.target_version());
            }
            gate => {
                return Err(ReplicationError::Terrain(TerrainError::TileRefused {
                    key: change.key(),
                    gate,
                }));
            }
        }
    }
    Ok(tiles)
}

#[cfg(test)]
#[path = "../text/unit/aoi_bandwidth_tests.rs"]
mod aoi_bandwidth_tests;

#[cfg(test)]
#[path = "../text/unit/bandwidth_compression_tests.rs"]
mod bandwidth_compression_tests;

#[cfg(test)]
#[path = "../text/unit/terrain_edit_delta_tests.rs"]
mod terrain_edit_delta_tests;
