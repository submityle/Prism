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
/// Lower variants win. The order is the contract: a new member is replicated
/// before a state change, a state change before a leave notification, and
/// speculative prefetch is the only class that is dropped under pressure.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TrafficPriority {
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
            Self::NewlyEntered => 0,
            Self::StateChanged => 1,
            Self::LeaveNotification => 2,
            Self::SpeculativePrefetch => 3,
        }
    }

    /// Returns every priority in rank order.
    pub const ALL: [Self; 4] = [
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
}

impl ReplicationStream {
    /// Returns every stream in canonical order.
    pub const ALL: [Self; 2] = [Self::SceneTree, Self::Residency];

    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SceneTree => "scene_tree",
            Self::Residency => "residency",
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
}

impl AoiResyncDirective {
    /// Creates a directive with explicit stream flags.
    pub const fn new(scene_tree: bool, residency: bool) -> Self {
        Self {
            scene_tree,
            residency,
        }
    }

    /// Requests both streams.
    pub const fn both() -> Self {
        Self::new(true, true)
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

    /// Returns whether any stream needs a full snapshot.
    pub const fn any(&self) -> bool {
        self.scene_tree || self.residency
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
    selected_by_priority: [usize; 4],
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
    scene_tree: Option<SceneTreeDelta>,
    residency: Option<ResidencyDelta>,
    retractions: BTreeSet<AoiRetraction>,
    stats: AoiTickStats,
}

impl AoiPlan {
    /// Iterates every encoded frame, scene tree first.
    pub fn frames(&self) -> impl Iterator<Item = &[u8]> + '_ {
        self.scene_frames
            .iter()
            .map(|frame| frame.as_slice())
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

    /// Returns the scene tree payload carried by the frames, when any.
    pub fn scene_tree(&self) -> Option<&SceneTreeDelta> {
        self.scene_tree.as_ref()
    }

    /// Returns the residency payload carried by the frames, when any.
    pub fn residency(&self) -> Option<&ResidencyDelta> {
        self.residency.as_ref()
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
            && self.retractions.is_empty()
    }

    /// Returns the encoded byte total of this round.
    pub fn total_bytes(&self) -> usize {
        self.scene_frames
            .iter()
            .chain(self.residency_frames.iter())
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

/// One op selected for encoding, paired with its scheduling metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
enum PlannedOp {
    Scene(SceneOp),
    Residency(ResidencyOp),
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
    section: u8,
    tree: SceneTreeKey,
    local: u64,
    cost: usize,
    op: PlannedOp,
}

impl Item {
    fn sort_key(&self) -> (u8, ReplicationStream, u8, SceneTreeKey, u64) {
        (
            self.priority.rank(),
            self.stream,
            self.section,
            self.tree,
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
    /// # Errors
    ///
    /// Returns [`ReplicationError::InvalidBudget`] for a fail-closed budget,
    /// [`ReplicationError::BudgetExceeded`] when the interest snapshot, the
    /// deferred queue, or a single mandatory op cannot fit, and
    /// [`ReplicationError::TickNotMonotonic`] when `tick` does not advance the
    /// last planned generation. On any error this connection is left
    /// byte-identical.
    pub fn plan(
        &mut self,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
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
        let bytes_used = scene_frames
            .iter()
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
        if scene_selected.is_some() || residency_selected.is_some() {
            self.published = tick;
        }
        self.planned = tick;
        self.filter.commit(preview);
        self.commit_rate_preview(rate_preview);

        let stats = AoiTickStats {
            offered_ops,
            selected_ops: selection.scene_ops.len() + selection.residency_ops.len(),
            deferred_ops: selection.deferred,
            dropped_ops: selection.dropped,
            rate_limited_ops,
            bytes_used,
            byte_budget: budget.max_tick_bytes(),
            retractions: retractions.len(),
            selected_by_priority: selection.selected_by_priority,
        };
        if scene_frames.is_empty() && residency_frames.is_empty() && retractions.is_empty() {
            return Ok(AoiTick::Plan(Box::new(AoiPlan {
                scene_frames,
                residency_frames,
                scene_tree: None,
                residency: None,
                retractions,
                stats,
            })));
        }
        Ok(AoiTick::Plan(Box::new(AoiPlan {
            scene_frames,
            residency_frames,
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
    /// Returns the same budget, interest, and encoder errors as [`Self::plan`].
    pub fn resync(
        &mut self,
        budget: &ReplicationBudget,
        tick: u64,
        scene: &SceneTreeState,
        residency: &ResidencyState,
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

        let scene_frames = encode_scene_frames(&scene_snapshot, budget)?;
        let residency_frames = encode_residency_frames(&residency_snapshot, budget)?;
        let bytes_used = scene_frames
            .iter()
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
        let offered = scene_snapshot.op_count() + residency_snapshot.op_count();
        let scene_ops = scene_snapshot.op_count();
        let residency_ops = residency_snapshot.op_count();
        let mut selected_by_priority = [0usize; 4];
        selected_by_priority[TrafficPriority::NewlyEntered.rank() as usize] = offered;

        self.scene = scene_view;
        self.residency = residency_view;
        self.published = tick;
        self.planned = tick;
        self.known = true;
        self.filter.commit(preview);
        self.commit_rate_preview(rate_snapshot);

        Ok(AoiPlan {
            scene_frames,
            residency_frames,
            scene_tree: Some(scene_snapshot),
            residency: Some(residency_snapshot),
            retractions,
            stats: AoiTickStats {
                offered_ops: offered,
                selected_ops: scene_ops + residency_ops,
                deferred_ops: 0,
                dropped_ops: 0,
                rate_limited_ops: 0,
                bytes_used,
                byte_budget: budget.max_tick_bytes(),
                retractions: 0,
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
            worked.insert(item_subject(item, interest, residency));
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
        subjects: &[AoiSubject],
    ) -> Result<AoiTick, ReplicationError> {
        let connection = self
            .connections
            .get_mut(&id)
            .ok_or(ReplicationError::UnknownConnection(id))?;
        connection.plan(budget, tick, scene, residency, subjects)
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
            let outcome = connection.plan(budget, tick, scene, residency, connection_subjects)?;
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
    deferred: usize,
    dropped: usize,
    selected_by_priority: [usize; 4],
}

/// Returns true when an op of this priority obeys the interest grid.
///
/// Removals and speculative prefetches are exempt. A removal must never wait
/// for a ring window, and a prefetch op is already best-effort: it is dropped
/// rather than deferred, so gating it could only delay a warm-up.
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
fn item_subject(item: &Item, interest: &AoiInterest, residency: &ResidencyState) -> AoiTarget {
    let tree_level = match &item.op {
        PlannedOp::Scene(op) => matches!(op, SceneOp::TreeAdd(_) | SceneOp::TreeRemove(_)),
        PlannedOp::Residency(_) => true,
    };
    if tree_level {
        replication_subject(interest, residency, item.tree, None)
    } else {
        replication_subject(
            interest,
            residency,
            item.tree,
            Some(LocalInstanceId(item.local)),
        )
    }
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
                || preview.is_admitted(item_subject(item, interest, residency))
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
        deferred: 0,
        dropped: 0,
        selected_by_priority: [0usize; 4],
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
            };
            let needs_tree = match &item.op {
                PlannedOp::Scene(
                    SceneOp::InstanceAdd(_)
                    | SceneOp::InstanceRemove(_)
                    | SceneOp::ComponentUpdate(_)
                    | SceneOp::VariantUpdate(_),
                ) => Some(item.tree),
                PlannedOp::Residency(ResidencyOp::Rebinding(_) | ResidencyOp::Variant(_)) => {
                    Some(item.tree)
                }
                _ => None,
            };
            if let Some(tree) = needs_tree {
                let (new_trees, trees) = match item.stream {
                    ReplicationStream::SceneTree => (scene_new_trees, &scene_trees),
                    ReplicationStream::Residency => (residency_new_trees, &residency_trees),
                };
                if new_trees.contains(&tree) && !trees.contains(&tree) {
                    blocked.push(index);
                    continue;
                }
            }
            let needed = if stream_started {
                item.cost
            } else {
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
        if items[index].priority == TrafficPriority::SpeculativePrefetch {
            selection.dropped = selection.dropped.saturating_add(1);
        } else {
            selection.deferred = selection.deferred.saturating_add(1);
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
        section: op.section(),
        tree: op.tree(),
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
        section: op.section(),
        tree: op.tree(),
        local: 0,
        cost,
        op: PlannedOp::Residency(op),
    });
    Ok(())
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

#[cfg(test)]
#[path = "../text/unit/aoi_bandwidth_tests.rs"]
mod aoi_bandwidth_tests;

#[cfg(test)]
#[path = "../text/unit/bandwidth_compression_tests.rs"]
mod bandwidth_compression_tests;
