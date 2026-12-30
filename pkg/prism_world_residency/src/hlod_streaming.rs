//! Deterministic HLOD level selection and residency/streaming request generation.
//!
//! [`HlodStreamingSelector`] joins the HLOD declaration table
//! ([`HlodCluster`]) to the residency vocabulary: one pass turns a view origin
//! plus a cluster table into (a) the level each cluster displays, (b) the
//! residency/streaming requests required to get there, and (c) a summary that
//! explains every cluster that deliberately did *not* move.
//!
//! The pass is split into a read-only derivation phase and an infallible commit
//! phase. Every fallible check (configuration, cluster count, duplicate
//! identities, level indices, strict budget admission) happens before the first
//! mutation, so a rejected pass leaves [`HlodStreamingState`] byte-for-byte
//! untouched instead of committing a prefix of the plan.
//!
//! All inputs and outputs are integers, so replay is bit-identical and
//! independent of caller iteration order. The selector owns no allocator state
//! beyond the plan it returns.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use crate::hlod::HlodCluster;

/// Deterministic Euclidean distance between two integer world positions.
///
/// The squared distance is accumulated exactly in `u128` and reduced to its
/// integer square root, so no `f32` rounding, platform libm, or summation order
/// can influence the value. Distances beyond `u32::MAX` saturate to
/// `u32::MAX`, which is farther than any level boundary a caller can declare.
pub fn hlod_distance_units(from: [i32; 3], to: [i32; 3]) -> u32 {
    let mut sum = 0_u128;
    for (lhs, rhs) in from.iter().zip(to.iter()) {
        let delta = i64::from(*lhs) - i64::from(*rhs);
        let squared = u128::from(delta.unsigned_abs());
        sum += squared * squared;
    }
    // `sqrt(u64::MAX)` is exactly `u32::MAX`, so saturating here cannot lose a
    // representable level boundary.
    let clamped = sum.min(u128::from(u64::MAX)) as u64;
    // The root of a value at most `u64::MAX` is at most `u32::MAX`, so the
    // fallback is unreachable; `unwrap_or` keeps the function total without a
    // panic path (clippy::manual_unwrap_or requires exactly this form).
    u32::try_from(clamped.isqrt()).unwrap_or(u32::MAX)
}

/// Camera/view input that drives HLOD level selection.
///
/// Only the origin participates in selection today; the struct exists so that
/// a future frustum or velocity term does not change the selector signature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodView {
    /// View origin in integer world units.
    pub origin: [i32; 3],
}

impl HlodView {
    /// Creates a view at `origin`.
    pub const fn new(origin: [i32; 3]) -> Self {
        Self { origin }
    }
}

/// One HLOD cluster bound to a placement and a per-level work cost.
///
/// [`HlodCluster`] itself carries only identity, members, and level
/// declarations; residency needs a center to measure distance from and a work
/// cost to charge against the pass work budget. Both live here so the
/// declaration stays engine-neutral.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodStreamingCluster {
    cluster: HlodCluster,
    center: [i32; 3],
    level_work: Vec<u64>,
}

impl HlodStreamingCluster {
    /// Binds `cluster` to a placement and one work cost per declared level.
    ///
    /// `level_work` must have exactly one entry per level; the mapping is
    /// positional, so `level_work[n]` is the cost of `cluster.levels()[n]`.
    pub fn new(
        cluster: HlodCluster,
        center: [i32; 3],
        level_work: Vec<u64>,
    ) -> Result<Self, HlodStreamingError> {
        if level_work.len() != cluster.levels().len() {
            return Err(HlodStreamingError::LevelWorkMismatch {
                cluster_id: cluster.id(),
                levels: cluster.levels().len() as u32,
                work_entries: level_work.len() as u32,
            });
        }
        Ok(Self {
            cluster,
            center,
            level_work,
        })
    }

    /// Returns the HLOD declaration.
    pub const fn cluster(&self) -> &HlodCluster {
        &self.cluster
    }

    /// Returns the stable cluster identity.
    pub const fn id(&self) -> u64 {
        self.cluster.id()
    }

    /// Returns the placement used for distance measurement.
    pub const fn center(&self) -> [i32; 3] {
        self.center
    }

    /// Returns the work charged for loading `level`.
    pub fn level_work(&self, level: u32) -> Option<u64> {
        self.level_work.get(level as usize).copied()
    }
}

/// Residency slot state of one HLOD level inside one cluster.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodAssetState {
    /// A load request is outstanding; the level occupies the cluster but may
    /// not be displayed. This is the placeholder state.
    Requested,
    /// The level is resident and may be displayed.
    Ready,
}

impl HlodAssetState {
    /// Returns whether the level can be displayed.
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }
}

/// Committed residency of one cluster.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HlodClusterResidency {
    /// Level currently displayed; `None` until a level is ready.
    display: Option<u32>,
    /// Every resident level with its slot state, ordered by level index.
    residence: BTreeMap<u32, HlodAssetState>,
}

impl HlodClusterResidency {
    /// Returns the displayed level, or `None` while nothing is resident yet.
    pub const fn display_level(&self) -> Option<u32> {
        self.display
    }

    /// Returns the resident levels in ascending level order.
    pub const fn residence(&self) -> &BTreeMap<u32, HlodAssetState> {
        &self.residence
    }

    /// Returns the slot state of `level`.
    pub fn state_of(&self, level: u32) -> Option<HlodAssetState> {
        self.residence.get(&level).copied()
    }

    /// Returns every resident level that is ready to display.
    pub fn ready_levels(&self) -> impl Iterator<Item = u32> + '_ {
        self.residence
            .iter()
            .filter(|(_, state)| state.is_ready())
            .map(|(level, _)| *level)
    }

    /// Returns whether at least one level is ready, which is the no-gap
    /// precondition for releasing anything.
    pub fn has_ready(&self) -> bool {
        self.residence.values().any(|state| state.is_ready())
    }
}

/// Committed residency for every cluster the selector has seen.
///
/// This is the only mutable input of a pass. It never holds scene truth: it is
/// the residency ledger the selector owns, and it is keyed by the stable
/// cluster identity rather than by slice position.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HlodStreamingState {
    clusters: BTreeMap<u64, HlodClusterResidency>,
}

impl HlodStreamingState {
    /// Creates an empty ledger with nothing resident.
    pub const fn new() -> Self {
        Self {
            clusters: BTreeMap::new(),
        }
    }

    /// Returns the committed residency of `cluster_id`.
    pub fn cluster(&self, cluster_id: u64) -> Option<&HlodClusterResidency> {
        self.clusters.get(&cluster_id)
    }

    /// Returns the displayed level of `cluster_id`.
    pub fn display_level(&self, cluster_id: u64) -> Option<u32> {
        self.clusters
            .get(&cluster_id)
            .and_then(HlodClusterResidency::display_level)
    }

    /// Seeds a resident level without a prior request.
    ///
    /// This is the warm-start/restore entry point: it models a cluster whose
    /// asset is already in memory when the pass begins. The first seeded level
    /// becomes the displayed level so a restored cluster never starts blank.
    pub fn insert_ready(
        &mut self,
        cluster: &HlodStreamingCluster,
        level: u32,
    ) -> Result<(), HlodStreamingError> {
        if level as usize >= cluster.cluster().levels().len() {
            return Err(HlodStreamingError::LevelIndex {
                cluster_id: cluster.id(),
                level,
            });
        }
        let residency = self.clusters.entry(cluster.id()).or_default();
        residency.residence.insert(level, HlodAssetState::Ready);
        if residency.display.is_none() {
            residency.display = Some(level);
        }
        Ok(())
    }

    /// Applies a completion backfill for a level this pass previously
    /// requested.
    ///
    /// Reporting a completion for a level that was never requested is a bug in
    /// the IO layer, not a residency event, so it is rejected instead of
    /// silently materializing an unrequested asset.
    pub fn mark_ready(
        &mut self,
        cluster: &HlodStreamingCluster,
        level: u32,
    ) -> Result<(), HlodStreamingError> {
        if level as usize >= cluster.cluster().levels().len() {
            return Err(HlodStreamingError::LevelIndex {
                cluster_id: cluster.id(),
                level,
            });
        }
        let residency = self.clusters.entry(cluster.id()).or_default();
        match residency.residence.get_mut(&level) {
            Some(state) => {
                *state = HlodAssetState::Ready;
                Ok(())
            }
            None => Err(HlodStreamingError::UnexpectedCompletion {
                cluster_id: cluster.id(),
                level,
            }),
        }
    }
}

/// Budget dimension a pass clipped against.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodStreamingBudgetKind {
    /// Number of clusters accepted in one pass.
    Clusters,
    /// Number of level switches committed in one pass.
    Transitions,
    /// Number of streaming requests emitted in one pass.
    Requests,
    /// Sum of request work units admitted in one pass.
    Work,
}

/// Hard per-pass limits.
///
/// Cluster count is a structural limit and always rejects the pass. The other
/// three are per-pass capacities: excess work is clipped, counted, and reported
/// rather than committed, and strict admission turns any clipping into a
/// rejection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodStreamingBudget {
    /// Maximum number of clusters one pass may evaluate.
    pub max_clusters: u32,
    /// Maximum number of level switches one pass may commit.
    pub max_transitions: u32,
    /// Maximum number of requests one pass may emit.
    pub max_requests: u32,
    /// Maximum request work one pass may admit.
    pub max_work: u64,
}

impl HlodStreamingBudget {
    /// Creates a budget. Every limit must be at least one.
    pub const fn new(
        max_clusters: u32,
        max_transitions: u32,
        max_requests: u32,
        max_work: u64,
    ) -> Self {
        Self {
            max_clusters,
            max_transitions,
            max_requests,
            max_work,
        }
    }
}

/// How a pass reacts to work that does not fit the remaining capacity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodAdmission {
    /// Clip the excess, keep the committed state consistent, and count it.
    Defer,
    /// Reject the whole pass, leaving the committed state untouched.
    Strict,
}

/// Selection and streaming policy for [`HlodStreamingSelector`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodStreamingConfig {
    /// Hard per-pass limits.
    pub budget: HlodStreamingBudget,
    /// Headroom, in world units, before the next coarser boundary at which the
    /// next level is prefetched. Zero disables speculative requests.
    pub prefetch_margin: u32,
    /// Deadline grace for a level that completes a cross-fade while another
    /// level of the same cluster is already ready.
    pub crossfade_grace_ticks: u64,
    /// Deadline grace for a speculative prefetch. Never smaller than
    /// `crossfade_grace_ticks`.
    pub prefetch_grace_ticks: u64,
    /// Reaction to capacity exhaustion.
    pub admission: HlodAdmission,
}

impl HlodStreamingConfig {
    /// Creates a deferring configuration.
    pub const fn new(
        budget: HlodStreamingBudget,
        prefetch_margin: u32,
        crossfade_grace_ticks: u64,
        prefetch_grace_ticks: u64,
    ) -> Self {
        Self {
            budget,
            prefetch_margin,
            crossfade_grace_ticks,
            prefetch_grace_ticks,
            admission: HlodAdmission::Defer,
        }
    }

    /// Returns a copy of this configuration with a different admission policy.
    pub const fn with_admission(mut self, admission: HlodAdmission) -> Self {
        self.admission = admission;
        self
    }

    const fn validate(&self) -> Result<(), HlodStreamingError> {
        if self.budget.max_clusters == 0
            || self.budget.max_transitions == 0
            || self.budget.max_requests == 0
            || self.budget.max_work == 0
            || self.prefetch_grace_ticks < self.crossfade_grace_ticks
        {
            return Err(HlodStreamingError::InvalidConfig);
        }
        Ok(())
    }

    /// Returns the deadline grace granted to a request of this urgency.
    const fn grace_ticks(self, urgency: HlodUrgency) -> u64 {
        match urgency {
            HlodUrgency::Critical | HlodUrgency::Release => 0,
            HlodUrgency::Crossfade => self.crossfade_grace_ticks,
            HlodUrgency::Prefetch => self.prefetch_grace_ticks,
        }
    }
}

/// Why a request exists, ordered from most to least urgent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodUrgency {
    /// Nothing in the cluster is ready, so this load is the only thing standing
    /// between the cluster and an empty screen.
    Critical,
    /// Another level of the cluster is displayed; this load completes or
    /// replaces it.
    Crossfade,
    /// Speculative load ahead of an approaching boundary.
    Prefetch,
    /// Free an asset whose replacement is already ready.
    Release,
}

impl HlodUrgency {
    /// Returns the request priority. Larger wins.
    pub const fn priority(self) -> u8 {
        match self {
            Self::Critical => 3,
            Self::Crossfade => 2,
            Self::Prefetch => 1,
            Self::Release => 0,
        }
    }
}

/// Direction a request applies to the asset service.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodRequestKind {
    /// Materialize the asset.
    Load,
    /// Free the asset.
    Release,
}

/// One residency/streaming request emitted by a pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodStreamingRequest {
    /// Stable cluster identity.
    pub cluster_id: u64,
    /// Level index inside the cluster.
    pub level: u32,
    /// Stable asset handle supplied by the level declaration.
    pub asset_key: u64,
    /// Load or release.
    pub kind: HlodRequestKind,
    /// Urgency class, which is also the admission priority.
    pub urgency: HlodUrgency,
    /// Tick by which the asset should be ready. Deadlines are advisory: the
    /// selector never re-issues an identical request, so an expired deadline
    /// does not turn into a request storm.
    pub deadline_tick: u64,
    /// Work charged against the pass work budget; releases cost nothing.
    pub work: u64,
}

impl HlodStreamingRequest {
    /// Returns the admission priority. Larger wins.
    pub const fn priority(&self) -> u8 {
        self.urgency.priority()
    }
}

/// Direction of a committed level change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodSwitchDirection {
    /// The first level committed for the cluster.
    Initialize,
    /// A finer level replaced a coarser one.
    Refine,
    /// A coarser level replaced a finer one.
    Coarsen,
}

/// Why one cluster ended the pass in the level it did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodDecisionReason {
    /// Distance selected the displayed level; nothing changed.
    Stable,
    /// A different level is inside the transition band, so hysteresis holds the
    /// displayed level. The candidate is the level distance alone would pick.
    Hysteresis {
        /// Level selected by distance alone.
        candidate: u32,
    },
    /// The selected level is not resident yet; the displayed level stays until
    /// the load completes.
    AwaitingAsset {
        /// Level the pass is waiting for.
        target: u32,
    },
    /// The selected level is ready, but the frame transition budget is spent.
    TransitionBudget {
        /// Level that was deferred.
        target: u32,
    },
    /// The level changed this pass.
    Switched {
        /// Level displayed before the pass.
        from: Option<u32>,
        /// Level displayed after the pass.
        to: u32,
        /// Direction of the change.
        direction: HlodSwitchDirection,
    },
}

/// Per-cluster selection summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterDecision {
    /// Stable cluster identity.
    pub cluster_id: u64,
    /// Distance from the view origin in world units.
    pub distance: u32,
    /// Level selected by distance alone, ignoring hysteresis.
    pub candidate_level: u32,
    /// Level selected by distance with hysteresis, ignoring residency.
    pub target_level: u32,
    /// Level displayed before the pass.
    pub from_level: Option<u32>,
    /// Level displayed after the pass.
    pub to_level: Option<u32>,
    /// Why the cluster ended where it did.
    pub reason: HlodDecisionReason,
}

/// Counts of work that was clipped instead of committed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodDeferralCounts {
    /// Clusters held back by the transition budget.
    pub transitions: u32,
    /// Requests held back by the request budget.
    pub requests: u32,
    /// Requests held back by the work budget.
    pub work: u32,
}

impl HlodDeferralCounts {
    /// Returns the total number of clipped items.
    pub const fn total(self) -> u32 {
        self.transitions
            .saturating_add(self.requests)
            .saturating_add(self.work)
    }

    /// Returns the count for `kind`. [`HlodStreamingBudgetKind::Clusters`] is always
    /// zero because exceeding it rejects the pass instead of clipping it.
    pub const fn of(self, kind: HlodStreamingBudgetKind) -> u32 {
        match kind {
            HlodStreamingBudgetKind::Clusters => 0,
            HlodStreamingBudgetKind::Transitions => self.transitions,
            HlodStreamingBudgetKind::Requests => self.requests,
            HlodStreamingBudgetKind::Work => self.work,
        }
    }

    fn record(&mut self, kind: HlodStreamingBudgetKind) {
        match kind {
            HlodStreamingBudgetKind::Clusters => {}
            HlodStreamingBudgetKind::Transitions => {
                self.transitions = self.transitions.saturating_add(1);
            }
            HlodStreamingBudgetKind::Requests => {
                self.requests = self.requests.saturating_add(1);
            }
            HlodStreamingBudgetKind::Work => {
                self.work = self.work.saturating_add(1);
            }
        }
    }
}

/// Complete, replayable output of one selection pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodStreamingPlan {
    /// Tick the pass was derived for.
    pub tick: u64,
    /// One decision per evaluated cluster, ordered by cluster identity.
    pub selections: Vec<HlodClusterDecision>,
    /// Requests in admission order: loads by descending priority then
    /// ascending distance, followed by releases by identity.
    pub requests: Vec<HlodStreamingRequest>,
    /// Work clipped instead of committed.
    pub deferrals: HlodDeferralCounts,
    /// Work admitted by this pass.
    pub work_used: u64,
}

impl HlodStreamingPlan {
    /// Returns the decisions that changed a displayed level.
    pub fn switches(&self) -> impl Iterator<Item = &HlodClusterDecision> {
        self.selections
            .iter()
            .filter(|decision| matches!(decision.reason, HlodDecisionReason::Switched { .. }))
    }

    /// Returns a stable hash of the complete plan.
    ///
    /// Two passes over the same input produce the same value; the hash exists so
    /// a caller can log or compare a plan without retaining every record.
    pub fn digest(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        digest_mix(&mut hash, self.tick);
        digest_mix(&mut hash, self.selections.len() as u64);
        for decision in &self.selections {
            digest_mix(&mut hash, decision.cluster_id);
            digest_mix(&mut hash, u64::from(decision.distance));
            digest_mix(&mut hash, u64::from(decision.candidate_level));
            digest_mix(&mut hash, u64::from(decision.target_level));
            digest_mix(&mut hash, option_u64(decision.from_level));
            digest_mix(&mut hash, option_u64(decision.to_level));
            match decision.reason {
                HlodDecisionReason::Stable => digest_mix(&mut hash, 0),
                HlodDecisionReason::Hysteresis { candidate } => {
                    digest_mix(&mut hash, 1);
                    digest_mix(&mut hash, u64::from(candidate));
                }
                HlodDecisionReason::AwaitingAsset { target } => {
                    digest_mix(&mut hash, 2);
                    digest_mix(&mut hash, u64::from(target));
                }
                HlodDecisionReason::TransitionBudget { target } => {
                    digest_mix(&mut hash, 3);
                    digest_mix(&mut hash, u64::from(target));
                }
                HlodDecisionReason::Switched {
                    from,
                    to,
                    direction,
                } => {
                    digest_mix(&mut hash, 4);
                    digest_mix(&mut hash, option_u64(from));
                    digest_mix(&mut hash, u64::from(to));
                    digest_mix(
                        &mut hash,
                        u64::from(u8::from(direction == HlodSwitchDirection::Coarsen)),
                    );
                }
            }
        }
        digest_mix(&mut hash, self.requests.len() as u64);
        for request in &self.requests {
            digest_mix(&mut hash, request.cluster_id);
            digest_mix(&mut hash, u64::from(request.level));
            digest_mix(&mut hash, request.asset_key);
            digest_mix(&mut hash, u64::from(request.kind == HlodRequestKind::Load));
            digest_mix(&mut hash, u64::from(request.priority()));
            digest_mix(&mut hash, request.deadline_tick);
            digest_mix(&mut hash, request.work);
        }
        digest_mix(&mut hash, u64::from(self.deferrals.transitions));
        digest_mix(&mut hash, u64::from(self.deferrals.requests));
        digest_mix(&mut hash, u64::from(self.deferrals.work));
        digest_mix(&mut hash, self.work_used);
        hash
    }
}

/// Errors returned by the HLOD streaming selector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodStreamingError {
    /// The per-level work table does not match the level declaration.
    LevelWorkMismatch {
        /// Stable cluster identity.
        cluster_id: u64,
        /// Number of declared levels.
        levels: u32,
        /// Number of supplied work entries.
        work_entries: u32,
    },
    /// Two clusters share one stable identity.
    DuplicateCluster(u64),
    /// A count or work limit was exceeded before any output was produced.
    CountBudgetExceeded {
        /// Budget that was exceeded.
        kind: HlodStreamingBudgetKind,
        /// Amount the pass required.
        required: u64,
        /// Configured limit.
        limit: u64,
    },
    /// Strict admission clipped work and therefore rejected the whole pass.
    Deferred {
        /// First budget that clipped.
        kind: HlodStreamingBudgetKind,
    },
    /// A level index is outside the cluster declaration.
    LevelIndex {
        /// Stable cluster identity.
        cluster_id: u64,
        /// Rejected level index.
        level: u32,
    },
    /// A completion was reported for a level that was never requested.
    UnexpectedCompletion {
        /// Stable cluster identity.
        cluster_id: u64,
        /// Level that was never requested.
        level: u32,
    },
    /// The streaming configuration is internally inconsistent.
    InvalidConfig,
}

impl fmt::Display for HlodStreamingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LevelWorkMismatch {
                cluster_id,
                levels,
                work_entries,
            } => write!(
                f,
                "HLOD cluster {cluster_id} declares {levels} levels but {work_entries} work entries"
            ),
            Self::DuplicateCluster(cluster_id) => {
                write!(f, "duplicate HLOD streaming cluster {cluster_id}")
            }
            Self::CountBudgetExceeded {
                kind,
                required,
                limit,
            } => write!(
                f,
                "HLOD streaming {kind:?} budget exceeded: required {required}, limit {limit}"
            ),
            Self::Deferred { kind } => {
                write!(f, "HLOD streaming pass deferred work: {kind:?} budget")
            }
            Self::LevelIndex { cluster_id, level } => {
                write!(f, "HLOD cluster {cluster_id} has no level {level}")
            }
            Self::UnexpectedCompletion { cluster_id, level } => write!(
                f,
                "HLOD cluster {cluster_id} reported completion for unrequested level {level}"
            ),
            Self::InvalidConfig => f.write_str("invalid HLOD streaming configuration"),
        }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn digest_mix(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

const fn option_u64(value: Option<u32>) -> u64 {
    match value {
        Some(level) => level as u64 + 1,
        None => 0,
    }
}

/// Derivation result for one cluster, produced before anything is committed.
struct DerivedCluster {
    /// Position of the cluster in the caller slice, used for asset lookups.
    index: usize,
    cluster_id: u64,
    distance: u32,
    candidate: u32,
    target: u32,
    from_level: Option<u32>,
    /// Levels that must stay resident after the pass, ascending and unique.
    wanted: Vec<u32>,
    /// Whether the hysteresis target is already ready.
    target_ready: bool,
    /// Whether any level of the cluster is ready before the pass.
    has_ready: bool,
    /// Whether the pass commits a level switch for this cluster.
    switched: bool,
    /// Displayed level after the pass.
    effective_display: Option<u32>,
}

/// One load candidate before budget admission.
struct LoadCandidate {
    cluster_id: u64,
    distance: u32,
    level: u32,
    urgency: HlodUrgency,
    deadline_tick: u64,
    work: u64,
    asset_key: u64,
}

/// Deterministic HLOD level selector and request generator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodStreamingSelector {
    config: HlodStreamingConfig,
}

impl HlodStreamingSelector {
    /// Creates a selector after validating the configuration.
    pub fn new(config: HlodStreamingConfig) -> Result<Self, HlodStreamingError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the configuration used by this selector.
    pub const fn config(&self) -> HlodStreamingConfig {
        self.config
    }

    /// Runs one selection pass and commits it to `state`.
    ///
    /// The cluster table is processed in stable identity order, so permuting it
    /// cannot change the result. Levels are only switched when the target is
    /// already ready, and an asset is only released when another ready level of
    /// the same cluster survives, so a pass can never open a residency gap.
    ///
    /// On [`HlodAdmission::Strict`] the pass rejects when any work would be
    /// clipped; because every fallible step precedes the commit phase, `state`
    /// is unchanged in that case.
    pub fn plan(
        &self,
        tick: u64,
        view: HlodView,
        clusters: &[HlodStreamingCluster],
        state: &mut HlodStreamingState,
    ) -> Result<HlodStreamingPlan, HlodStreamingError> {
        let config = self.config;
        config.validate()?;
        if clusters.len() > config.budget.max_clusters as usize {
            return Err(HlodStreamingError::CountBudgetExceeded {
                kind: HlodStreamingBudgetKind::Clusters,
                required: clusters.len() as u64,
                limit: u64::from(config.budget.max_clusters),
            });
        }

        let mut order: Vec<usize> = Vec::with_capacity(clusters.len());
        order.extend(0..clusters.len());
        order.sort_by_key(|index| clusters[*index].id());
        for window in order.windows(2) {
            let duplicated = clusters[window[0]].id();
            if duplicated == clusters[window[1]].id() {
                return Err(HlodStreamingError::DuplicateCluster(duplicated));
            }
        }

        // Phase ①: derive every decision and every request without mutating.
        let mut derived: Vec<DerivedCluster> = Vec::with_capacity(order.len());
        for &index in &order {
            derived.push(derive_cluster(
                &config,
                clusters,
                index,
                view.origin,
                state,
            )?);
        }

        // Phase ②: admit level switches nearest-first.
        let mut deferrals = HlodDeferralCounts::default();
        let mut first_deferral: Option<HlodStreamingBudgetKind> = None;
        let mut switch_order: Vec<usize> = Vec::new();
        for (position, entry) in derived.iter().enumerate() {
            if entry.from_level != Some(entry.target) && entry.target_ready {
                switch_order.push(position);
            }
        }
        switch_order
            .sort_by_key(|position| (derived[*position].distance, derived[*position].cluster_id));
        let mut transitions_used = 0_u32;
        for &position in &switch_order {
            if transitions_used >= config.budget.max_transitions {
                deferrals.record(HlodStreamingBudgetKind::Transitions);
                first_deferral = first_deferral.or(Some(HlodStreamingBudgetKind::Transitions));
                continue;
            }
            let target = derived[position].target;
            derived[position].switched = true;
            derived[position].effective_display = Some(target);
            transitions_used = transitions_used.saturating_add(1);
        }

        // Phase ③: build load candidates for every wanted level that is neither
        // resident nor already requested. A requested level is a placeholder:
        // it stays resident and is never re-requested.
        let mut loads: Vec<LoadCandidate> = Vec::new();
        for entry in &derived {
            let residency = state.cluster(entry.cluster_id);
            let cluster = &clusters[entry.index];
            for &level in &entry.wanted {
                if residency.is_some_and(|slots| slots.residence.contains_key(&level)) {
                    continue;
                }
                let urgency = if entry.has_ready {
                    if level == entry.target || level == entry.candidate {
                        HlodUrgency::Crossfade
                    } else {
                        HlodUrgency::Prefetch
                    }
                } else {
                    HlodUrgency::Critical
                };
                let Some(level_decl) = cluster.cluster().levels().get(level as usize) else {
                    continue;
                };
                loads.push(LoadCandidate {
                    cluster_id: entry.cluster_id,
                    distance: entry.distance,
                    level,
                    urgency,
                    deadline_tick: tick.saturating_add(config.grace_ticks(urgency)),
                    work: cluster.level_work(level).unwrap_or(0),
                    asset_key: level_decl.asset_key,
                });
            }
        }
        loads.sort_by(|left, right| {
            right
                .urgency
                .priority()
                .cmp(&left.urgency.priority())
                .then_with(|| left.distance.cmp(&right.distance))
                .then_with(|| left.cluster_id.cmp(&right.cluster_id))
                .then_with(|| left.level.cmp(&right.level))
        });

        let mut requests: Vec<HlodStreamingRequest> = Vec::new();
        let mut admitted_loads: Vec<(u64, u32)> = Vec::new();
        let mut requests_used = 0_u32;
        let mut work_used = 0_u64;
        for load in loads {
            if requests_used >= config.budget.max_requests {
                deferrals.record(HlodStreamingBudgetKind::Requests);
                first_deferral = first_deferral.or(Some(HlodStreamingBudgetKind::Requests));
                continue;
            }
            if work_used.saturating_add(load.work) > config.budget.max_work {
                deferrals.record(HlodStreamingBudgetKind::Work);
                first_deferral = first_deferral.or(Some(HlodStreamingBudgetKind::Work));
                continue;
            }
            requests_used = requests_used.saturating_add(1);
            work_used = work_used.saturating_add(load.work);
            admitted_loads.push((load.cluster_id, load.level));
            requests.push(HlodStreamingRequest {
                cluster_id: load.cluster_id,
                level: load.level,
                asset_key: load.asset_key,
                kind: HlodRequestKind::Load,
                urgency: load.urgency,
                deadline_tick: load.deadline_tick,
                work: load.work,
            });
        }

        // Phase ④: release only what nothing retains, and only while a ready
        // level survives. This is the no-gap gate.
        //
        // A resident level survives when it is wanted, when it is displayed, or
        // when the camera is still inside the hysteresis band of the displayed
        // level and the level is one of its two neighbours. That last clause is
        // what makes the band jitter-proof: while the band is open the
        // cross-fade pair stays resident, so oscillating inside it cannot
        // alternate between requesting and releasing the same asset.
        let mut releases: Vec<(u64, u32, u64)> = Vec::new();
        for entry in &derived {
            let Some(residency) = state.cluster(entry.cluster_id) else {
                continue;
            };
            let mut retained = entry.wanted.clone();
            if let Some(level) = entry.effective_display {
                retained.push(level);
            }
            retained.sort_unstable();
            retained.dedup();
            let band_display = entry.effective_display.filter(|display| {
                let (low, high) = hysteresis_band(clusters[entry.index].cluster(), *display);
                low <= entry.distance && entry.distance < high
            });
            let keeps_ready = residency
                .ready_levels()
                .any(|level| retained.binary_search(&level).is_ok());
            if residency.has_ready() && !keeps_ready {
                continue;
            }
            for (&level, _) in residency.residence.iter() {
                if retained.binary_search(&level).is_ok() {
                    continue;
                }
                if let Some(display) = band_display
                    && level.abs_diff(display) <= 1
                {
                    continue;
                }
                let Some(level_decl) = clusters[entry.index].cluster().levels().get(level as usize)
                else {
                    continue;
                };
                releases.push((entry.cluster_id, level, level_decl.asset_key));
            }
        }
        releases.sort_by_key(|(cluster_id, level, _)| (*cluster_id, *level));
        let mut released: Vec<(u64, u32)> = Vec::new();
        for (cluster_id, level, asset_key) in releases {
            if requests_used >= config.budget.max_requests {
                deferrals.record(HlodStreamingBudgetKind::Requests);
                first_deferral = first_deferral.or(Some(HlodStreamingBudgetKind::Requests));
                continue;
            }
            requests_used = requests_used.saturating_add(1);
            released.push((cluster_id, level));
            requests.push(HlodStreamingRequest {
                cluster_id,
                level,
                asset_key,
                kind: HlodRequestKind::Release,
                urgency: HlodUrgency::Release,
                deadline_tick: tick,
                work: 0,
            });
        }

        if config.admission == HlodAdmission::Strict
            && let Some(kind) = first_deferral
        {
            return Err(HlodStreamingError::Deferred { kind });
        }

        // Phase ⑤: commit. Infallible, so a rejected pass never reaches here.
        let mut selections: Vec<HlodClusterDecision> = Vec::with_capacity(derived.len());
        for entry in &derived {
            selections.push(HlodClusterDecision {
                cluster_id: entry.cluster_id,
                distance: entry.distance,
                candidate_level: entry.candidate,
                target_level: entry.target,
                from_level: entry.from_level,
                to_level: entry.effective_display,
                reason: decision_reason(entry),
            });
        }
        for entry in &derived {
            let residency = state.clusters.entry(entry.cluster_id).or_default();
            residency.display = entry.effective_display;
        }
        for (cluster_id, level) in admitted_loads {
            let residency = state.clusters.entry(cluster_id).or_default();
            residency.residence.insert(level, HlodAssetState::Requested);
        }
        for (cluster_id, level) in released {
            let residency = state.clusters.entry(cluster_id).or_default();
            residency.residence.remove(&level);
        }

        Ok(HlodStreamingPlan {
            tick,
            selections,
            requests,
            deferrals,
            work_used,
        })
    }
}

/// Derives one cluster without mutating the ledger.
fn derive_cluster(
    config: &HlodStreamingConfig,
    clusters: &[HlodStreamingCluster],
    index: usize,
    origin: [i32; 3],
    state: &HlodStreamingState,
) -> Result<DerivedCluster, HlodStreamingError> {
    let cluster = &clusters[index];
    let cluster_id = cluster.id();
    let distance = hlod_distance_units(origin, cluster.center());
    let residency = state.cluster(cluster_id);
    let from_level = residency.and_then(HlodClusterResidency::display_level);
    let candidate = cluster.cluster().level_for_distance(distance) as u32;
    let target = match from_level {
        Some(level) => cluster
            .cluster()
            .transition_target(distance, level as usize)
            .map_err(|_| HlodStreamingError::LevelIndex { cluster_id, level })?
            as u32,
        None => candidate,
    };

    let mut wanted: Vec<u32> = Vec::with_capacity(3);
    if from_level != Some(target) {
        wanted.push(target);
    }
    if candidate != target {
        wanted.push(candidate);
    }
    if config.prefetch_margin > 0
        && let Some(level) =
            prefetch_level(cluster.cluster(), distance, target, config.prefetch_margin)
    {
        wanted.push(level);
    }
    wanted.sort_unstable();
    wanted.dedup();

    let target_ready =
        residency.is_some_and(|slots| slots.state_of(target) == Some(HlodAssetState::Ready));
    Ok(DerivedCluster {
        index,
        cluster_id,
        distance,
        candidate,
        target,
        from_level,
        wanted,
        target_ready,
        has_ready: residency.is_some_and(HlodClusterResidency::has_ready),
        switched: false,
        effective_display: from_level,
    })
}

/// Returns the `[low, high)` distance interval in which `display` is committed
/// and its two neighbours are still in play.
///
/// `low` is where the refine branch of the transition band closes and `high` is
/// where the coarsen branch opens, so the interval is exactly the hysteresis
/// band of `display`.
fn hysteresis_band(cluster: &HlodCluster, display: u32) -> (u32, u32) {
    let levels = cluster.levels();
    let Some(current) = levels.get(display as usize) else {
        return (0, 0);
    };
    let low = current
        .enter_distance
        .saturating_sub(current.transition_width);
    let high = match levels.get(display as usize + 1) {
        Some(next) => next.enter_distance.saturating_add(next.transition_width),
        None => u32::MAX,
    };
    (low, high)
}

/// Returns the next coarser level when it is within `margin` of its boundary.
fn prefetch_level(cluster: &HlodCluster, distance: u32, target: u32, margin: u32) -> Option<u32> {
    let next = usize::try_from(target).ok()?.checked_add(1)?;
    let boundary = cluster.levels().get(next)?.enter_distance;
    (distance.saturating_add(margin) >= boundary).then_some(next as u32)
}

/// Classifies what happened to one cluster.
fn decision_reason(entry: &DerivedCluster) -> HlodDecisionReason {
    if entry.switched {
        let to = entry.target;
        let direction = match entry.from_level {
            None => HlodSwitchDirection::Initialize,
            Some(from) if to < from => HlodSwitchDirection::Refine,
            Some(_) => HlodSwitchDirection::Coarsen,
        };
        return HlodDecisionReason::Switched {
            from: entry.from_level,
            to,
            direction,
        };
    }
    if entry.from_level != Some(entry.target) {
        if entry.target_ready {
            return HlodDecisionReason::TransitionBudget {
                target: entry.target,
            };
        }
        return HlodDecisionReason::AwaitingAsset {
            target: entry.target,
        };
    }
    if entry.candidate != entry.target {
        return HlodDecisionReason::Hysteresis {
            candidate: entry.candidate,
        };
    }
    HlodDecisionReason::Stable
}
