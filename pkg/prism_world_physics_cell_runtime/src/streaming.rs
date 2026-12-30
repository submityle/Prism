//! Streaming load and eviction planning for physics cell residents.
//!
//! A [`TerrainCollisionCellHost`](crate::TerrainCollisionCellHost) answers one
//! question per cell: "stage this payload and publish it atomically". It does
//! not answer "which cells should be resident right now, in which order, and
//! what must go to make room". Leaving that question to callers produces three
//! defects this module removes:
//!
//! * **holes**: a cell is published before its payload is complete, so a physics
//!   query answers against half a mesh;
//! * **thrashing**: eviction ignores references and uses, so a cell a query is
//!   actively reading disappears underneath it;
//! * **non-determinism**: load order follows hash iteration order, so two runs of
//!   the same input produce two different resident sets.
//!
//! The module therefore splits policy from effect into a *pure plan* and a
//! *two-phase commit*:
//!
//! 1. [`PhysicsCellStreaming::begin_frame`] opens a frame for one tick.
//! 2. [`PhysicsCellStreaming::request`] records demand; duplicates of the same
//!    sector merge into one demand and are counted in `merged`.
//! 3. [`PhysicsCellStreaming::plan`] derives an ordered [`PhysicsCellPlan`]
//!    without mutating anything. All five budgets are fail-closed: a plan that
//!    would exceed any of them is refused with the offending dimension.
//! 4. [`PhysicsCellStreaming::apply`] fetches every payload first and only then
//!    publishes, so a backend failure before the first publish changes nothing.
//! 5. [`PhysicsCellStreaming::end_frame`] closes the frame and advances the
//!    clock the eviction policy reads.
//!
//! # No holes
//!
//! A sector is exactly one of *absent*, *in flight*, or *resident*. It becomes
//! resident only after its full payload was fetched **and** accepted by the
//! [`PhysicsCellSink`]. [`PhysicsCellStreaming::note_query`] refuses an in-flight
//! cell with [`PhysicsCellStreamError::Loading`] instead of answering from a
//! partial buffer, and refuses an absent cell with
//! [`PhysicsCellStreamError::NotResident`], so a query is never answered with a
//! half-loaded mesh: it either sees the previous complete snapshot or an
//! explicit error.
//!
//! # Eviction and references
//!
//! A resident cell carries a pin count and the tick of its last query. A cell is
//! evictable only when its pin count is zero **and** it was not queried in the
//! frame being planned; a cell queried this tick is kept for at least one more
//! tick, which is the "keep it until the next tick" half of the contract. When
//! room cannot be made because every remaining candidate is referenced, planning
//! fails with [`PhysicsCellPlanError::EvictionBlocked`] (pinned) or
//! [`PhysicsCellPlanError::QueryLeaseActive`] (queried this tick) instead of
//! producing an over-budget plan or silently dropping a live cell.
//!
//! # Determinism
//!
//! Every collection in the plan and in the driver state is a `Vec` kept in an
//! explicit total order, and no step reads a hash map, a clock, or an allocator
//! address. The load order is `(priority, distance, sector)` and the eviction
//! order is `(priority descending, last use ascending, sector)`; both are total
//! because [`SectorId`] is a total order. Two runs over the same input sequence
//! produce plans that are equal field for field.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use prism_world_runtime::SceneHost;
use prism_world_stream::{CellManifest, SectorId};

use crate::terrain_collision::{
    TerrainCollisionCellDecoder, TerrainCollisionCellHost, TerrainCollisionCellHostError,
};
use crate::terrain_collision_lod::CellCollisionPhase;

/// Schema version of a [`PhysicsCellPlan`].
///
/// It changes whenever the plan layout or its ordering rules change, so a
/// persisted or logged plan can be rejected instead of misread.
pub const PHYSICS_CELL_PLAN_VERSION: u16 = 2;

/// Work units charged for one admitted load.
///
/// A load costs a fetch, a decode, and a publish, so it is charged twice the
/// cost of an eviction.
pub const WORK_PER_LOAD: usize = 2;

/// Work units charged for one committed eviction.
pub const WORK_PER_EVICTION: usize = 1;

/// Demand class of one physics cell, highest priority first.
///
/// The ordering of the variants is the ordering the planner uses: `Critical`
/// sorts before `Near`, which sorts before `Speculative`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CellPriority {
    /// The observer stands in this cell; it must be resident to answer at all.
    Critical,
    /// The cell is inside the near radius and will be queried soon.
    Near,
    /// Speculative prefetch; admitted only with leftover budget.
    Speculative,
}

impl CellPriority {
    /// Returns the numeric rank, where zero is the highest priority.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Critical => 0,
            Self::Near => 1,
            Self::Speculative => 2,
        }
    }

    /// Returns the demand class for a Chebyshev distance and a near radius.
    ///
    /// Distance zero is [`CellPriority::Critical`], every distance up to and
    /// including `near_radius` is [`CellPriority::Near`], and everything beyond
    /// it is [`CellPriority::Speculative`].
    #[must_use]
    pub const fn for_distance(distance: u64, near_radius: u64) -> Self {
        if distance == 0 {
            Self::Critical
        } else if distance <= near_radius {
            Self::Near
        } else {
            Self::Speculative
        }
    }
}

impl fmt::Display for CellPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Critical => "critical",
            Self::Near => "near",
            Self::Speculative => "speculative",
        })
    }
}

/// One dimension of a [`PhysicsCellBudget`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BudgetDimension {
    /// Loads admitted per frame.
    Loads,
    /// Loads that may be in flight at once.
    InFlight,
    /// Resident bytes.
    Bytes,
    /// Evictions committed per frame.
    Evictions,
    /// Work units per frame.
    Work,
}

impl BudgetDimension {
    /// Returns every dimension, in reporting order.
    pub const ALL: [Self; 5] = [
        Self::Loads,
        Self::InFlight,
        Self::Bytes,
        Self::Evictions,
        Self::Work,
    ];

    /// Returns the index of the dimension in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Loads => 0,
            Self::InFlight => 1,
            Self::Bytes => 2,
            Self::Evictions => 3,
            Self::Work => 4,
        }
    }

    /// Returns this dimension's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Loads => "loads",
            Self::InFlight => "in_flight",
            Self::Bytes => "bytes",
            Self::Evictions => "evictions",
            Self::Work => "work",
        }
    }

    /// Returns this dimension's limit.
    #[must_use]
    pub const fn limit(self, budget: &PhysicsCellBudget) -> usize {
        match self {
            Self::Loads => budget.max_loads,
            Self::InFlight => budget.max_in_flight,
            Self::Bytes => budget.max_bytes,
            Self::Evictions => budget.max_evictions,
            Self::Work => budget.max_work,
        }
    }

    /// Returns `budget` with this dimension replaced.
    #[must_use]
    pub const fn with_limit(self, budget: PhysicsCellBudget, limit: usize) -> PhysicsCellBudget {
        match self {
            Self::Loads => PhysicsCellBudget {
                max_loads: limit,
                ..budget
            },
            Self::InFlight => PhysicsCellBudget {
                max_in_flight: limit,
                ..budget
            },
            Self::Bytes => PhysicsCellBudget {
                max_bytes: limit,
                ..budget
            },
            Self::Evictions => PhysicsCellBudget {
                max_evictions: limit,
                ..budget
            },
            Self::Work => PhysicsCellBudget {
                max_work: limit,
                ..budget
            },
        }
    }
}

impl fmt::Display for BudgetDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The five fail-closed limits a frame is planned against.
///
/// Every limit is inclusive: a plan whose requirement equals the limit is
/// admitted, and one unit less is refused. [`Self::DEFAULT`] is a conservative
/// desktop frame; callers size it from their own frame time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellBudget {
    /// Loads admitted per frame.
    pub max_loads: usize,
    /// Loads that may be in flight at once.
    pub max_in_flight: usize,
    /// Resident bytes across all resident cells.
    pub max_bytes: usize,
    /// Evictions committed per frame.
    pub max_evictions: usize,
    /// Work units per frame, where one load is [`WORK_PER_LOAD`] and one
    /// eviction is [`WORK_PER_EVICTION`].
    pub max_work: usize,
}

impl PhysicsCellBudget {
    /// Returns the default budget.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_loads: 8,
            max_in_flight: 4,
            max_bytes: 1 << 20,
            max_evictions: 4,
            max_work: 16,
        }
    }

    /// Returns the default budget.
    pub const DEFAULT: Self = Self::new();

    /// Returns this budget with a different load limit.
    #[must_use]
    pub const fn with_max_loads(self, max_loads: usize) -> Self {
        Self { max_loads, ..self }
    }

    /// Returns this budget with a different in-flight limit.
    #[must_use]
    pub const fn with_max_in_flight(self, max_in_flight: usize) -> Self {
        Self {
            max_in_flight,
            ..self
        }
    }

    /// Returns this budget with a different byte limit.
    #[must_use]
    pub const fn with_max_bytes(self, max_bytes: usize) -> Self {
        Self { max_bytes, ..self }
    }

    /// Returns this budget with a different eviction limit.
    #[must_use]
    pub const fn with_max_evictions(self, max_evictions: usize) -> Self {
        Self {
            max_evictions,
            ..self
        }
    }

    /// Returns this budget with a different work limit.
    #[must_use]
    pub const fn with_max_work(self, max_work: usize) -> Self {
        Self { max_work, ..self }
    }

    /// Returns this budget with one dimension replaced.
    #[must_use]
    pub const fn with_dimension(self, dimension: BudgetDimension, limit: usize) -> Self {
        dimension.with_limit(self, limit)
    }

    /// Returns every limit, in [`BudgetDimension::ALL`] order.
    #[must_use]
    pub const fn limits(&self) -> [usize; 5] {
        [
            self.max_loads,
            self.max_in_flight,
            self.max_bytes,
            self.max_evictions,
            self.max_work,
        ]
    }
}

impl Default for PhysicsCellBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for PhysicsCellBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "loads {}, in_flight {}, bytes {}, evictions {}, work {}",
            self.max_loads, self.max_in_flight, self.max_bytes, self.max_evictions, self.max_work
        )
    }
}

/// A fail-closed budget rejection, naming the dimension that was exceeded.
///
/// `required` is what the demand needs and `limit` is the configured bound, both
/// reported before any state change, so a caller can log the exact shortfall.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicsCellBudgetError {
    /// More loads were demanded than the frame admits.
    Loads {
        /// Loads the demand needs.
        required: usize,
        /// Configured load limit.
        limit: usize,
    },
    /// More loads would be in flight than allowed.
    InFlight {
        /// Loads that would be in flight.
        required: usize,
        /// Configured in-flight limit.
        limit: usize,
    },
    /// The resident set would exceed the byte ceiling.
    Bytes {
        /// Bytes the resident set would need.
        required: usize,
        /// Configured byte ceiling.
        limit: usize,
    },
    /// More evictions are needed than the frame admits.
    Evictions {
        /// Evictions the demand needs.
        required: usize,
        /// Configured eviction limit.
        limit: usize,
    },
    /// The frame needs more work units than allowed.
    Work {
        /// Work units the frame needs.
        required: usize,
        /// Configured work limit.
        limit: usize,
    },
}

impl PhysicsCellBudgetError {
    /// Returns the dimension that was exceeded.
    #[must_use]
    pub const fn dimension(&self) -> BudgetDimension {
        match self {
            Self::Loads { .. } => BudgetDimension::Loads,
            Self::InFlight { .. } => BudgetDimension::InFlight,
            Self::Bytes { .. } => BudgetDimension::Bytes,
            Self::Evictions { .. } => BudgetDimension::Evictions,
            Self::Work { .. } => BudgetDimension::Work,
        }
    }

    /// Returns the requirement that was refused.
    #[must_use]
    pub const fn required(&self) -> usize {
        match self {
            Self::Loads { required, .. }
            | Self::InFlight { required, .. }
            | Self::Bytes { required, .. }
            | Self::Evictions { required, .. }
            | Self::Work { required, .. } => *required,
        }
    }

    /// Returns the limit that was exceeded.
    #[must_use]
    pub const fn limit(&self) -> usize {
        match self {
            Self::Loads { limit, .. }
            | Self::InFlight { limit, .. }
            | Self::Bytes { limit, .. }
            | Self::Evictions { limit, .. }
            | Self::Work { limit, .. } => *limit,
        }
    }
}

impl fmt::Display for PhysicsCellBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} budget exceeded: required {}, limit {}",
            self.dimension(),
            self.required(),
            self.limit()
        )
    }
}

impl std::error::Error for PhysicsCellBudgetError {}

/// A frame-lifecycle violation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicsCellLifecycleError {
    /// A frame is already open.
    FrameAlreadyOpen {
        /// Tick of the open frame.
        open_tick: u64,
        /// Tick that was requested.
        requested_tick: u64,
    },
    /// No frame is open.
    NoFrameOpen,
    /// The requested tick is not greater than the last closed tick.
    NonMonotonicTick {
        /// Last closed tick.
        previous: u64,
        /// Tick that was requested.
        requested: u64,
    },
    /// The plan was derived for a different frame.
    PlanFromAnotherFrame {
        /// Tick recorded in the plan.
        plan_tick: u64,
        /// Tick of the open frame.
        frame_tick: u64,
    },
    /// The plan was already committed for this frame.
    PlanAlreadyApplied {
        /// Tick of the frame.
        tick: u64,
    },
    /// The frame has a plan that was never applied.
    FrameNotApplied {
        /// Tick of the open frame.
        tick: u64,
    },
}

impl fmt::Display for PhysicsCellLifecycleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FrameAlreadyOpen {
                open_tick,
                requested_tick,
            } => write!(
                f,
                "frame {open_tick} is already open, cannot begin {requested_tick}"
            ),
            Self::NoFrameOpen => f.write_str("no frame is open"),
            Self::NonMonotonicTick {
                previous,
                requested,
            } => {
                write!(f, "tick {requested} is not greater than {previous}")
            }
            Self::PlanFromAnotherFrame {
                plan_tick,
                frame_tick,
            } => write!(
                f,
                "plan for tick {plan_tick} cannot be applied to frame {frame_tick}"
            ),
            Self::PlanAlreadyApplied { tick } => {
                write!(f, "the plan for tick {tick} was already applied")
            }
            Self::FrameNotApplied { tick } => {
                write!(f, "the plan for tick {tick} was never applied")
            }
        }
    }
}

impl std::error::Error for PhysicsCellLifecycleError {}

/// Why a plan was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicsCellPlanError {
    /// A fail-closed budget was exceeded.
    Budget(PhysicsCellBudgetError),
    /// Every cell that could make room is pinned by a live reference.
    EvictionBlocked {
        /// The first pinned cell, in eviction order.
        sector: SectorId,
        /// Its pin count.
        pins: usize,
    },
    /// Every cell that could make room was queried in this very frame.
    ///
    /// The cell is kept until the next tick by design, so the plan cannot make
    /// room within this frame and reports the blocked cell instead of dropping a
    /// live query.
    QueryLeaseActive {
        /// The first blocked cell, in eviction order.
        sector: SectorId,
        /// Tick of the open frame.
        tick: u64,
    },
    /// The plan was requested outside a valid frame.
    Lifecycle(PhysicsCellLifecycleError),
}

impl PhysicsCellPlanError {
    /// Returns the exceeded budget, when the refusal was a budget.
    #[must_use]
    pub const fn budget(&self) -> Option<PhysicsCellBudgetError> {
        match self {
            Self::Budget(error) => Some(*error),
            Self::EvictionBlocked { .. } | Self::QueryLeaseActive { .. } | Self::Lifecycle(_) => {
                None
            }
        }
    }
}

impl fmt::Display for PhysicsCellPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget(error) => write!(f, "{error}"),
            Self::EvictionBlocked { sector, pins } => {
                write!(
                    f,
                    "cell {sector:?} is pinned {pins} times and cannot be evicted"
                )
            }
            Self::QueryLeaseActive { sector, tick } => write!(
                f,
                "cell {sector:?} was queried in tick {tick} and is kept for one more tick"
            ),
            Self::Lifecycle(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PhysicsCellPlanError {}

impl From<PhysicsCellBudgetError> for PhysicsCellPlanError {
    fn from(error: PhysicsCellBudgetError) -> Self {
        Self::Budget(error)
    }
}

impl From<PhysicsCellLifecycleError> for PhysicsCellPlanError {
    fn from(error: PhysicsCellLifecycleError) -> Self {
        Self::Lifecycle(error)
    }
}

/// A residency or query refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicsCellStreamError {
    /// The cell has no resident snapshot.
    NotResident {
        /// Requested sector.
        sector: SectorId,
    },
    /// The cell was admitted but its payload is not published yet.
    ///
    /// This is the explicit "not yet" answer that keeps a query from reading a
    /// partial mesh.
    Loading {
        /// Requested sector.
        sector: SectorId,
    },
}

impl fmt::Display for PhysicsCellStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotResident { sector } => write!(f, "cell {sector:?} is not resident"),
            Self::Loading { sector } => write!(f, "cell {sector:?} is still loading"),
        }
    }
}

impl std::error::Error for PhysicsCellStreamError {}

/// Which collision LOD a frame needs for one cell.
///
/// A demand with no requirement ([`Self::Any`]) is the historical behaviour:
/// the cell is loaded once and whatever LOD its payload happens to carry
/// answers. An [`Self::Exact`] requirement is what a display-side LOD switch, or
/// a heightfield/dual-contouring switch, publishes: the frame states the phase
/// the physics side must be able to answer from, and a resident that cannot
/// cover it is re-demanded instead of being silently kept.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionLodRequirement {
    /// Any resident representation answers; the cell is only loaded when absent.
    Any,
    /// Exactly this phase has to be answerable.
    Exact(CellCollisionPhase),
}

impl CollisionLodRequirement {
    /// Returns whether this requirement accepts any representation.
    #[must_use]
    pub const fn is_any(self) -> bool {
        matches!(self, Self::Any)
    }

    /// Returns the required phase, when there is one.
    #[must_use]
    pub const fn phase(self) -> Option<CellCollisionPhase> {
        match self {
            Self::Any => None,
            Self::Exact(phase) => Some(phase),
        }
    }

    /// Returns whether a resident phase covers this requirement.
    ///
    /// Coverage is inclusive: a window holding both the required target and the
    /// required outgoing side covers it, and so does a settled cell holding
    /// exactly the required target. A resident holding neither does not cover
    /// it, which is what turns "the payload did not move" into a reload instead
    /// of an unchanged-but-wrong answer.
    #[must_use]
    pub fn satisfied_by(self, resident: CellCollisionPhase) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(required) => {
                resident.contains(required.target())
                    && required
                        .outgoing()
                        .is_none_or(|side| resident.contains(side))
            }
        }
    }

    /// Merges two requirements recorded for the same sector.
    ///
    /// `Any` yields to an exact requirement, identical requirements stay one,
    /// and two different exact requirements keep the one recorded first: a
    /// sector carries one requirement per frame, so a caller asking for two
    /// different phases of one sector is asking for something the frame cannot
    /// express, and the first statement wins deterministically.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Any, other) => other,
            (this, Self::Any | Self::Exact(_)) => this,
        }
    }
}

impl fmt::Display for CollisionLodRequirement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Any => f.write_str("any"),
            Self::Exact(phase) => write!(f, "exact({})", phase.fingerprint()),
        }
    }
}

/// One demand for a physics cell, recorded into an open frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellDemand {
    /// Spatial identity.
    pub sector: SectorId,
    /// Demand class; the highest priority of a merged group wins.
    pub priority: CellPriority,
    /// Chebyshev distance from the observer, used for ordering only.
    pub distance: u64,
    /// Exact encoded payload size, in bytes.
    ///
    /// The planner reserves this much room and [`PhysicsCellStreaming::apply`]
    /// requires the backend to return exactly this many bytes, so a short read can
    /// never be published as a resident cell.
    pub expected_bytes: usize,
    /// Content revision carried into the plan and the resident entry.
    pub revision: u64,
    /// Which collision LOD the frame needs, or [`CollisionLodRequirement::Any`].
    pub lod: CollisionLodRequirement,
}

impl PhysicsCellDemand {
    /// Creates a demand.
    #[must_use]
    pub const fn new(
        sector: SectorId,
        priority: CellPriority,
        distance: u64,
        expected_bytes: usize,
    ) -> Self {
        Self {
            sector,
            priority,
            distance,
            expected_bytes,
            revision: 1,
            lod: CollisionLodRequirement::Any,
        }
    }

    /// Returns this demand for an observer, deriving priority from distance.
    #[must_use]
    pub fn for_observer(
        sector: SectorId,
        observer: SectorId,
        near_radius: u64,
        expected_bytes: usize,
    ) -> Self {
        let distance = sector.distance(observer);
        Self {
            sector,
            priority: CellPriority::for_distance(distance, near_radius),
            distance,
            expected_bytes,
            revision: 1,
            lod: CollisionLodRequirement::Any,
        }
    }

    /// Returns this demand with a different revision.
    #[must_use]
    pub const fn with_revision(self, revision: u64) -> Self {
        Self { revision, ..self }
    }

    /// Returns this demand requiring a specific collision LOD.
    ///
    /// # Examples
    ///
    /// A frame that just saw the display side switch asks for the switch phase
    /// explicitly, so the physics side is re-demanded until it can answer from
    /// both of the switch window's sides.
    #[must_use]
    pub const fn with_lod(self, lod: CollisionLodRequirement) -> Self {
        Self { lod, ..self }
    }
}

/// One planned load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellLoad {
    /// Sector to load.
    pub sector: SectorId,
    /// Demand class at planning time.
    pub priority: CellPriority,
    /// Distance used for ordering.
    pub distance: u64,
    /// Bytes reserved for this load.
    pub expected_bytes: usize,
    /// Content revision to publish.
    pub revision: u64,
    /// Collision LOD this load was demanded for.
    pub lod: CollisionLodRequirement,
    /// Whether this load retries a cell that is already in flight.
    ///
    /// A retry stays charged against the in-flight budget it already occupies; it
    /// is listed again so a caller can see exactly what this frame will do.
    pub retry: bool,
}

/// One demanded cell whose collision LOD is not resident after an apply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellDegradedCell {
    /// Sector whose demand is not met.
    pub sector: SectorId,
    /// The phase the frame demanded.
    pub wanted: CellCollisionPhase,
    /// The phase still resident and still answering, if any.
    ///
    /// `None` means the cell had no collision representation at all before this
    /// frame, so a caller must treat it as unavailable rather than as an
    /// implicit fallback. This is the explicit "degraded but serving" answer:
    /// the cell is never reported as healthy while its geometry is the wrong
    /// one, and the previously resident side stays answerable throughout.
    pub serving: Option<CellCollisionPhase>,
}

/// One planned eviction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellEviction {
    /// Sector to evict.
    pub sector: SectorId,
    /// Bytes the residency loses.
    pub bytes: usize,
    /// Priority of the resident entry.
    pub priority: CellPriority,
    /// Tick of its last use.
    pub last_use: u64,
}

/// Why one load was left for a later frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeferralReason {
    /// The per-frame load budget was spent.
    Loads,
    /// The in-flight budget was spent.
    InFlight,
    /// The per-frame work budget was spent.
    Work,
}

impl fmt::Display for DeferralReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Loads => "loads",
            Self::InFlight => "in_flight",
            Self::Work => "work",
        })
    }
}

/// One load deferred to a later frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellDeferral {
    /// Sector that was left for later.
    pub sector: SectorId,
    /// Demand class it was deferred at.
    pub priority: CellPriority,
    /// Distance used for ordering.
    pub distance: u64,
    /// Bytes it will need when it is finally admitted.
    pub expected_bytes: usize,
    /// Dimension that caused the deferral.
    pub reason: DeferralReason,
}

/// Whether a plan satisfies every demand, or only some of them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanOutcome {
    /// Every demanded cell is admitted this frame.
    Complete,
    /// Some loads were deferred to a later frame.
    Degraded,
}

impl fmt::Display for PlanOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Complete => "complete",
            Self::Degraded => "degraded",
        })
    }
}

/// What a frame requires from each budget dimension.
///
/// The values describe the demand, not the outcome: under
/// [`BudgetPolicy::DeferExcess`] a successful plan may report a `loads`
/// requirement above the configured limit, because the excess was deferred.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetUsage {
    /// Loads the frame needs.
    pub loads: usize,
    /// Loads that would be in flight.
    pub in_flight: usize,
    /// Bytes the resident set would need.
    pub bytes: usize,
    /// Evictions the frame needs.
    pub evictions: usize,
    /// Work units the frame needs.
    pub work: usize,
}

impl BudgetUsage {
    /// Returns the requirement for one dimension.
    #[must_use]
    pub const fn dimension(&self, dimension: BudgetDimension) -> usize {
        match dimension {
            BudgetDimension::Loads => self.loads,
            BudgetDimension::InFlight => self.in_flight,
            BudgetDimension::Bytes => self.bytes,
            BudgetDimension::Evictions => self.evictions,
            BudgetDimension::Work => self.work,
        }
    }

    /// Returns every requirement, in [`BudgetDimension::ALL`] order.
    #[must_use]
    pub const fn values(&self) -> [usize; 5] {
        [
            self.loads,
            self.in_flight,
            self.bytes,
            self.evictions,
            self.work,
        ]
    }
}

/// A complete, ordered, side-effect-free frame plan.
///
/// Two plans derived from the same driver state and the same frame demands are
/// equal field for field; this is the determinism contract of the module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhysicsCellPlan {
    /// Plan schema version.
    pub version: u16,
    /// Tick the plan was derived for.
    pub tick: u64,
    /// Loads, in `(priority, distance, sector)` order.
    pub loads: Vec<PhysicsCellLoad>,
    /// Evictions, in `(priority descending, last use, sector)` order.
    pub evictions: Vec<PhysicsCellEviction>,
    /// Residents kept one more tick because they are referenced.
    ///
    /// These are listed, never executed: a referenced cell is not evicted, and the
    /// caller can see which references blocked progress.
    pub deferred_evictions: Vec<PhysicsCellEviction>,
    /// Loads left for a later frame, in load order.
    pub deferred_loads: Vec<PhysicsCellDeferral>,
    /// Whether every demand was admitted.
    pub outcome: PlanOutcome,
    /// Requirements the plan was checked against.
    pub required: BudgetUsage,
}

impl PhysicsCellPlan {
    /// Returns the number of loads in the plan.
    #[must_use]
    pub fn load_count(&self) -> usize {
        self.loads.len()
    }

    /// Returns the number of evictions in the plan.
    #[must_use]
    pub fn eviction_count(&self) -> usize {
        self.evictions.len()
    }

    /// Returns whether the plan admits every demand.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self.outcome, PlanOutcome::Complete)
    }

    /// Returns the first dimension the requirement exceeds, if any.
    #[must_use]
    pub fn exceeded(&self, budget: &PhysicsCellBudget) -> Option<BudgetDimension> {
        BudgetDimension::ALL
            .into_iter()
            .find(|dimension| self.required.dimension(*dimension) > dimension.limit(budget))
    }
}

/// What a plan does when a dimension is exhausted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetPolicy {
    /// Refuse the whole plan, naming the dimension.
    ///
    /// This is the fail-closed default: the resident set is never wider than the
    /// budget, and a caller that under-sizes a budget finds out immediately.
    Strict,
    /// Admit as many loads as the dimension allows and defer the rest.
    ///
    /// Deferral applies to the load-side dimensions only (`loads`, `in_flight`,
    /// `work`). Bytes and evictions stay strict, because deferring them would leave
    /// the resident set over the memory ceiling.
    DeferExcess,
}

impl BudgetPolicy {
    /// Returns whether excess loads are deferred instead of refused.
    #[must_use]
    pub const fn defers(self) -> bool {
        matches!(self, Self::DeferExcess)
    }
}

impl fmt::Display for BudgetPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Strict => "strict",
            Self::DeferExcess => "defer-excess",
        })
    }
}

/// What a backend can deliver for one planned load.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FetchOutcome {
    /// The full encoded payload.
    Ready(Vec<u8>),
    /// The payload is not available yet; the load stays in flight.
    Pending,
}

/// Supplies encoded cell bytes for a planned load.
pub trait PhysicsCellSource {
    /// Backend failure type.
    type Error;

    /// Fetches the payload of one planned load.
    ///
    /// An error aborts the frame before any publish, so the driver state, the
    /// sink, and the resident set all stay exactly as they were.
    fn fetch(&mut self, load: &PhysicsCellLoad) -> Result<FetchOutcome, Self::Error>;
}

/// Publishes or removes a physics cell after every payload was fetched.
///
/// Implementations must be atomic per call: a failed `load` must not leave a
/// partial snapshot queryable, and a failed `evict` must not leave the cell half
/// removed. [`PhysicsCellHostSink`] satisfies this by delegating to
/// [`TerrainCollisionCellHost`], whose publish path is already transactional.
pub trait PhysicsCellSink {
    /// Publish failure type.
    type Error;

    /// Publishes one complete payload.
    fn load(&mut self, load: &PhysicsCellLoad, payload: &[u8]) -> Result<(), Self::Error>;

    /// Removes one resident cell.
    fn evict(&mut self, sector: SectorId) -> Result<(), Self::Error>;
}

/// Failure of a [`PhysicsCellHostSink`] operation.
///
/// The wrapped host error is neither `Clone` nor `Eq`, so this type only offers
/// `Debug` and `Display`; a caller that needs to compare outcomes compares the
/// driver fingerprint instead.
#[derive(Debug)]
pub enum PhysicsCellSinkError<D, H> {
    /// The manifest table has no entry for the planned sector.
    MissingManifest {
        /// Sector the plan named.
        sector: SectorId,
    },
    /// The host refused the publish or the eviction.
    Host(TerrainCollisionCellHostError<D, H>),
}

impl<D: fmt::Debug, H: fmt::Debug> fmt::Display for PhysicsCellSinkError<D, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingManifest { sector } => {
                write!(f, "no manifest registered for cell {sector:?}")
            }
            Self::Host(error) => write!(f, "host refused the physics cell operation: {error:?}"),
        }
    }
}

/// A [`PhysicsCellSink`] over a real [`TerrainCollisionCellHost`].
///
/// The sink owns the manifest table the streaming layer deliberately does not
/// carry: a plan names sectors, while publishing needs the authoritative
/// manifest. Manifests are kept sorted by sector, so lookup is a binary search and
/// two runs cannot diverge through insertion order.
pub struct PhysicsCellHostSink<'h, 'a, H: SceneHost, D: TerrainCollisionCellDecoder> {
    host: &'h mut TerrainCollisionCellHost<'a, H, D>,
    manifests: Vec<CellManifest>,
}

impl<'h, 'a, H: SceneHost, D: TerrainCollisionCellDecoder> PhysicsCellHostSink<'h, 'a, H, D> {
    /// Wraps a host with an empty manifest table.
    #[must_use]
    pub fn new(host: &'h mut TerrainCollisionCellHost<'a, H, D>) -> Self {
        Self {
            host,
            manifests: Vec::new(),
        }
    }

    /// Registers one manifest, returning `false` when the sector was present.
    ///
    /// A duplicate is not an error: the first registration wins, which keeps the
    /// table independent of call order.
    pub fn insert_manifest(&mut self, manifest: CellManifest) -> bool {
        match self
            .manifests
            .binary_search_by_key(&manifest.sector, |entry| entry.sector)
        {
            Ok(_) => false,
            Err(index) => {
                self.manifests.insert(index, manifest);
                true
            }
        }
    }

    /// Returns the registered manifest of one sector.
    #[must_use]
    pub fn manifest(&self, sector: SectorId) -> Option<&CellManifest> {
        self.manifests
            .binary_search_by_key(&sector, |entry| entry.sector)
            .ok()
            .map(|index| &self.manifests[index])
    }

    /// Returns the wrapped host.
    #[must_use]
    pub fn host(&self) -> &TerrainCollisionCellHost<'a, H, D> {
        self.host
    }

    /// Returns mutable access to the wrapped host.
    pub fn host_mut(&mut self) -> &mut TerrainCollisionCellHost<'a, H, D> {
        self.host
    }
}

impl<H: SceneHost, D: TerrainCollisionCellDecoder> PhysicsCellSink
    for PhysicsCellHostSink<'_, '_, H, D>
{
    type Error = PhysicsCellSinkError<D::Error, H::Error>;

    fn load(&mut self, load: &PhysicsCellLoad, payload: &[u8]) -> Result<(), Self::Error> {
        let manifest =
            self.manifest(load.sector)
                .copied()
                .ok_or(PhysicsCellSinkError::MissingManifest {
                    sector: load.sector,
                })?;
        self.host
            .load_cell(&manifest, payload)
            .map_err(PhysicsCellSinkError::Host)
    }

    fn evict(&mut self, sector: SectorId) -> Result<(), Self::Error> {
        self.host
            .evict_cell(sector)
            .map_err(PhysicsCellSinkError::Host)
    }
}

/// One resident cell tracked by the streaming layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ResidentCell {
    sector: SectorId,
    revision: u64,
    bytes: usize,
    priority: CellPriority,
    last_use: u64,
    pins: usize,
    last_query_tick: Option<u64>,
    /// The phase the load was demanded for, or `None` for an [`Any`] load.
    ///
    /// The driver never decodes a payload, so this is what was *demanded*, not
    /// what was published; the host owns the decoded truth. A `None` therefore
    /// means "loaded without a stated LOD", and a later exact demand re-loads
    /// once to learn the phase.
    ///
    /// [`Any`]: CollisionLodRequirement::Any
    phase: Option<CellCollisionPhase>,
}

/// One admitted load whose payload is not published yet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct InFlightCell {
    sector: SectorId,
    priority: CellPriority,
    expected_bytes: usize,
    revision: u64,
    submitted_tick: u64,
}

/// An open frame and its merged demand.
#[derive(Clone, Debug, Eq, PartialEq)]
struct FrameState {
    tick: u64,
    demands: Vec<PhysicsCellDemand>,
    merged: usize,
    planned: Option<PhysicsCellPlan>,
    applied: bool,
}

/// A token identifying one merged demand inside one frame.
///
/// The token carries the frame tick, so a token from an earlier frame is
/// distinguishable instead of silently addressing a reused index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DemandToken {
    /// Sector the demand addresses.
    sector: SectorId,
    /// Tick of the frame that recorded it.
    tick: u64,
}

impl DemandToken {
    /// Returns the sector the demand addresses.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        self.sector
    }

    /// Returns the tick of the frame that recorded it.
    #[must_use]
    pub const fn tick(self) -> u64 {
        self.tick
    }
}

/// A stable, comparable view of every field the driver owns.
///
/// Used to state "the state did not change" as an equality over the whole state
/// rather than over a hand-picked subset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhysicsCellStreamingFingerprint {
    /// Tick of the last closed frame.
    pub tick: u64,
    /// Tick of the open frame, if any.
    pub open_tick: Option<u64>,
    /// Demand count of the open frame.
    pub demands: usize,
    /// Merged request count of the open frame.
    pub merged: usize,
    /// Whether the open frame's plan was applied.
    pub applied: bool,
    /// Resident bytes.
    pub resident_bytes: usize,
    /// Resident entries, sorted by sector.
    pub residents: Vec<(
        SectorId,
        u64,
        usize,
        CellPriority,
        u64,
        usize,
        Option<u64>,
        Option<CellCollisionPhase>,
    )>,
    /// In-flight entries, sorted by sector.
    pub in_flight: Vec<(SectorId, CellPriority, usize, u64, u64)>,
}

/// Failure of [`PhysicsCellStreaming::apply`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PhysicsCellApplyError<S, K> {
    /// The plan does not belong to the open frame.
    Lifecycle(PhysicsCellLifecycleError),
    /// The backend refused a payload.
    ///
    /// Nothing was published, so the state is exactly as it was before `apply`.
    Source(S),
    /// The backend returned a payload whose length differs from the plan.
    ///
    /// Nothing was published, so a truncated read never becomes a resident cell.
    PayloadSize {
        /// Sector whose payload was short or long.
        sector: SectorId,
        /// Bytes the plan reserved.
        expected: usize,
        /// Bytes the backend returned.
        actual: usize,
    },
    /// The sink refused an operation mid-commit.
    ///
    /// `applied` counts the sink operations that already succeeded; the driver
    /// state matches exactly those, the remaining operations were not attempted,
    /// and no cell is ever half-published.
    Sink {
        /// The sink error.
        error: K,
        /// Sink operations that succeeded before the failure.
        applied: usize,
    },
}

impl<S: fmt::Display, K: fmt::Display> fmt::Display for PhysicsCellApplyError<S, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lifecycle(error) => write!(f, "{error}"),
            Self::Source(error) => write!(f, "cell backend failed: {error}"),
            Self::PayloadSize {
                sector,
                expected,
                actual,
            } => write!(
                f,
                "cell {sector:?} delivered {actual} bytes where {expected} were planned"
            ),
            Self::Sink { error, applied } => {
                write!(f, "sink failed after {applied} operations: {error}")
            }
        }
    }
}

impl<S: fmt::Debug + fmt::Display, K: fmt::Debug + fmt::Display> std::error::Error
    for PhysicsCellApplyError<S, K>
{
}

/// What [`PhysicsCellStreaming::apply`] published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhysicsCellApplyReport {
    /// Tick of the applied frame.
    pub tick: u64,
    /// Sectors published, in plan order.
    pub loaded: Vec<SectorId>,
    /// Sectors removed, in plan order.
    pub evicted: Vec<SectorId>,
    /// Sectors that stayed in flight because the backend was not ready.
    pub pending: Vec<SectorId>,
    /// Demanded cells whose exact collision LOD is not resident yet, by sector.
    ///
    /// This is the explicit answer a frame needs when the right geometry has not
    /// landed: the cell is still answerable from `serving`, which is exactly the
    /// outgoing side a switch window must keep alive while its target is in
    /// flight, and it is never reported as healthy geometry of the wrong LOD.
    pub degraded: Vec<PhysicsCellDegradedCell>,
    /// Resident bytes after the commit.
    pub resident_bytes: usize,
}

/// What [`PhysicsCellStreaming::end_frame`] observed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsCellFrameReport {
    /// Tick that was closed.
    pub tick: u64,
    /// Distinct demands recorded.
    pub demands: usize,
    /// Requests that merged into an already recorded demand.
    pub merged: usize,
    /// Loads the plan committed.
    pub loads: usize,
    /// Evictions the plan committed.
    pub evictions: usize,
    /// Loads the plan deferred.
    pub deferred_loads: usize,
    /// Resident cells after the frame.
    pub resident_cells: usize,
    /// Resident bytes after the frame.
    pub resident_bytes: usize,
    /// Loads still in flight after the frame.
    pub in_flight: usize,
}

/// Streaming load and eviction planner for physics cell residents.
///
/// See the [module documentation](self) for the frame protocol and the
/// determinism contract. The driver owns no bytes and no meshes: it owns the
/// *decision*, and the [`PhysicsCellSink`] owns the effect.
#[derive(Clone, Debug)]
pub struct PhysicsCellStreaming {
    budget: PhysicsCellBudget,
    policy: BudgetPolicy,
    residents: Vec<ResidentCell>,
    in_flight: Vec<InFlightCell>,
    frame: Option<FrameState>,
    tick: u64,
    resident_bytes: usize,
}

impl PhysicsCellStreaming {
    /// Creates an empty driver with the given budget and [`BudgetPolicy::Strict`].
    #[must_use]
    pub const fn new(budget: PhysicsCellBudget) -> Self {
        Self {
            budget,
            policy: BudgetPolicy::Strict,
            residents: Vec::new(),
            in_flight: Vec::new(),
            frame: None,
            tick: 0,
            resident_bytes: 0,
        }
    }

    /// Returns this driver with a different policy.
    #[must_use]
    pub const fn with_policy(mut self, policy: BudgetPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns the budget.
    #[must_use]
    pub const fn budget(&self) -> PhysicsCellBudget {
        self.budget
    }

    /// Replaces the budget.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::FrameAlreadyOpen`] when a frame is open, so a
    /// budget can never change between planning and applying.
    pub fn set_budget(
        &mut self,
        budget: PhysicsCellBudget,
    ) -> Result<(), PhysicsCellLifecycleError> {
        if let Some(frame) = &self.frame {
            return Err(PhysicsCellLifecycleError::FrameAlreadyOpen {
                open_tick: frame.tick,
                requested_tick: frame.tick,
            });
        }
        self.budget = budget;
        Ok(())
    }

    /// Returns the policy.
    #[must_use]
    pub const fn policy(&self) -> BudgetPolicy {
        self.policy
    }

    /// Replaces the policy outside a frame.
    ///
    /// # Errors
    ///
    /// As [`Self::set_budget`].
    pub fn set_policy(&mut self, policy: BudgetPolicy) -> Result<(), PhysicsCellLifecycleError> {
        if let Some(frame) = &self.frame {
            return Err(PhysicsCellLifecycleError::FrameAlreadyOpen {
                open_tick: frame.tick,
                requested_tick: frame.tick,
            });
        }
        self.policy = policy;
        Ok(())
    }

    /// Returns the tick of the last closed frame.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the open frame's tick, if any.
    #[must_use]
    pub fn open_tick(&self) -> Option<u64> {
        self.frame.as_ref().map(|frame| frame.tick)
    }

    /// Returns the resident bytes.
    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Returns the number of resident cells.
    #[must_use]
    pub fn resident_cells(&self) -> usize {
        self.residents.len()
    }

    /// Returns the number of in-flight loads.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Returns whether a cell is resident and queryable.
    #[must_use]
    pub fn is_resident(&self, sector: SectorId) -> bool {
        self.index_of(sector).is_some()
    }

    /// Returns whether a cell was admitted and is still loading.
    #[must_use]
    pub fn is_loading(&self, sector: SectorId) -> bool {
        self.in_flight
            .binary_search_by_key(&sector, |cell| cell.sector)
            .is_ok()
    }

    /// Returns the pin count of a resident cell.
    #[must_use]
    pub fn pins(&self, sector: SectorId) -> Option<usize> {
        self.index_of(sector)
            .map(|index| self.residents[index].pins)
    }

    /// Returns the resident sectors, in sector order.
    #[must_use]
    pub fn resident_sectors(&self) -> Vec<SectorId> {
        self.residents.iter().map(|cell| cell.sector).collect()
    }

    /// Returns the in-flight sectors, in sector order.
    #[must_use]
    pub fn in_flight_sectors(&self) -> Vec<SectorId> {
        self.in_flight.iter().map(|cell| cell.sector).collect()
    }

    /// Returns every state field as one comparable value.
    #[must_use]
    pub fn fingerprint(&self) -> PhysicsCellStreamingFingerprint {
        PhysicsCellStreamingFingerprint {
            tick: self.tick,
            open_tick: self.open_tick(),
            demands: self.frame.as_ref().map_or(0, |frame| frame.demands.len()),
            merged: self.frame.as_ref().map_or(0, |frame| frame.merged),
            applied: self.frame.as_ref().is_some_and(|frame| frame.applied),
            resident_bytes: self.resident_bytes,
            residents: self
                .residents
                .iter()
                .map(|cell| {
                    (
                        cell.sector,
                        cell.revision,
                        cell.bytes,
                        cell.priority,
                        cell.last_use,
                        cell.pins,
                        cell.last_query_tick,
                        cell.phase,
                    )
                })
                .collect(),
            in_flight: self
                .in_flight
                .iter()
                .map(|cell| {
                    (
                        cell.sector,
                        cell.priority,
                        cell.expected_bytes,
                        cell.revision,
                        cell.submitted_tick,
                    )
                })
                .collect(),
        }
    }

    /// Opens a frame for `tick`.
    ///
    /// Opening a frame changes no residency and no in-flight state; it only makes
    /// [`Self::request`] and [`Self::plan`] available.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::FrameAlreadyOpen`] when a frame is still open,
    /// or [`PhysicsCellLifecycleError::NonMonotonicTick`] when `tick` is not
    /// greater than the last closed tick.
    pub fn begin_frame(&mut self, tick: u64) -> Result<(), PhysicsCellLifecycleError> {
        if let Some(frame) = &self.frame {
            return Err(PhysicsCellLifecycleError::FrameAlreadyOpen {
                open_tick: frame.tick,
                requested_tick: tick,
            });
        }
        if tick <= self.tick {
            return Err(PhysicsCellLifecycleError::NonMonotonicTick {
                previous: self.tick,
                requested: tick,
            });
        }
        self.frame = Some(FrameState {
            tick,
            demands: Vec::new(),
            merged: 0,
            planned: None,
            applied: false,
        });
        Ok(())
    }

    /// Records demand for one sector inside the open frame.
    ///
    /// Recording the same sector again merges into the existing demand: the
    /// highest priority wins, the smallest distance and the largest byte
    /// reservation are kept, and the merge is counted. Merging is commutative and
    /// idempotent, so ten identical requests produce exactly one load.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::NoFrameOpen`] outside a frame.
    pub fn request(
        &mut self,
        demand: PhysicsCellDemand,
    ) -> Result<DemandToken, PhysicsCellLifecycleError> {
        let Some(frame) = &mut self.frame else {
            return Err(PhysicsCellLifecycleError::NoFrameOpen);
        };
        let tick = frame.tick;
        let token = DemandToken {
            sector: demand.sector,
            tick,
        };
        match frame
            .demands
            .binary_search_by_key(&demand.sector, |entry| entry.sector)
        {
            Ok(index) => {
                let existing = &mut frame.demands[index];
                existing.priority = existing.priority.min(demand.priority);
                existing.distance = existing.distance.min(demand.distance);
                existing.expected_bytes = existing.expected_bytes.max(demand.expected_bytes);
                existing.revision = existing.revision.max(demand.revision);
                existing.lod = existing.lod.merge(demand.lod);
                frame.merged += 1;
            }
            Err(index) => frame.demands.insert(index, demand),
        }
        Ok(token)
    }

    /// Returns the demand count of the open frame.
    #[must_use]
    pub fn demand_count(&self) -> usize {
        self.frame.as_ref().map_or(0, |frame| frame.demands.len())
    }

    /// Returns how many requests merged into an existing demand this frame.
    #[must_use]
    pub fn merged_requests(&self) -> usize {
        self.frame.as_ref().map_or(0, |frame| frame.merged)
    }

    /// Pins one resident cell, returning its new pin count.
    ///
    /// A pinned cell is never evicted, which is how a caller protects the cells a
    /// physics query batch is still borrowing.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellStreamError::NotResident`] when the cell is not resident, or
    /// [`PhysicsCellStreamError::Loading`] while it is in flight.
    pub fn pin(&mut self, sector: SectorId) -> Result<usize, PhysicsCellStreamError> {
        let tick = self.current_tick();
        let index = self.require_resident(sector)?;
        let cell = &mut self.residents[index];
        cell.pins = cell.pins.saturating_add(1);
        cell.last_use = tick;
        Ok(cell.pins)
    }

    /// Releases one pin, returning the remaining pin count.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellStreamError::NotResident`] when the cell is not resident.
    pub fn unpin(&mut self, sector: SectorId) -> Result<usize, PhysicsCellStreamError> {
        let index = self.require_resident(sector)?;
        let cell = &mut self.residents[index];
        cell.pins = cell.pins.saturating_sub(1);
        Ok(cell.pins)
    }

    /// Records that a physics query is reading one cell in the open frame.
    ///
    /// The cell is kept until at least the next tick, so an already activated query
    /// never has its data disappear underneath it. Asking for a cell that is not
    /// resident returns an explicit error instead of an empty snapshot.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellStreamError::Loading`] while the cell is in flight, or
    /// [`PhysicsCellStreamError::NotResident`] when it is absent. Both leave the
    /// state unchanged.
    pub fn note_query(&mut self, sector: SectorId) -> Result<(), PhysicsCellStreamError> {
        if self.is_loading(sector) {
            return Err(PhysicsCellStreamError::Loading { sector });
        }
        let tick = self.current_tick();
        let index = self.require_resident(sector)?;
        let cell = &mut self.residents[index];
        cell.last_query_tick = Some(tick);
        cell.last_use = tick;
        Ok(())
    }

    /// Derives the frame plan. Nothing is mutated, not even a counter.
    ///
    /// A resident cell that the frame demands is never a victim, so moving the
    /// observer can not evict the cell it is standing in and then reload it in the
    /// same tick. Every victim the plan could not take is listed in
    /// [`PhysicsCellPlan::deferred_evictions`] with the reference that protected it.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::NoFrameOpen`] outside a frame, or any
    /// [`PhysicsCellPlanError`] budget or reference refusal.
    pub fn plan(&self) -> Result<PhysicsCellPlan, PhysicsCellPlanError> {
        let Some(frame) = &self.frame else {
            return Err(PhysicsCellLifecycleError::NoFrameOpen.into());
        };
        let tick = frame.tick;

        let mut loads: Vec<PhysicsCellLoad> = Vec::new();
        let mut new_demands = 0_usize;
        for demand in &frame.demands {
            if self.satisfies(demand) {
                continue;
            }
            let retry = self.is_loading(demand.sector);
            if !retry {
                new_demands += 1;
            }
            loads.push(PhysicsCellLoad {
                sector: demand.sector,
                priority: demand.priority,
                distance: demand.distance,
                expected_bytes: demand.expected_bytes,
                revision: demand.revision,
                lod: demand.lod,
                retry,
            });
        }
        loads.sort_by(|left, right| {
            (left.priority.rank(), left.distance, left.sector).cmp(&(
                right.priority.rank(),
                right.distance,
                right.sector,
            ))
        });
        loads.dedup_by_key(|load| load.sector);

        let demand_loads = loads.len();
        let required_in_flight = self.in_flight.len().saturating_add(new_demands);
        let mut deferred_loads: Vec<PhysicsCellDeferral> = Vec::new();

        if demand_loads > self.budget.max_loads {
            if !self.policy.defers() {
                return Err(PhysicsCellBudgetError::Loads {
                    required: demand_loads,
                    limit: self.budget.max_loads,
                }
                .into());
            }
            let overflow = loads.split_off(self.budget.max_loads);
            deferred_loads.extend(
                overflow
                    .into_iter()
                    .map(|load| deferral(load, DeferralReason::Loads)),
            );
        }

        if required_in_flight > self.budget.max_in_flight {
            if !self.policy.defers() {
                return Err(PhysicsCellBudgetError::InFlight {
                    required: required_in_flight,
                    limit: self.budget.max_in_flight,
                }
                .into());
            }
            let mut room = self
                .budget
                .max_in_flight
                .saturating_sub(self.in_flight.len());
            let mut kept: Vec<PhysicsCellLoad> = Vec::new();
            for load in loads {
                if load.retry || room > 0 {
                    if !load.retry {
                        room -= 1;
                    }
                    kept.push(load);
                } else {
                    deferred_loads.push(deferral(load, DeferralReason::InFlight));
                }
            }
            loads = kept;
        }

        let mut need = self.resident_bytes;
        for load in &loads {
            need = need.saturating_add(load.expected_bytes);
        }

        let mut order: Vec<usize> = (0..self.residents.len()).collect();
        order.sort_by(|left, right| {
            Self::eviction_order(&self.residents[*left], &self.residents[*right])
        });
        let mut evictions: Vec<PhysicsCellEviction> = Vec::new();
        let mut deferred_evictions: Vec<PhysicsCellEviction> = Vec::new();
        let mut blocked: Option<(SectorId, usize)> = None;
        let mut leased: Option<SectorId> = None;
        for index in order {
            if need <= self.budget.max_bytes {
                break;
            }
            let cell = self.residents[index];
            let entry = PhysicsCellEviction {
                sector: cell.sector,
                bytes: cell.bytes,
                priority: cell.priority,
                last_use: cell.last_use,
            };
            if frame
                .demands
                .iter()
                .any(|demand| demand.sector == cell.sector)
            {
                deferred_evictions.push(entry);
                continue;
            }
            if cell.pins > 0 {
                blocked = blocked.or(Some((cell.sector, cell.pins)));
                deferred_evictions.push(entry);
                continue;
            }
            if cell.last_query_tick == Some(tick) {
                leased = leased.or(Some(cell.sector));
                deferred_evictions.push(entry);
                continue;
            }
            need = need.saturating_sub(cell.bytes);
            evictions.push(entry);
        }
        if need > self.budget.max_bytes {
            if let Some((sector, pins)) = blocked {
                return Err(PhysicsCellPlanError::EvictionBlocked { sector, pins });
            }
            if let Some(sector) = leased {
                return Err(PhysicsCellPlanError::QueryLeaseActive { sector, tick });
            }
            return Err(PhysicsCellBudgetError::Bytes {
                required: need,
                limit: self.budget.max_bytes,
            }
            .into());
        }
        if evictions.len() > self.budget.max_evictions {
            return Err(PhysicsCellBudgetError::Evictions {
                required: evictions.len(),
                limit: self.budget.max_evictions,
            }
            .into());
        }

        let eviction_work = evictions.len().saturating_mul(WORK_PER_EVICTION);
        let work = eviction_work.saturating_add(loads.len().saturating_mul(WORK_PER_LOAD));
        let required_work = work;
        if work > self.budget.max_work {
            if !self.policy.defers() {
                return Err(PhysicsCellBudgetError::Work {
                    required: work,
                    limit: self.budget.max_work,
                }
                .into());
            }
            let room = self.budget.max_work.saturating_sub(eviction_work) / WORK_PER_LOAD;
            let overflow = loads.split_off(room.min(loads.len()));
            deferred_loads.extend(
                overflow
                    .into_iter()
                    .map(|load| deferral(load, DeferralReason::Work)),
            );
        }

        deferred_loads.sort_by(|left, right| {
            (left.priority.rank(), left.distance, left.sector).cmp(&(
                right.priority.rank(),
                right.distance,
                right.sector,
            ))
        });

        let outcome = if deferred_loads.is_empty() {
            PlanOutcome::Complete
        } else {
            PlanOutcome::Degraded
        };
        let eviction_count = evictions.len();
        Ok(PhysicsCellPlan {
            version: PHYSICS_CELL_PLAN_VERSION,
            tick,
            loads,
            evictions,
            deferred_evictions,
            deferred_loads,
            outcome,
            required: BudgetUsage {
                loads: demand_loads,
                in_flight: required_in_flight,
                bytes: need,
                evictions: eviction_count,
                work: required_work,
            },
        })
    }

    /// Commits one plan.
    ///
    /// Phase one fetches and length-checks every payload; phase two evicts and then
    /// publishes. A failure in phase one changes nothing at all, which is why the
    /// resident set, the in-flight set, the clock, and the sink are all untouched
    /// when a backend refuses.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellApplyError::Lifecycle`] when the plan belongs to another frame
    /// or was already applied, [`PhysicsCellApplyError::Source`] and
    /// [`PhysicsCellApplyError::PayloadSize`] before any publish, or
    /// [`PhysicsCellApplyError::Sink`] mid-commit with the count of operations that
    /// succeeded.
    pub fn apply<S: PhysicsCellSource, K: PhysicsCellSink>(
        &mut self,
        plan: &PhysicsCellPlan,
        source: &mut S,
        sink: &mut K,
    ) -> Result<PhysicsCellApplyReport, PhysicsCellApplyError<S::Error, K::Error>> {
        let Some(frame) = &self.frame else {
            return Err(PhysicsCellApplyError::Lifecycle(
                PhysicsCellLifecycleError::NoFrameOpen,
            ));
        };
        if plan.tick != frame.tick {
            return Err(PhysicsCellApplyError::Lifecycle(
                PhysicsCellLifecycleError::PlanFromAnotherFrame {
                    plan_tick: plan.tick,
                    frame_tick: frame.tick,
                },
            ));
        }
        if frame.applied {
            return Err(PhysicsCellApplyError::Lifecycle(
                PhysicsCellLifecycleError::PlanAlreadyApplied { tick: frame.tick },
            ));
        }
        let tick = frame.tick;

        let mut ready: Vec<(&PhysicsCellLoad, Vec<u8>)> = Vec::new();
        let mut pending: Vec<PhysicsCellLoad> = Vec::new();
        for load in &plan.loads {
            match source.fetch(load) {
                Ok(FetchOutcome::Ready(payload)) => {
                    if payload.len() != load.expected_bytes {
                        return Err(PhysicsCellApplyError::PayloadSize {
                            sector: load.sector,
                            expected: load.expected_bytes,
                            actual: payload.len(),
                        });
                    }
                    ready.push((load, payload));
                }
                Ok(FetchOutcome::Pending) => pending.push(*load),
                Err(error) => return Err(PhysicsCellApplyError::Source(error)),
            }
        }

        let mut applied = 0_usize;
        let mut evicted: Vec<SectorId> = Vec::new();
        for eviction in &plan.evictions {
            if let Err(error) = sink.evict(eviction.sector) {
                return Err(PhysicsCellApplyError::Sink { error, applied });
            }
            applied += 1;
            evicted.push(eviction.sector);
            if let Some(index) = self.index_of(eviction.sector) {
                let cell = self.residents.remove(index);
                self.resident_bytes = self.resident_bytes.saturating_sub(cell.bytes);
            }
        }
        let mut loaded: Vec<SectorId> = Vec::new();
        for (load, payload) in &ready {
            if let Err(error) = sink.load(load, payload) {
                return Err(PhysicsCellApplyError::Sink { error, applied });
            }
            applied += 1;
            loaded.push(load.sector);
            self.commit_resident(load, payload.len(), tick);
        }
        for load in &plan.loads {
            if load.retry {
                self.remove_in_flight(load.sector);
            }
        }
        let mut pending_sectors: Vec<SectorId> = Vec::new();
        for load in &pending {
            self.admit_in_flight(load, tick);
            pending_sectors.push(load.sector);
        }
        if let Some(frame) = &mut self.frame {
            frame.planned = Some(plan.clone());
            frame.applied = true;
        }
        // Every demand that named an exact phase and is still not covered is
        // reported with what is answering instead. The resident side was never
        // evicted to make room for the target, so `serving` is the previous
        // geometry, not a hole.
        let mut degraded: Vec<PhysicsCellDegradedCell> = Vec::new();
        if let Some(frame) = &self.frame {
            for demand in &frame.demands {
                let Some(wanted) = demand.lod.phase() else {
                    continue;
                };
                let serving = self
                    .index_of(demand.sector)
                    .and_then(|index| self.residents[index].phase);
                if serving.is_some_and(|phase| demand.lod.satisfied_by(phase)) {
                    continue;
                }
                degraded.push(PhysicsCellDegradedCell {
                    sector: demand.sector,
                    wanted,
                    serving,
                });
            }
        }
        Ok(PhysicsCellApplyReport {
            tick,
            loaded,
            evicted,
            pending: pending_sectors,
            degraded,
            resident_bytes: self.resident_bytes,
        })
    }

    /// Closes the open frame.
    ///
    /// Closing advances the tick the eviction policy reads and drops the merged
    /// demand. A frame that demanded cells but published nothing is refused, so a
    /// plan cannot be silently forgotten between ticks; such a frame is closed with
    /// [`Self::abort_frame`], which changes nothing. A frame with no demand may be
    /// closed directly, because there is nothing to publish.
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::NoFrameOpen`] or
    /// [`PhysicsCellLifecycleError::FrameNotApplied`].
    pub fn end_frame(&mut self) -> Result<PhysicsCellFrameReport, PhysicsCellLifecycleError> {
        let Some(frame) = self.frame.take() else {
            return Err(PhysicsCellLifecycleError::NoFrameOpen);
        };
        if !frame.applied && !frame.demands.is_empty() {
            let tick = frame.tick;
            self.frame = Some(frame);
            return Err(PhysicsCellLifecycleError::FrameNotApplied { tick });
        }
        self.tick = frame.tick;
        let (loads, evictions, deferred) = match &frame.planned {
            Some(plan) => (
                plan.loads.len(),
                plan.evictions.len(),
                plan.deferred_loads.len(),
            ),
            None => (0, 0, 0),
        };
        Ok(PhysicsCellFrameReport {
            tick: frame.tick,
            demands: frame.demands.len(),
            merged: frame.merged,
            loads,
            evictions,
            deferred_loads: deferred,
            resident_cells: self.residents.len(),
            resident_bytes: self.resident_bytes,
            in_flight: self.in_flight.len(),
        })
    }

    /// Closes the open frame without applying its plan.
    ///
    /// Residency, in-flight state, and the tick are untouched, so an aborted frame
    /// is exactly "as if it never happened".
    ///
    /// # Errors
    ///
    /// [`PhysicsCellLifecycleError::NoFrameOpen`].
    pub fn abort_frame(&mut self) -> Result<(), PhysicsCellLifecycleError> {
        if self.frame.take().is_none() {
            return Err(PhysicsCellLifecycleError::NoFrameOpen);
        }
        Ok(())
    }

    fn current_tick(&self) -> u64 {
        self.frame.as_ref().map_or(self.tick, |frame| frame.tick)
    }

    fn index_of(&self, sector: SectorId) -> Option<usize> {
        self.residents
            .binary_search_by_key(&sector, |cell| cell.sector)
            .ok()
    }

    /// Returns whether the resident set already answers one demand's LOD.
    ///
    /// A resident loaded without a stated LOD ([`CollisionLodRequirement::Any`])
    /// cannot prove it covers an exact demand, so it is re-demanded once rather
    /// than assumed to be the wanted geometry.
    fn satisfies(&self, demand: &PhysicsCellDemand) -> bool {
        let Some(index) = self.index_of(demand.sector) else {
            return false;
        };
        if demand.lod.is_any() {
            return true;
        }
        self.residents[index]
            .phase
            .is_some_and(|resident| demand.lod.satisfied_by(resident))
    }

    fn require_resident(&self, sector: SectorId) -> Result<usize, PhysicsCellStreamError> {
        if let Some(index) = self.index_of(sector) {
            return Ok(index);
        }
        if self.is_loading(sector) {
            return Err(PhysicsCellStreamError::Loading { sector });
        }
        Err(PhysicsCellStreamError::NotResident { sector })
    }

    fn eviction_order(left: &ResidentCell, right: &ResidentCell) -> Ordering {
        right
            .priority
            .cmp(&left.priority)
            .then(left.last_use.cmp(&right.last_use))
            .then(left.sector.cmp(&right.sector))
    }

    fn commit_resident(&mut self, load: &PhysicsCellLoad, bytes: usize, tick: u64) {
        let cell = ResidentCell {
            sector: load.sector,
            revision: load.revision,
            bytes,
            priority: load.priority,
            last_use: tick,
            pins: 0,
            last_query_tick: None,
            phase: load.lod.phase(),
        };
        match self
            .residents
            .binary_search_by_key(&load.sector, |resident| resident.sector)
        {
            Ok(index) => {
                let replaced = self.residents[index];
                self.resident_bytes = self.resident_bytes.saturating_sub(replaced.bytes);
                self.resident_bytes = self.resident_bytes.saturating_add(bytes);
                self.residents[index] = cell;
            }
            Err(index) => {
                self.resident_bytes = self.resident_bytes.saturating_add(bytes);
                self.residents.insert(index, cell);
            }
        }
    }

    fn admit_in_flight(&mut self, load: &PhysicsCellLoad, tick: u64) {
        if self.is_loading(load.sector) {
            return;
        }
        let entry = InFlightCell {
            sector: load.sector,
            priority: load.priority,
            expected_bytes: load.expected_bytes,
            revision: load.revision,
            submitted_tick: tick,
        };
        match self
            .in_flight
            .binary_search_by_key(&load.sector, |cell| cell.sector)
        {
            Ok(index) => self.in_flight[index] = entry,
            Err(index) => self.in_flight.insert(index, entry),
        }
    }

    fn remove_in_flight(&mut self, sector: SectorId) {
        if let Ok(index) = self
            .in_flight
            .binary_search_by_key(&sector, |cell| cell.sector)
        {
            self.in_flight.remove(index);
        }
    }
}

/// Projects one load into the deferral record of a dimension.
fn deferral(load: PhysicsCellLoad, reason: DeferralReason) -> PhysicsCellDeferral {
    PhysicsCellDeferral {
        sector: load.sector,
        priority: load.priority,
        distance: load.distance,
        expected_bytes: load.expected_bytes,
        reason,
    }
}
