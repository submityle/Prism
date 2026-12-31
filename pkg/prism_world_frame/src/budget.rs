//! Per-dimension frame budget, checked before every action.
//!
//! The budget is deliberately multi-dimensional rather than a single number:
//! a frame that is allowed eight sub-steps is not thereby allowed eight
//! sub-steps' worth of physics, and a cheap physics step must not silently buy
//! streaming work. Each dimension is charged, and refused, on its own, before
//! the action runs — so a refusal never leaves a partially charged ledger.

use core::fmt;

/// One independently charged dimension of frame work.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WorldFrameWorkDimension {
    /// Fixed sub-steps admitted from the clock this frame.
    SubSteps,
    /// Work units the world simulation declares for its sub-steps.
    Simulation,
    /// Work units the physics stage declares for its sub-steps.
    Physics,
    /// Work units the terrain write-back stage declares for its one rebuild.
    Region,
    /// Work units the streaming stage declares for its passes.
    Streaming,
    /// Work units the residency stage declares for its one plan.
    Residency,
}

impl WorldFrameWorkDimension {
    /// Every dimension, in the order they are first chargeable.
    pub const ORDER: [Self; 6] = [
        Self::SubSteps,
        Self::Simulation,
        Self::Physics,
        Self::Region,
        Self::Streaming,
        Self::Residency,
    ];

    /// Number of dimensions.
    pub const COUNT: usize = Self::ORDER.len();

    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SubSteps => "sub_steps",
            Self::Simulation => "simulation",
            Self::Physics => "physics",
            Self::Region => "region",
            Self::Streaming => "streaming",
            Self::Residency => "residency",
        }
    }

    /// Zero-based position in [`WorldFrameWorkDimension::ORDER`].
    pub const fn index(self) -> usize {
        match self {
            Self::SubSteps => 0,
            Self::Simulation => 1,
            Self::Physics => 2,
            Self::Region => 3,
            Self::Streaming => 4,
            Self::Residency => 5,
        }
    }
}

impl fmt::Display for WorldFrameWorkDimension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// The frame's per-dimension work ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameBudget {
    max_substeps: u32,
    simulation_work: u64,
    physics_work: u64,
    region_work: u64,
    streaming_work: u64,
    residency_work: u64,
}

impl WorldFrameBudget {
    /// A budget that refuses nothing.
    pub const UNLIMITED: Self = Self {
        max_substeps: u32::MAX,
        simulation_work: u64::MAX,
        physics_work: u64::MAX,
        region_work: u64::MAX,
        streaming_work: u64::MAX,
        residency_work: u64::MAX,
    };

    /// Builds a budget from one ceiling per dimension.
    ///
    /// This constructor predates the terrain write-back stage, so it leaves the
    /// region dimension *closed* (zero) rather than unlimited: a host that
    /// composes a terrain stage must opt in with
    /// [`WorldFrameBudget::with_region_work`], and until it does the first frame
    /// with a delta is refused before the store is touched. A budget that silently
    /// allowed unbudgeted rebuilds would be the one failure mode this dimension
    /// exists to prevent.
    pub const fn new(
        max_substeps: u32,
        simulation_work: u64,
        physics_work: u64,
        streaming_work: u64,
        residency_work: u64,
    ) -> Self {
        Self {
            max_substeps,
            simulation_work,
            physics_work,
            region_work: 0,
            streaming_work,
            residency_work,
        }
    }

    /// Sets the terrain write-back ceiling.
    pub const fn with_region_work(mut self, region_work: u64) -> Self {
        self.region_work = region_work;
        self
    }

    /// Terrain write-back ceiling, as a work-unit count.
    pub const fn region_work(self) -> u64 {
        self.region_work
    }

    /// Ceiling of one dimension, as a work-unit count.
    pub const fn limit(self, dimension: WorldFrameWorkDimension) -> u64 {
        match dimension {
            WorldFrameWorkDimension::SubSteps => self.max_substeps as u64,
            WorldFrameWorkDimension::Simulation => self.simulation_work,
            WorldFrameWorkDimension::Physics => self.physics_work,
            WorldFrameWorkDimension::Region => self.region_work,
            WorldFrameWorkDimension::Streaming => self.streaming_work,
            WorldFrameWorkDimension::Residency => self.residency_work,
        }
    }

    /// Sub-step ceiling, as a sub-step count.
    pub const fn max_substeps(self) -> u32 {
        self.max_substeps
    }
}

impl Default for WorldFrameBudget {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// A refused charge: the action did not run and the ledger did not move.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameBudgetExceeded {
    /// The dimension that refused the charge.
    pub dimension: WorldFrameWorkDimension,
    /// Units already charged in that dimension this frame.
    pub used: u64,
    /// Units the action asked for.
    pub requested: u64,
    /// `used + requested`, saturated.
    pub required: u64,
    /// Ceiling of that dimension.
    pub limit: u64,
}

impl WorldFrameBudgetExceeded {
    /// Units the action would have overshot the ceiling by.
    pub const fn overshoot(self) -> u64 {
        self.required.saturating_sub(self.limit)
    }
}

impl fmt::Display for WorldFrameBudgetExceeded {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "frame budget refused {}: {} used + {} requested = {} > {}",
            self.dimension, self.used, self.requested, self.required, self.limit
        )
    }
}

/// One dimension's charged and remaining units.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFrameWorkRow {
    /// Units charged this frame.
    pub used: u64,
    /// Ceiling of the dimension.
    pub limit: u64,
}

impl WorldFrameWorkRow {
    /// Units still available, saturated at zero.
    pub const fn headroom(self) -> u64 {
        self.limit.saturating_sub(self.used)
    }
}

/// The frame's charged and available work, one row per dimension.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFrameWorkSnapshot {
    /// Sub-step row.
    pub substeps: WorldFrameWorkRow,
    /// Simulation row.
    pub simulation: WorldFrameWorkRow,
    /// Physics row.
    pub physics: WorldFrameWorkRow,
    /// Terrain write-back row.
    pub region: WorldFrameWorkRow,
    /// Streaming row.
    pub streaming: WorldFrameWorkRow,
    /// Residency row.
    pub residency: WorldFrameWorkRow,
}

impl WorldFrameWorkSnapshot {
    /// The row of one dimension.
    pub const fn row(self, dimension: WorldFrameWorkDimension) -> WorldFrameWorkRow {
        match dimension {
            WorldFrameWorkDimension::SubSteps => self.substeps,
            WorldFrameWorkDimension::Simulation => self.simulation,
            WorldFrameWorkDimension::Physics => self.physics,
            WorldFrameWorkDimension::Region => self.region,
            WorldFrameWorkDimension::Streaming => self.streaming,
            WorldFrameWorkDimension::Residency => self.residency,
        }
    }

    /// Units charged in one dimension.
    pub const fn used(self, dimension: WorldFrameWorkDimension) -> u64 {
        self.row(dimension).used
    }

    /// Ceiling of one dimension.
    pub const fn limit(self, dimension: WorldFrameWorkDimension) -> u64 {
        self.row(dimension).limit
    }

    /// Units charged across every dimension, saturated.
    pub fn total_used(self) -> u64 {
        WorldFrameWorkDimension::ORDER
            .iter()
            .fold(0_u64, |total, dimension| {
                total.saturating_add(self.used(*dimension))
            })
    }
}

/// The running per-frame charge ledger.
///
/// Every charge is checked against its own dimension before it is applied, so
/// [`WorldFrameWorkLedger::reserve`] is atomic: it either charges `units` or
/// leaves the ledger byte-for-byte unchanged.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorldFrameWorkLedger {
    budget: WorldFrameBudget,
    used: [u64; WorldFrameWorkDimension::COUNT],
}

impl WorldFrameWorkLedger {
    /// Opens an empty ledger under `budget`.
    pub const fn new(budget: WorldFrameBudget) -> Self {
        Self {
            budget,
            used: [0; WorldFrameWorkDimension::COUNT],
        }
    }

    /// The ceiling this ledger charges against.
    pub const fn budget(&self) -> WorldFrameBudget {
        self.budget
    }

    /// Charges `units` to one dimension, or refuses without charging anything.
    ///
    /// # Errors
    ///
    /// Returns [`WorldFrameBudgetExceeded`] when `used + units` would exceed the
    /// dimension's ceiling.
    pub fn reserve(
        &mut self,
        dimension: WorldFrameWorkDimension,
        units: u64,
    ) -> Result<(), WorldFrameBudgetExceeded> {
        let used = self.used[dimension.index()];
        let required = used.saturating_add(units);
        let limit = self.budget.limit(dimension);
        if required > limit {
            return Err(WorldFrameBudgetExceeded {
                dimension,
                used,
                requested: units,
                required,
                limit,
            });
        }
        self.used[dimension.index()] = required;
        Ok(())
    }

    /// Units charged in one dimension.
    pub const fn used(&self, dimension: WorldFrameWorkDimension) -> u64 {
        self.used[dimension.index()]
    }

    /// Units still available in one dimension.
    pub const fn remaining(&self, dimension: WorldFrameWorkDimension) -> u64 {
        self.budget
            .limit(dimension)
            .saturating_sub(self.used(dimension))
    }

    /// The ledger as a report snapshot.
    pub fn snapshot(&self) -> WorldFrameWorkSnapshot {
        let row = |dimension: WorldFrameWorkDimension| WorldFrameWorkRow {
            used: self.used(dimension),
            limit: self.budget.limit(dimension),
        };
        WorldFrameWorkSnapshot {
            substeps: row(WorldFrameWorkDimension::SubSteps),
            simulation: row(WorldFrameWorkDimension::Simulation),
            physics: row(WorldFrameWorkDimension::Physics),
            region: row(WorldFrameWorkDimension::Region),
            streaming: row(WorldFrameWorkDimension::Streaming),
            residency: row(WorldFrameWorkDimension::Residency),
        }
    }
}
