//! Deterministic water-surface geometry generated from a hydrology river network.
//!
//! This module turns the integer hydrology state that `prism_world_sim` owns
//! (`HydrologyCell` water/ice/capacity/elevation plus the flow accumulation of
//! `RiverNetwork`) into the geometry and the device records a renderer needs:
//!
//! * [`WaterSurfaceMesh`] — a welded vertex buffer, an index buffer and one strip
//!   per draw, generated on the lattice `x`/`z` plane in millimetres.
//! * [`record::WaterSurfaceCellRecord`] — the 64-byte per-cell kernel input.
//! * [`WaterSurfaceBudget`] — the four-dimensional fail-closed budget every build
//!   is admitted against before anything is allocated.
//!
//! The simulation crate is a **read-only** dependency: nothing here writes to it,
//! and the adapter is a value copy ([`WaterCellSample`]) rather than a borrow, so
//! this crate does not take a build dependency on `prism_world_sim` at all. The
//! design record is `docs/water_surface_geometry_zh.md`; the conversions live in
//! [`math`], the record ABI in [`record`] and the topology in [`topology`].
//!
//! ## The shape of a build
//!
//! ```text
//! input (cells + reaches + ponds)
//!   -> math::cell_surface        level_mm, depth_mm, half_width_mm  (integers)
//!   -> topology::corner_levels   four welded corner heights per cell (max rule)
//!   -> topology::WaterSurfaceMesh  shared vertices, 6 indices per cell, strips
//!   -> record::WaterSurfaceCellRecord  the same cells as 64-byte kernel input
//! ```
//!
//! ## Determinism
//!
//! Every value is an integer function of the integer input (see the argument in
//! [`math`]), the build iterates inputs in declaration order, and the only
//! associative containers are `BTreeMap`/`BTreeSet`, which iterate in key order
//! rather than in hash order. Two builds over the same input therefore produce
//! the same bytes, which `text/unit/water_surface_geometry.rs` asserts rather than
//! assumes.

use std::collections::BTreeMap;
use std::fmt;

pub mod math;
pub mod record;
pub mod topology;

pub use math::{
    cell_surface, column_mm, corner_lattice, corner_mm, half_width_mm, WaterCellCoord,
    WaterCellSample, WaterCellSurface, WaterSurfaceProfile, WATER_SURFACE_ABI_VERSION,
    WATER_SURFACE_CELL_BYTES, WATER_SURFACE_CELL_WORDS, WATER_SURFACE_CORNER_COUNT,
    WATER_SURFACE_ENTRY, WATER_SURFACE_INDICES_PER_CELL, WATER_SURFACE_MAX_ABS_COORD,
    WATER_SURFACE_MAX_ABS_ELEVATION, WATER_SURFACE_MAX_ACCUMULATION, WATER_SURFACE_MAX_CELL_MM,
    WATER_SURFACE_MAX_DEPTH_MM, WATER_SURFACE_MAX_ELEVATION_MM, WATER_SURFACE_MAX_FLOW_GAIN_MM,
    WATER_SURFACE_MAX_HALF_WIDTH_MM, WATER_SURFACE_MAX_WATER_UNITS, WATER_SURFACE_MIN_CELL_MM,
    WATER_SURFACE_QUAD_INDICES, WATER_SURFACE_STRIP_BYTES, WATER_SURFACE_STRIP_WORDS,
    WATER_SURFACE_UNIFORM_BYTES, WATER_SURFACE_VERTEX_BYTES, WATER_SURFACE_VERTEX_FLAGS,
    WATER_SURFACE_VERTEX_WORDS, WATER_SURFACE_VERTICES_PER_CELL, WATER_SURFACE_WORKGROUP,
    WATER_SURFACE_WORK_PER_CELL, WATER_SURFACE_WORK_PER_SAMPLE, WATER_SURFACE_WORK_PER_TRIANGLE,
};
pub use record::{
    WaterSurfaceCellRecord, WaterSurfaceStrip, WaterSurfaceVertex, WATER_SURFACE_CELL_FLAGS,
    WATER_SURFACE_CELL_FLAG_CHANNEL, WATER_SURFACE_CELL_FLAG_POND, WATER_SURFACE_CELL_RECORD_BYTES,
    WATER_SURFACE_STRIP_KINDS, WATER_SURFACE_STRIP_KIND_POND, WATER_SURFACE_STRIP_KIND_REACH,
    WATER_SURFACE_STRIP_NO_REACH, WATER_SURFACE_VERTEX_BYTES as WATER_SURFACE_VERTEX_STRIDE,
};
pub use topology::{
    cell_level_mm, corner_level_mm, corner_levels_mm, plan, plan_and_admit, WaterCornerKey,
    WaterSurfaceMesh, WaterSurfacePlan,
};

/// One river reach: the ordered cells of a channel from headwater to mouth.
///
/// The cells are taken upstream to downstream, exactly as
/// `prism_world_sim::RiverReach::cells` orders them, and consecutive cells must be
/// lattice axis neighbours: the ribbon is the union of the reach's cell
/// footprints, so a gap in the chain would be a gap in the water.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfaceReach {
    /// The reach's cells, upstream to downstream.
    pub cells: Vec<WaterCellCoord>,
}

impl WaterSurfaceReach {
    /// Creates a reach from its ordered cells.
    #[must_use]
    pub const fn new(cells: Vec<WaterCellCoord>) -> Self {
        Self { cells }
    }

    /// Number of cells in the reach.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether the reach has no cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// Read-only view of the hydrology state a build consumes.
///
/// The three methods are the whole contract, so a caller can implement this over
/// `prism_world_sim::HydrologyField` and `RiverNetwork` without this crate
/// depending on either: a reach copies `RiverReach::cells`, a pond marks a wet
/// cell that no reach covers, and a sample copies the five hydrology integers.
pub trait WaterSurfaceInput {
    /// The reaches, in the network's own order.
    fn reaches(&self) -> &[WaterSurfaceReach];

    /// Wet cells that no reach covers, i.e. the ponds and flooded hollows.
    fn ponds(&self) -> &[WaterCellCoord];

    /// The hydrology state of one cell, or `None` when it is outside the domain.
    fn sample(&self, coord: WaterCellCoord) -> Option<&WaterCellSample>;
}

/// An owned, ordered input: the adapter a caller fills from the simulation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfaceWorld {
    reaches: Vec<WaterSurfaceReach>,
    ponds: Vec<WaterCellCoord>,
    samples: BTreeMap<WaterCellCoord, WaterCellSample>,
}

impl WaterSurfaceWorld {
    /// Creates an empty world.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reaches: Vec::new(),
            ponds: Vec::new(),
            samples: BTreeMap::new(),
        }
    }

    /// Appends one reach and returns the receiver for chaining.
    #[must_use]
    pub fn with_reach(mut self, cells: Vec<WaterCellCoord>) -> Self {
        self.reaches.push(WaterSurfaceReach::new(cells));
        self
    }

    /// Appends one pond cell and returns the receiver for chaining.
    #[must_use]
    pub fn with_pond(mut self, coord: WaterCellCoord) -> Self {
        self.ponds.push(coord);
        self
    }

    /// Inserts one hydrology sample and returns the receiver for chaining.
    #[must_use]
    pub fn with_sample(mut self, sample: WaterCellSample) -> Self {
        self.samples.insert(sample.coord, sample);
        self
    }

    /// The reaches, in declaration order.
    #[must_use]
    pub fn reaches(&self) -> &[WaterSurfaceReach] {
        &self.reaches
    }

    /// The pond cells, in declaration order.
    #[must_use]
    pub fn ponds(&self) -> &[WaterCellCoord] {
        &self.ponds
    }

    /// The hydrology sample of one cell.
    #[must_use]
    pub fn sample(&self, coord: WaterCellCoord) -> Option<&WaterCellSample> {
        self.samples.get(&coord)
    }
}

impl WaterSurfaceInput for WaterSurfaceWorld {
    fn reaches(&self) -> &[WaterSurfaceReach] {
        &self.reaches
    }

    fn ponds(&self) -> &[WaterCellCoord] {
        &self.ponds
    }

    fn sample(&self, coord: WaterCellCoord) -> Option<&WaterCellSample> {
        self.samples.get(&coord)
    }
}

/// The four-dimensional build budget.
///
/// Every field is a hard ceiling and every comparison is `>` on a `u64`, so a
/// plan that needs exactly `limit + 1` of anything is refused. The budget is
/// checked by [`WaterSurfaceBudget::admit`] against a plan that allocated
/// nothing, which is what makes the refusal happen before any allocation or state
/// change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceBudget {
    /// Ceiling on the number of reaches.
    pub max_reaches: u64,
    /// Ceiling on the vertices, counted as the conservative `4 * cells` bound.
    pub max_vertices: u64,
    /// Ceiling on the device bytes: cell records, vertices and indices.
    pub max_bytes: u64,
    /// Ceiling on the integer work units.
    pub max_work: u64,
}

impl WaterSurfaceBudget {
    /// Creates a budget, rejecting a zero ceiling on any dimension.
    ///
    /// A zero ceiling would make every input fail, which is never what a caller
    /// means, so it is a construction error instead of a silent empty mesh.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::DegenerateBudget`] for a zero field.
    pub fn try_new(
        max_reaches: u64,
        max_vertices: u64,
        max_bytes: u64,
        max_work: u64,
    ) -> Result<Self, WaterSurfaceError> {
        for (dimension, value) in [
            ("reaches", max_reaches),
            ("vertices", max_vertices),
            ("bytes", max_bytes),
            ("work", max_work),
        ] {
            if value == 0 {
                return Err(WaterSurfaceError::DegenerateBudget { dimension });
            }
        }
        Ok(Self {
            max_reaches,
            max_vertices,
            max_bytes,
            max_work,
        })
    }

    /// A budget that admits anything the address space admits.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_reaches: u64::MAX,
            max_vertices: u64::MAX,
            max_bytes: u64::MAX,
            max_work: u64::MAX,
        }
    }

    /// Checks a plan against all four dimensions, in declaration order.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::BudgetExceeded`] naming the first dimension the plan
    /// exceeds, with the required amount and the ceiling.
    pub fn admit(&self, plan: &WaterSurfacePlan) -> Result<(), WaterSurfaceError> {
        for (dimension, required, limit) in [
            ("reaches", plan.reaches, self.max_reaches),
            ("vertices", plan.vertices, self.max_vertices),
            ("bytes", plan.bytes, self.max_bytes),
            ("work", plan.work, self.max_work),
        ] {
            if required > limit {
                return Err(WaterSurfaceError::BudgetExceeded {
                    dimension,
                    required,
                    limit,
                });
            }
        }
        Ok(())
    }
}

/// The mesh held by a [`WaterSurfaceBuilder`], rebuilt in place.
///
/// A refused rebuild leaves [`Self::mesh`] exactly as it was and only bumps
/// [`Self::refused`], so a caller can keep rendering the previous frame's water
/// instead of losing it to a bad input.
#[derive(Clone, Debug)]
pub struct WaterSurfaceBuilder {
    profile: WaterSurfaceProfile,
    budget: WaterSurfaceBudget,
    mesh: WaterSurfaceMesh,
    refused: u64,
    rebuilds: u64,
}

impl WaterSurfaceBuilder {
    /// Creates a builder holding an empty mesh.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError`] when the profile leaves the admitted domain.
    pub fn new(
        profile: WaterSurfaceProfile,
        budget: WaterSurfaceBudget,
    ) -> Result<Self, WaterSurfaceError> {
        profile.validate()?;
        Ok(Self {
            profile,
            budget,
            mesh: WaterSurfaceMesh::default(),
            refused: 0,
            rebuilds: 0,
        })
    }

    /// Rebuilds the mesh from `input`.
    ///
    /// The new mesh is built into a local value and only swapped in on success,
    /// so the refusal path performs no write at all.
    ///
    /// # Errors
    ///
    /// Any [`WaterSurfaceError`] [`WaterSurfaceMesh::build`] reports; the mesh is
    /// left untouched and [`Self::refused`] counts the attempt.
    pub fn rebuild(&mut self, input: &dyn WaterSurfaceInput) -> Result<(), WaterSurfaceError> {
        match WaterSurfaceMesh::build(input, &self.profile, &self.budget) {
            Ok(mesh) => {
                self.mesh = mesh;
                self.rebuilds = self.rebuilds.saturating_add(1);
                Ok(())
            }
            Err(error) => {
                self.refused = self.refused.saturating_add(1);
                Err(error)
            }
        }
    }

    /// The mesh currently held.
    #[must_use]
    pub const fn mesh(&self) -> &WaterSurfaceMesh {
        &self.mesh
    }

    /// The profile the builder converts with.
    #[must_use]
    pub const fn profile(&self) -> &WaterSurfaceProfile {
        &self.profile
    }

    /// The budget the builder admits against.
    #[must_use]
    pub const fn budget(&self) -> &WaterSurfaceBudget {
        &self.budget
    }

    /// How many rebuilds were refused.
    #[must_use]
    pub const fn refused(&self) -> u64 {
        self.refused
    }

    /// How many rebuilds succeeded.
    #[must_use]
    pub const fn rebuilds(&self) -> u64 {
        self.rebuilds
    }
}

/// Everything a water-surface build can refuse, with the numbers that made it
/// refuse.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaterSurfaceError {
    /// A profile field left its admitted range.
    ProfileOutOfDomain {
        /// Field name.
        field: &'static str,
        /// Rejected value.
        value: i64,
        /// Inclusive lower bound.
        min: i64,
        /// Inclusive upper bound.
        max: i64,
    },
    /// `cell_mm` was odd, so a half cell would not be a whole millimetre.
    ProfileCellNotEven {
        /// Rejected cell edge.
        cell_mm: i32,
    },
    /// The minimum half width exceeded the maximum.
    ProfileWidthInverted {
        /// Minimum half width.
        min: i32,
        /// Maximum half width.
        max: i32,
    },
    /// A hydrology sample left its admitted range.
    SampleOutOfDomain {
        /// Cell the sample belongs to.
        coord: WaterCellCoord,
        /// Field name.
        field: &'static str,
        /// Rejected value.
        value: i64,
        /// Inclusive lower bound.
        min: i64,
        /// Inclusive upper bound.
        max: i64,
    },
    /// An integer conversion would have left its type.
    ArithmeticOverflow {
        /// Operation that overflowed.
        operation: &'static str,
    },
    /// A byte slice was too short for the record it was decoded as.
    ShortSlice {
        /// Bytes required.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// A reserved word or an undefined flag bit was not zero.
    ReservedWordNotZero {
        /// The offending word.
        word: u32,
    },
    /// A strip record carried a kind this ABI does not define.
    StripKindOutOfRange {
        /// The offending kind.
        kind: u32,
    },
    /// A record carried a foreign ABI version.
    AbiMismatch {
        /// The version found in the record.
        abi: u32,
    },
    /// A corner index was above the quad's four corners.
    CornerOutOfRange {
        /// The offending corner.
        corner: u8,
    },
    /// A reach had no cells.
    ReachEmpty {
        /// Reach index.
        reach: u32,
    },
    /// Two consecutive reach cells were not axis neighbours.
    ReachNotContiguous {
        /// Reach index.
        reach: u32,
        /// Position of the first cell of the offending pair.
        position: u32,
        /// The upstream cell.
        from: WaterCellCoord,
        /// The downstream cell.
        to: WaterCellCoord,
    },
    /// A cell was claimed twice.
    DuplicateCell {
        /// The repeated cell.
        coord: WaterCellCoord,
    },
    /// A covered cell had no hydrology state.
    MissingSample {
        /// The cell without a sample.
        coord: WaterCellCoord,
    },
    /// A budget dimension was exceeded.
    BudgetExceeded {
        /// Dimension name: `reaches`, `vertices`, `bytes` or `work`.
        dimension: &'static str,
        /// What the plan required.
        required: u64,
        /// The ceiling.
        limit: u64,
    },
    /// A budget ceiling was zero.
    DegenerateBudget {
        /// Dimension name.
        dimension: &'static str,
    },
    /// The build produced a different shape than its own plan promised.
    PlanMismatch,
    /// A readback buffer was too small for the records copied into it.
    ReadbackTooShort {
        /// Bytes required.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// A device stage was asked for more cells than its capacity.
    CapacityExceeded {
        /// Cells required.
        required: u32,
        /// Cells the stage owns.
        capacity: u32,
    },
    /// A device buffer would have exceeded the caller's byte ceiling.
    BufferBudgetExceeded {
        /// Bytes required.
        required: u64,
        /// The ceiling.
        limit: u64,
    },
    /// A device buffer would have exceeded an adapter binding limit.
    DeviceLimitExceeded {
        /// Buffer name.
        limit: &'static str,
        /// Bytes required.
        required: u64,
        /// Bytes the adapter allows.
        allowed: u64,
    },
}

impl fmt::Display for WaterSurfaceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProfileOutOfDomain {
                field,
                value,
                min,
                max,
            } => write!(
                formatter,
                "water surface profile field {field} = {value} outside [{min}, {max}]"
            ),
            Self::ProfileCellNotEven { cell_mm } => write!(
                formatter,
                "water surface profile cell_mm = {cell_mm} must be even"
            ),
            Self::ProfileWidthInverted { min, max } => write!(
                formatter,
                "water surface profile min_half_width_mm = {min} exceeds max_half_width_mm = {max}"
            ),
            Self::SampleOutOfDomain {
                coord,
                field,
                value,
                min,
                max,
            } => write!(
                formatter,
                "water surface sample at ({}, {}) field {field} = {value} outside [{min}, {max}]",
                coord.x, coord.z
            ),
            Self::ArithmeticOverflow { operation } => {
                write!(formatter, "water surface overflow in {operation}")
            }
            Self::ShortSlice {
                required,
                available,
            } => write!(
                formatter,
                "water surface record needs {required} bytes, {available} available"
            ),
            Self::ReservedWordNotZero { word } => {
                write!(formatter, "water surface reserved word is not zero: {word:#x}")
            }
            Self::StripKindOutOfRange { kind } => {
                write!(formatter, "water surface strip kind {kind} is undefined")
            }
            Self::AbiMismatch { abi } => write!(
                formatter,
                "water surface record ABI {abi} is not {WATER_SURFACE_ABI_VERSION}"
            ),
            Self::CornerOutOfRange { corner } => {
                write!(formatter, "water surface corner {corner} is above 3")
            }
            Self::ReachEmpty { reach } => write!(formatter, "water surface reach {reach} is empty"),
            Self::ReachNotContiguous {
                reach,
                position,
                from,
                to,
            } => write!(
                formatter,
                "water surface reach {reach} cell {position} ({}, {}) is not an axis neighbour of ({}, {})",
                from.x, from.z, to.x, to.z
            ),
            Self::DuplicateCell { coord } => write!(
                formatter,
                "water surface cell ({}, {}) is claimed twice",
                coord.x, coord.z
            ),
            Self::MissingSample { coord } => write!(
                formatter,
                "water surface cell ({}, {}) has no hydrology sample",
                coord.x, coord.z
            ),
            Self::BudgetExceeded {
                dimension,
                required,
                limit,
            } => write!(
                formatter,
                "water surface {dimension} budget exceeded: {required} > {limit}"
            ),
            Self::DegenerateBudget { dimension } => {
                write!(formatter, "water surface {dimension} budget is zero")
            }
            Self::PlanMismatch => write!(formatter, "water surface build disagrees with its plan"),
            Self::ReadbackTooShort {
                required,
                available,
            } => write!(
                formatter,
                "water surface readback needs {required} bytes, {available} available"
            ),
            Self::CapacityExceeded { required, capacity } => write!(
                formatter,
                "water surface stage capacity exceeded: {required} > {capacity}"
            ),
            Self::BufferBudgetExceeded { required, limit } => write!(
                formatter,
                "water surface device bytes {required} exceed the ceiling {limit}"
            ),
            Self::DeviceLimitExceeded {
                limit,
                required,
                allowed,
            } => write!(
                formatter,
                "water surface {limit} buffer needs {required} bytes, adapter allows {allowed}"
            ),
        }
    }
}

impl std::error::Error for WaterSurfaceError {}

#[cfg(test)]
#[path = "../text/unit/water_surface_geometry.rs"]
mod water_surface_geometry_tests;
