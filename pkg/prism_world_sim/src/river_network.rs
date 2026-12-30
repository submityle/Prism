//! Deterministic river-network extraction on top of the discrete D8 field.
//!
//! The extraction is a pure function of the stored hydrology, the active
//! region, and the [`RiverConfig`], so a replay derives the same network from
//! the same previous-tick state instead of trusting a copy of it. The flow
//! accumulation itself is not re-implemented here: it comes from
//! [`HydrologyField::analyze_d8`], which already owns the integer accumulation,
//! the strictly-lower downhill choice, and the `(elevation, coord)` tie-break.
//! This module adds what the analysis does not model:
//!
//! * reaches (河道链) that partition the river cells into maximal chains,
//! * confluences (汇流点) with explicit inflow and outflow reach identifiers,
//! * the channel membership the transport coupling reads, and
//! * the admission limits of the whole watershed phase.
//!
//! Reach identifiers follow one canonical order: the river cells are visited by
//! strictly decreasing elevation with the coordinate as tie-break, which is a
//! valid upstream-to-downstream order because routing only ever steps downhill.
//! The identifiers are therefore independent of the insertion order of the
//! sparse cells and identical on every replay.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::hydrology::{HydrologyAnalysisBudget, HydrologyAnalysisError, HydrologyField};
use crate::types::{CellCoord, Region};

/// Accumulation work charged per analyzed cell.
///
/// The analysis probes exactly eight horizontal neighbours and pushes exactly
/// one accumulation value per cell, so the cost of the accumulation walk is a
/// pure function of the cell count and can be admitted before it starts.
pub const ACCUMULATION_WORK_PER_CELL: u64 = 9;

/// Admission dimension of the watershed phase.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WatershedBudgetDimension {
    /// Number of weather events active in the tick.
    Events,
    /// Number of extracted river reaches.
    Segments,
    /// Number of extracted confluence points.
    Confluences,
    /// Accumulation work of the river-network extraction.
    AccumulationWork,
}

/// Units one watershed phase consumes, one field per admission dimension.
///
/// The weather-event phase fills the event dimension and leaves the three river
/// dimensions at zero; the river-extraction phase fills the three river
/// dimensions and leaves the event dimension at zero. [`BudgetUsage`] reports
/// the sum, so a caller can assert on all four limits together.
///
/// [`BudgetUsage`]: crate::BudgetUsage
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WatershedRequirement {
    /// Weather events active in the tick.
    pub events: u64,
    /// River reaches extracted from the water field.
    pub segments: u64,
    /// Confluence points extracted from the water field.
    pub confluences: u64,
    /// Accumulation work of the extraction.
    pub accumulation_work: u64,
}

impl WatershedRequirement {
    /// The empty requirement.
    pub const ZERO: Self = Self {
        events: 0,
        segments: 0,
        confluences: 0,
        accumulation_work: 0,
    };

    /// Creates a requirement from the four dimensions.
    pub const fn new(events: u64, segments: u64, confluences: u64, accumulation_work: u64) -> Self {
        Self {
            events,
            segments,
            confluences,
            accumulation_work,
        }
    }

    /// Sums two requirements without overflowing.
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            events: self.events.saturating_add(other.events),
            segments: self.segments.saturating_add(other.segments),
            confluences: self.confluences.saturating_add(other.confluences),
            accumulation_work: self
                .accumulation_work
                .saturating_add(other.accumulation_work),
        }
    }
}

/// Fail-closed admission limits of the watershed phase.
///
/// All four dimensions are admitted as a whole before any field is written: a
/// phase that needs more than one limit is rejected and the tick restores its
/// pre-tick snapshot, so no partially extracted network is ever published.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WatershedBudget {
    /// Maximum number of weather events active in one tick.
    pub max_events: u64,
    /// Maximum number of river reaches extracted in one tick.
    pub max_segments: u64,
    /// Maximum number of confluence points extracted in one tick.
    pub max_confluences: u64,
    /// Maximum accumulation work of the extraction.
    pub max_accumulation_work: u64,
}

impl WatershedBudget {
    /// Creates explicit admission limits.
    pub const fn new(
        max_events: u64,
        max_segments: u64,
        max_confluences: u64,
        max_accumulation_work: u64,
    ) -> Self {
        Self {
            max_events,
            max_segments,
            max_confluences,
            max_accumulation_work,
        }
    }

    /// Creates limits that admit every possible phase.
    pub const fn unbounded() -> Self {
        Self {
            max_events: u64::MAX,
            max_segments: u64::MAX,
            max_confluences: u64::MAX,
            max_accumulation_work: u64::MAX,
        }
    }

    /// Derives the limits from the shared tick budget.
    ///
    /// Events and reaches are bounded by the tick's own work allowance, the
    /// accumulation work by the same allowance times
    /// [`ACCUMULATION_WORK_PER_CELL`], so a budget can never admit a watershed
    /// phase that outgrows the tick that owns it.
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let work = work_units as u64;
        let records = output_records as u64;
        let records = if records < work { records } else { work };
        Self {
            max_events: records,
            max_segments: work,
            max_confluences: work,
            max_accumulation_work: work.saturating_mul(ACCUMULATION_WORK_PER_CELL),
        }
    }

    /// Admits a requirement as a whole, in a fixed dimension order.
    pub fn admit(&self, requirement: WatershedRequirement) -> Result<(), WatershedBudgetExceeded> {
        let checks = [
            (
                WatershedBudgetDimension::Events,
                requirement.events,
                self.max_events,
            ),
            (
                WatershedBudgetDimension::Segments,
                requirement.segments,
                self.max_segments,
            ),
            (
                WatershedBudgetDimension::Confluences,
                requirement.confluences,
                self.max_confluences,
            ),
            (
                WatershedBudgetDimension::AccumulationWork,
                requirement.accumulation_work,
                self.max_accumulation_work,
            ),
        ];
        for (dimension, required, limit) in checks {
            if required > limit {
                return Err(WatershedBudgetExceeded {
                    dimension,
                    required,
                    limit,
                });
            }
        }
        Ok(())
    }

    /// Allows `additional` more events while keeping the other limits.
    pub const fn with_max_events(mut self, max_events: u64) -> Self {
        self.max_events = max_events;
        self
    }

    /// Allows `additional` more reaches while keeping the other limits.
    pub const fn with_max_segments(mut self, max_segments: u64) -> Self {
        self.max_segments = max_segments;
        self
    }

    /// Allows `additional` more confluences while keeping the other limits.
    pub const fn with_max_confluences(mut self, max_confluences: u64) -> Self {
        self.max_confluences = max_confluences;
        self
    }

    /// Allows `additional` accumulation work while keeping the other limits.
    pub const fn with_max_accumulation_work(mut self, max_accumulation_work: u64) -> Self {
        self.max_accumulation_work = max_accumulation_work;
        self
    }
}

/// Failure of a watershed admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WatershedBudgetExceeded {
    /// Dimension that overran its limit.
    pub dimension: WatershedBudgetDimension,
    /// Units the phase requires.
    pub required: u64,
    /// Units the budget admits.
    pub limit: u64,
}

/// Parameters of the river-network extraction and of the channel coupling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RiverConfig {
    /// Accumulation a cell needs to count as a river cell.
    pub threshold: u64,
    /// Deposition ratio inside a channel, in `0..=65535`.
    ///
    /// Transport settles `carry * ratio / 65535` (floor) at a receiving cell;
    /// a channel cell uses this ratio instead of
    /// [`SedimentConfig::settle_ratio`](crate::SedimentConfig::settle_ratio),
    /// which models the lower transport capacity of a confined channel.
    pub channel_settle_ratio: u16,
}

impl RiverConfig {
    /// Creates parameters, rejecting a threshold that would admit no river.
    pub const fn new(threshold: u64, channel_settle_ratio: u16) -> Option<Self> {
        if threshold == 0 {
            None
        } else {
            Some(Self {
                threshold,
                channel_settle_ratio,
            })
        }
    }

    /// Returns the default parameters: a threshold of eight cells and a
    /// channel settle ratio of one eighth.
    pub const fn baseline() -> Self {
        Self {
            threshold: 8,
            channel_settle_ratio: 8_192,
        }
    }
}

impl Default for RiverConfig {
    fn default() -> Self {
        Self::baseline()
    }
}

/// One maximal channel chain between two junctions.
///
/// A reach starts at a headwater cell (no river cell drains into it) or at a
/// confluence cell (two or more river cells drain into it), and it ends at the
/// cell just above the next confluence or at an outlet cell that drains
/// nowhere. Every river cell belongs to exactly one reach, so the reaches
/// partition the river cells and [`RiverReach::cells`] is never empty.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RiverReach {
    /// Most upstream cell of the reach.
    pub head: CellCoord,
    /// Most downstream cell of the reach.
    pub mouth: CellCoord,
    /// Cells of the reach in upstream-to-downstream order.
    pub cells: Vec<CellCoord>,
    /// Flow accumulation at the mouth.
    pub accumulation: u64,
    /// Flow accumulation at the head.
    pub upstream_accumulation: u64,
    /// Reaches that drain into the head, sorted by reach identifier.
    ///
    /// This is empty for a headwater reach and holds at least two entries for a
    /// reach that starts at a confluence.
    pub upstream: Vec<usize>,
    /// Reach the mouth drains into, or `None` at an outlet.
    pub downstream: Option<usize>,
}

impl RiverReach {
    /// Number of cells in the reach.
    pub fn length(&self) -> u32 {
        self.cells.len() as u32
    }

    /// Returns whether the reach contains `coord`.
    pub fn contains(&self, coord: CellCoord) -> bool {
        self.cells.contains(&coord)
    }
}

/// One confluence where two or more reaches join.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RiverConfluence {
    /// Cell where the reaches join.
    pub coord: CellCoord,
    /// Flow accumulation at the confluence.
    pub accumulation: u64,
    /// Reaches that end just above the confluence, sorted by reach identifier.
    pub inflows: Vec<usize>,
    /// Reach that starts at the confluence and carries the joined flow.
    pub outflow: usize,
}

/// Deterministic river network extracted from one water field.
///
/// The network is a pure function of the stored hydrology, the active region,
/// and the [`RiverConfig`]. It is derived before routing mutates any water, so
/// the channel membership a tick uses is the one of the previous tick's end
/// state and the network never depends on the tick it steers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RiverNetwork {
    threshold: u64,
    reaches: Vec<RiverReach>,
    confluences: Vec<RiverConfluence>,
    cells: BTreeSet<CellCoord>,
    channel_edges: BTreeMap<CellCoord, CellCoord>,
    accumulation: BTreeMap<CellCoord, u64>,
    requirement: WatershedRequirement,
}

impl RiverNetwork {
    /// Extracts the network and admits it against `budget`.
    ///
    /// The accumulation work is admitted before the analysis starts, and the
    /// reach and confluence counts are admitted once the topology is known;
    /// neither step writes to any field, so a rejection leaves the world
    /// untouched.
    pub fn try_extract(
        field: &HydrologyField,
        region: Option<Region>,
        config: RiverConfig,
        budget: WatershedBudget,
    ) -> Result<Self, RiverNetworkError> {
        let coordinates = field.coordinates(region);
        let cell_count = coordinates.len() as u64;
        let accumulation_work = cell_count
            .checked_mul(ACCUMULATION_WORK_PER_CELL)
            .ok_or(RiverNetworkError::CountOverflow)?;
        budget
            .admit(WatershedRequirement {
                accumulation_work,
                ..WatershedRequirement::ZERO
            })
            .map_err(RiverNetworkError::Budget)?;

        let probe_budget = cell_count.saturating_mul(8);
        let analysis = field
            .analyze_d8(
                region,
                config.threshold,
                HydrologyAnalysisBudget::new(cell_count, probe_budget),
            )
            .map_err(RiverNetworkError::Analysis)?;

        let mut elevation = BTreeMap::<CellCoord, i32>::new();
        let mut accumulation = BTreeMap::<CellCoord, u64>::new();
        let mut is_river = BTreeSet::<CellCoord>::new();
        let mut analysis_downstream = BTreeMap::<CellCoord, Option<CellCoord>>::new();
        for cell in analysis.cells() {
            elevation.insert(cell.coord, cell.elevation);
            accumulation.insert(cell.coord, cell.accumulation);
            analysis_downstream.insert(cell.coord, cell.downstream);
            if cell.is_river {
                is_river.insert(cell.coord);
            }
        }

        // Restrict the D8 graph to the river cells: a reach never leaves the
        // channel, so a river cell whose downstream cell is not a river cell is
        // an outlet of the network.
        let mut channel_edges = BTreeMap::<CellCoord, CellCoord>::new();
        let mut upstream = BTreeMap::<CellCoord, Vec<CellCoord>>::new();
        for coord in &is_river {
            let Some(Some(destination)) = analysis_downstream.get(coord) else {
                continue;
            };
            if !is_river.contains(destination) {
                continue;
            }
            channel_edges.insert(*coord, *destination);
            upstream.entry(*destination).or_default().push(*coord);
        }
        for inflow in upstream.values_mut() {
            inflow.sort();
        }

        // Upstream-to-downstream order: routing only steps to a strictly lower
        // elevation, so decreasing elevation with the coordinate as tie-break is
        // a topological order over the channel graph.
        let mut order: Vec<CellCoord> = is_river.iter().copied().collect();
        order.sort_by(|left, right| {
            let left_elevation = elevation.get(left).copied().unwrap_or(0);
            let right_elevation = elevation.get(right).copied().unwrap_or(0);
            right_elevation
                .cmp(&left_elevation)
                .then_with(|| left.cmp(right))
        });

        let mut reach_of = BTreeMap::<CellCoord, usize>::new();
        let mut reaches: Vec<RiverReach> = Vec::new();
        for coord in order {
            let inflows = upstream.get(&coord).map_or(0usize, Vec::len);
            // A cell continues the reach of its single upstream cell when it has
            // exactly one river inflow; otherwise it starts a reach of its own.
            let continued = if inflows == 1 {
                upstream
                    .get(&coord)
                    .and_then(|list| list.first())
                    .and_then(|cell| reach_of.get(cell))
                    .copied()
            } else {
                None
            };
            let id = match continued {
                Some(id) => id,
                None => {
                    reaches.push(RiverReach {
                        head: coord,
                        mouth: coord,
                        cells: Vec::new(),
                        accumulation: accumulation.get(&coord).copied().unwrap_or(0),
                        upstream_accumulation: accumulation.get(&coord).copied().unwrap_or(0),
                        upstream: Vec::new(),
                        downstream: None,
                    });
                    reaches.len() - 1
                }
            };
            reach_of.insert(coord, id);
            let reach = &mut reaches[id];
            reach.cells.push(coord);
            reach.mouth = coord;
            reach.accumulation = accumulation.get(&coord).copied().unwrap_or(0);
        }

        let mut confluences = Vec::<RiverConfluence>::new();
        let mut inflow_reaches = BTreeMap::<CellCoord, Vec<usize>>::new();
        for coord in &is_river {
            let Some(inflow_cells) = upstream.get(coord) else {
                continue;
            };
            if inflow_cells.len() < 2 {
                continue;
            }
            let mut ids: Vec<usize> = inflow_cells
                .iter()
                .filter_map(|cell| reach_of.get(cell).copied())
                .collect::<BTreeSet<usize>>()
                .into_iter()
                .collect();
            if ids.len() < 2 {
                continue;
            }
            ids.shrink_to_fit();
            let Some(outflow) = reach_of.get(coord).copied() else {
                return Err(RiverNetworkError::CountOverflow);
            };
            inflow_reaches.insert(*coord, ids.clone());
            confluences.push(RiverConfluence {
                coord: *coord,
                accumulation: accumulation.get(coord).copied().unwrap_or(0),
                inflows: ids,
                outflow,
            });
        }

        for (id, reach) in reaches.iter_mut().enumerate() {
            reach.downstream = channel_edges
                .get(&reach.mouth)
                .and_then(|next| reach_of.get(next))
                .copied()
                .filter(|next| *next != id);
            reach.upstream = inflow_reaches.get(&reach.head).cloned().unwrap_or_default();
        }

        let requirement = WatershedRequirement {
            events: 0,
            segments: reaches.len() as u64,
            confluences: confluences.len() as u64,
            accumulation_work,
        };
        budget
            .admit(requirement)
            .map_err(RiverNetworkError::Budget)?;

        Ok(Self {
            threshold: config.threshold,
            reaches,
            confluences,
            cells: is_river,
            channel_edges,
            accumulation,
            requirement,
        })
    }

    /// Extracts the network without admission limits.
    ///
    /// Replay uses this form, because a delta that was accepted once carries the
    /// same records back into the same pre-tick state; the network is therefore
    /// reproduced bit for bit without a second copy in the delta.
    pub fn build(
        field: &HydrologyField,
        region: Option<Region>,
        config: RiverConfig,
    ) -> Result<Self, RiverNetworkError> {
        Self::try_extract(field, region, config, WatershedBudget::unbounded())
    }

    /// Accumulation threshold a cell needs to be a river cell.
    pub const fn threshold(&self) -> u64 {
        self.threshold
    }

    /// Reaches in canonical upstream-first identifier order.
    pub fn reaches(&self) -> &[RiverReach] {
        &self.reaches
    }

    /// Confluences in canonical coordinate order.
    pub fn confluences(&self) -> &[RiverConfluence] {
        &self.confluences
    }

    /// Every river cell of the network.
    pub fn cells(&self) -> &BTreeSet<CellCoord> {
        &self.cells
    }

    /// Returns whether `coord` is a river cell of this network.
    pub fn is_channel(&self, coord: CellCoord) -> bool {
        self.cells.contains(&coord)
    }

    /// Returns the downstream channel cell of `coord`, if any.
    pub fn downstream_of(&self, coord: CellCoord) -> Option<CellCoord> {
        self.channel_edges.get(&coord).copied()
    }

    /// Returns the flow accumulation of an analyzed coordinate.
    pub fn accumulation_at(&self, coord: CellCoord) -> Option<u64> {
        self.accumulation.get(&coord).copied()
    }

    /// Units the extraction consumed.
    pub const fn requirement(&self) -> WatershedRequirement {
        self.requirement
    }

    /// Number of analyzed coordinates, whether they are river cells or not.
    pub fn analyzed_cells(&self) -> usize {
        self.accumulation.len()
    }
}

/// Failure while extracting a river network.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RiverNetworkError {
    /// The watershed budget rejected the phase.
    Budget(WatershedBudgetExceeded),
    /// The underlying D8 analysis could not complete.
    Analysis(HydrologyAnalysisError),
    /// A count did not fit the budget integer domain.
    CountOverflow,
}

impl From<WatershedBudgetExceeded> for RiverNetworkError {
    fn from(error: WatershedBudgetExceeded) -> Self {
        Self::Budget(error)
    }
}
