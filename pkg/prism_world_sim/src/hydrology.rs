use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::climate::{apply_coefficient, ClimateField};
use crate::cryosphere::{drain_coefficient, settle_ratio_with_ice, IceConfig};
use crate::disturbance::DisturbanceField;
use crate::ecology::EcologyField;
use crate::sim::BudgetLedger;
use crate::types::{CellCoord, DirtyRegions, Region};
use crate::voxel::VoxelDelta;
use crate::weather::WeatherField;

const D8_OFFSETS: [(HydrologyDirection, i32, i32); 8] = [
    (HydrologyDirection::North, 0, -1),
    (HydrologyDirection::NorthEast, 1, -1),
    (HydrologyDirection::East, 1, 0),
    (HydrologyDirection::SouthEast, 1, 1),
    (HydrologyDirection::South, 0, 1),
    (HydrologyDirection::SouthWest, -1, 1),
    (HydrologyDirection::West, -1, 0),
    (HydrologyDirection::NorthWest, -1, -1),
];

/// Stable D8 direction from one cell to its selected downstream cell.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HydrologyDirection {
    /// Negative Z direction.
    North,
    /// Positive X, negative Z direction.
    NorthEast,
    /// Positive X direction.
    East,
    /// Positive X, positive Z direction.
    SouthEast,
    /// Positive Z direction.
    South,
    /// Negative X, positive Z direction.
    SouthWest,
    /// Negative X direction.
    West,
    /// Negative X, negative Z direction.
    NorthWest,
    /// No strictly lower in-region neighbor exists.
    Sink,
}

/// Fixed limits for one D8 hydrology analysis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HydrologyAnalysisBudget {
    /// Maximum number of cells included in the analysis.
    pub max_cells: u64,
    /// Maximum number of neighbor probes. Every analyzed cell consumes eight.
    pub max_neighbor_probes: u64,
}

impl HydrologyAnalysisBudget {
    /// Creates an analysis budget.
    pub const fn new(max_cells: u64, max_neighbor_probes: u64) -> Self {
        Self {
            max_cells,
            max_neighbor_probes,
        }
    }
}

/// Failure returned when a D8 analysis cannot be completed within its bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HydrologyAnalysisError {
    /// The selected region contains more cells than the caller allows.
    CellBudgetExceeded {
        /// Number of cells requested.
        required: u64,
        /// Configured cell limit.
        limit: u64,
    },
    /// Eight neighbor probes per cell exceed the caller's limit.
    NeighborProbeBudgetExceeded {
        /// Number of probes required.
        required: u64,
        /// Configured probe limit.
        limit: u64,
    },
    /// A checked count conversion or multiplication overflowed.
    CountOverflow,
    /// A flow accumulation could not be represented by `u64`.
    AccumulationOverflow {
        /// Cell whose accumulation overflowed.
        coord: CellCoord,
    },
}

/// Deterministic D8 analysis result for one sparse hydrology field region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HydrologyAnalysis {
    cells: Vec<HydrologyAnalysisCell>,
    river_threshold: u64,
}

impl HydrologyAnalysis {
    /// Returns cells in canonical [`CellCoord`] order.
    pub fn cells(&self) -> &[HydrologyAnalysisCell] {
        &self.cells
    }

    /// Returns one analyzed cell by coordinate.
    pub fn get(&self, coord: CellCoord) -> Option<HydrologyAnalysisCell> {
        self.cells
            .binary_search_by_key(&coord, |cell| cell.coord)
            .ok()
            .map(|index| self.cells[index])
    }

    /// Returns coordinates whose accumulation reaches the configured threshold.
    pub fn river_cells(&self) -> Vec<CellCoord> {
        self.cells
            .iter()
            .filter(|cell| cell.is_river)
            .map(|cell| cell.coord)
            .collect()
    }

    /// Returns stable directed edges whose source and destination are river cells.
    pub fn river_segments(&self) -> Vec<HydrologyRiverSegment> {
        self.cells
            .iter()
            .filter_map(|cell| {
                if !cell.is_river {
                    return None;
                }
                let destination = cell.downstream?;
                let downstream = self.get(destination)?;
                downstream.is_river.then_some(HydrologyRiverSegment {
                    from: cell.coord,
                    to: destination,
                    accumulation: cell.accumulation,
                })
            })
            .collect()
    }

    /// Returns the accumulation threshold used to classify river cells.
    pub const fn river_threshold(&self) -> u64 {
        self.river_threshold
    }
}

/// One analyzed cell with D8 routing and basin metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HydrologyAnalysisCell {
    /// Coordinate of this cell.
    pub coord: CellCoord,
    /// Terrain elevation copied from the source field.
    pub elevation: i32,
    /// Selected D8 route, or [`HydrologyDirection::Sink`].
    pub direction: HydrologyDirection,
    /// Selected downstream coordinate, if any.
    pub downstream: Option<CellCoord>,
    /// Number of analyzed cells draining through this cell, including itself.
    pub accumulation: u64,
    /// Terminal sink coordinate for this cell's basin.
    pub basin: CellCoord,
    /// Whether `accumulation >= river_threshold`.
    pub is_river: bool,
}

/// One directed edge in the thresholded D8 river network.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HydrologyRiverSegment {
    /// Upstream river cell.
    pub from: CellCoord,
    /// Downstream river cell.
    pub to: CellCoord,
    /// Upstream accumulation at `from`.
    pub accumulation: u64,
}

/// Discrete hydrology state at one cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HydrologyCell {
    /// Integer terrain elevation used for downhill routing.
    pub elevation: i32,
    /// Water volume in fixed integer units.
    pub water: u32,
    /// Frozen water volume in the same units as [`HydrologyCell::water`].
    ///
    /// The phase identity `total = water + ice` holds for every cell: freezing
    /// moves a volume from the liquid side to the frozen side and thawing moves
    /// it back, so neither direction creates or destroys water. A cell whose
    /// ice is zero is exactly the pre-phase cell.
    pub ice: u32,
    /// Maximum water volume retained by this cell.
    pub capacity: u32,
    /// Permeability in the range 0..=65535.
    pub permeability: u16,
}

impl HydrologyCell {
    /// Creates a hydrology cell.
    pub const fn new(elevation: i32, water: u32, capacity: u32, permeability: u16) -> Self {
        Self {
            elevation,
            water,
            ice: 0,
            capacity,
            permeability,
        }
    }

    /// Creates a hydrology cell that already holds the given ice volume.
    pub const fn with_ice(mut self, ice: u32) -> Self {
        self.ice = ice;
        self
    }

    /// Total stored water, `liquid + ice`.
    pub const fn total_water(self) -> u32 {
        self.water.saturating_add(self.ice)
    }
}

/// A stable downhill water transfer emitted by a hydrology step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FlowDelta {
    /// Source coordinate.
    pub from: CellCoord,
    /// Destination coordinate.
    pub to: CellCoord,
    /// Transferred water volume.
    pub amount: u32,
}

/// Fixed-point parameters for the erosion, transport, and runoff coupling.
///
/// Every field is an integer so that the whole coupling chain stays
/// deterministic and free of floating-point rounding. Fractions use the
/// `0..=65535` fixed-point window shared with permeability and fertility.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SedimentConfig {
    /// Maximum fraction of the available water that vegetation cover may retain
    /// at a source cell instead of routing it downslope, in `0..=65535`.
    ///
    /// A value of zero disables the vegetation-to-runoff feedback.
    pub retention_ratio: u16,
    /// Fraction of the carried load that settles at every hop, in `0..=65535`.
    pub settle_ratio: u16,
    /// Maximum number of downhill hops one eroded parcel may travel per tick.
    ///
    /// A parcel that still has a downstream edge after this many hops settles at
    /// the cell it reached, which bounds transport work per tick.
    pub max_hops: u32,
    /// Fertility points added per deposited mass unit and removed per eroded unit.
    pub nutrient_per_mass: u16,
}

impl SedimentConfig {
    /// Creates transport parameters, rejecting a zero settle fraction or hop limit.
    pub const fn new(
        retention_ratio: u16,
        settle_ratio: u16,
        max_hops: u32,
        nutrient_per_mass: u16,
    ) -> Option<Self> {
        if settle_ratio == 0 || max_hops == 0 {
            None
        } else {
            Some(Self {
                retention_ratio,
                settle_ratio,
                max_hops,
                nutrient_per_mass,
            })
        }
    }
}

impl Default for SedimentConfig {
    fn default() -> Self {
        Self {
            retention_ratio: 32_768,
            settle_ratio: 16_384,
            max_hops: 4,
            nutrient_per_mass: 1,
        }
    }
}

/// Aggregated deposition of eroded material at one receiving cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SedimentDeposit {
    /// Receiving cell.
    pub coord: CellCoord,
    /// Deposited mass in the same integer units as [`crate::VoxelCell::mass`].
    pub mass: u32,
    /// Fertility points this deposition adds to the receiving cell.
    pub nutrient: u32,
}

/// Aggregated material that left the modeled surface at a terminal sink.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SedimentExport {
    /// Terminal sink where the material left the model.
    pub coord: CellCoord,
    /// Exported mass in voxel mass units.
    pub mass: u32,
}

/// Aggregated fertility adjustment for one cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NutrientDelta {
    /// Adjusted cell.
    pub coord: CellCoord,
    /// Fertility points removed by erosion at this cell.
    pub removed: u32,
    /// Fertility points added by deposition at this cell.
    pub added: u32,
}

/// Deterministic result of one water-borne transport phase.
///
/// The record is a pure function of the flow and voxel records emitted earlier
/// in the same tick plus the [`SedimentConfig`], so replay can reproduce it
/// without the sender's tick budget. Totals are wide integers because many
/// cells contribute to one tick.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SedimentTransport {
    /// Mass released by erosion during the tick.
    pub eroded_mass: u64,
    /// Mass that settled inside the modeled surface.
    pub deposited_mass: u64,
    /// Mass that left the modeled surface at terminal sinks.
    pub exported_mass: u64,
    /// Mass that crossed at least one downhill edge, i.e. the phase inflow.
    pub routed_mass: u64,
    /// Downhill edges traversed in total, a deterministic work measure.
    pub hops: u32,
    /// Surface water retained at source cells by vegetation cover.
    pub retained_water: u64,
    /// Admission units the phase needs to run atomically.
    pub required_units: u32,
    /// Per-cell deposition totals in canonical coordinate order.
    pub deposits: Vec<SedimentDeposit>,
    /// Per-cell export totals in canonical coordinate order.
    pub exports: Vec<SedimentExport>,
    /// Per-cell fertility adjustments in canonical coordinate order.
    pub nutrients: Vec<NutrientDelta>,
}

/// Returns the water a source cell retains instead of routing it downslope.
///
/// The reduction is the documented integer form of the vegetation-to-runoff
/// feedback:
///
/// ```text
/// covered  = available * cover / 65535
/// retained = covered   * ratio / 65535
/// ```
///
/// Both divisions floor, so the result is monotone non-decreasing in `cover`
/// and never exceeds `available`. Retained water stays in the source cell, so
/// total water is unchanged and only the routed amount shrinks.
pub const fn retained_water(available: u32, cover: u16, ratio: u16) -> u32 {
    let covered = available as u64 * cover as u64 / 65_535;
    (covered * ratio as u64 / 65_535) as u32
}

/// Borrowed coupling inputs that routing reads and writes for one tick.
///
/// Routing needs the ecological state to derive the cover of a source cell and
/// the transport parameters that scale the retained water, so both travel with
/// the accumulator that reports the retained total back to the caller.
pub(crate) struct RouteCoupling<'a> {
    /// Ecological field read for the cover of a routed source cell.
    pub ecology: &'a EcologyField,
    /// Transport parameters, or `None` when the coupling is disabled.
    pub config: Option<SedimentConfig>,
    /// Climate sample of this tick, or `None` when the climate is disabled.
    ///
    /// Routing reads only the runoff coefficient of the source cell, which the
    /// sampling derived from the coordinate, the tick and the configuration. It
    /// never reads the ecological state of this tick, so the runoff term stays
    /// feed-forward and the one-tick cover delay remains the only feedback.
    pub climate: Option<&'a ClimateField>,
    /// Weather sample of this tick, or `None` when the event layer is disabled.
    ///
    /// Routing reads only the runoff multiplier of the source cell. The
    /// multiplier is derived before the tick is published, so it cannot depend
    /// on the water this same tick routes, and an event-free sample is the
    /// identity multiplier, which leaves the routed amount untouched.
    pub weather: Option<&'a WeatherField>,
    /// Disturbance sample of this tick, or `None` when the layer is disabled.
    ///
    /// Routing reads only the runoff multiplier of the source cell. A burn scar
    /// removes the litter layer and the root mat that keep water on the slope,
    /// so the multiplier is greater than one; the multiplier is sampled before
    /// the tick routes, and a sample without a scar is the identity multiplier,
    /// which leaves the routed amount untouched.
    pub disturbance: Option<&'a DisturbanceField>,
    /// Water-phase parameters, or `None` when the phase layer is disabled.
    ///
    /// Routing reads only the drainage coefficient of the source cell, which is
    /// derived from the ice that cell held at the *start* of the tick. The
    /// freeze phase itself runs after transmission, so the phase-to-flow
    /// feedback is delayed by exactly one tick and cannot close inside the tick
    /// that uses it. An ice-free cell yields the identity coefficient, which
    /// leaves the routed amount untouched.
    pub ice: Option<IceConfig>,
    /// Routing coefficient of the ponded lake cells, or `None` when the lake
    /// layer is disabled.
    ///
    /// A lake cell holds standing water, so only the configured discharge share
    /// of the available water leaves it downhill and the rest stays ponded until
    /// the basin overflows. The coefficient is a pure function of the lakes
    /// extracted from the state at the start of the tick, so it is feed-forward
    /// and cannot depend on the water this same tick routes.
    ///
    /// The map is applied exactly like every other coupling coefficient
    /// ([`apply_coefficient`]), so an entry of
    /// [`crate::NEUTRAL_COEFFICIENT`](crate::climate::NEUTRAL_COEFFICIENT) is the
    /// exact identity and a missing entry leaves the cell untouched. A world
    /// without the layer therefore routes bit-identically to the pre-layer
    /// baseline.
    pub lake: Option<&'a BTreeMap<CellCoord, u16>>,
    /// Running total of the water retained by vegetation in this tick.
    pub retained_water: &'a mut u64,
}

/// Channel substitution applied to one transport phase.
///
/// Transport settles `carry * ratio / 65535` at every receiving cell. A channel
/// cell substitutes [`ChannelSettle::settle_ratio`] for the open-surface ratio
/// of the [`SedimentConfig`], which models the lower carrying capacity of a
/// confined reach: material that enters a river is trapped sooner than material
/// crossing an open slope, so the same eroded mass reaches fewer downstream
/// cells and deposits closer to where it was released.
///
/// The membership set comes from
/// [`RiverNetwork::cells`](crate::RiverNetwork::cells) and is extracted from the
/// previous tick's end state, so the substitution cannot open a feedback edge
/// inside the tick that uses it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChannelSettle<'a> {
    /// River cells whose deposition uses `settle_ratio`.
    pub cells: &'a BTreeSet<CellCoord>,
    /// In-channel settle ratio in `0..=65535`.
    pub settle_ratio: u16,
}

/// Ice-cover substitution applied to one transport phase.
///
/// Transport settles a fraction of the carried load at every receiving cell.
/// Ice locks the surface of a cell, which lowers its carrying capacity, so the
/// settling fraction of an iced receiving cell is raised by an integer share of
/// [`IceConfig::settle_gain`] proportional to its ice coverage. The substitution
/// reads the ice the cell held at the start of the tick, so the phase-to-deposit
/// feedback is delayed by exactly one tick.
///
/// A cell without ice, or a field without any ice at all, keeps the ratio it
/// would have used without the layer: the empty case is the exact identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IceSettle<'a> {
    /// Ice coverage of every receiving cell, in `0..=65535`.
    ///
    /// The caller samples the coverage from the water and ice volumes the tick
    /// routed with, so a replay validating the same records samples the same
    /// shares from its own reconstructed water instead of re-deriving them from
    /// a field that moved on. A coordinate absent from the map is ice-free.
    pub coverage: &'a BTreeMap<CellCoord, u16>,
    /// Fraction of the substitution gain one fully covered cell applies.
    pub gain: u16,
}

/// Plans one water-borne transport phase without mutating any field.
///
/// The walk uses only the records emitted earlier in the tick: the flow records
/// define the downhill edge set and the voxel records define the mass released
/// at each eroded cell. Because the plan never reads the tick budget, a receiver
/// that replays the same records always derives the same plan.
///
/// Rounding and conservation rules:
///
/// * A parcel settles `carry * settle_ratio / 65535` (floor) at every hop and
///   keeps `carry - settled`, so the split is exact in the integer domain.
/// * A parcel that reaches a cell without a downhill edge leaves the modeled
///   surface and is reported as an export.
/// * A parcel still travelling after `max_hops` hops settles at the cell it
///   reached, which bounds transport work per tick.
///
/// Consequently `eroded_mass == deposited_mass + exported_mass` and, per cell,
/// `eroded + inflow == deposited + outflow`, because every carried amount is
/// split into exactly one settlement plus one remainder.
///
/// This form uses the open-surface settle ratio everywhere. Use
/// [`plan_transport_with_channel`] to trap material faster inside a river
/// network.
pub fn plan_transport(
    flow_deltas: &[FlowDelta],
    voxel_deltas: &[VoxelDelta],
    config: SedimentConfig,
) -> SedimentTransport {
    plan_transport_with_channel(flow_deltas, voxel_deltas, config, None)
}

/// Plans one transport phase with an optional in-channel deposition ratio.
///
/// The rules are those of [`plan_transport`], with one substitution: when the
/// receiving cell of a hop belongs to `channel`, the hop settles
/// `carry * channel.settle_ratio / 65535` instead of the open-surface ratio.
/// The split stays exact, so the conservation identity of [`plan_transport`]
/// still holds for every choice of ratios.
pub fn plan_transport_with_channel(
    flow_deltas: &[FlowDelta],
    voxel_deltas: &[VoxelDelta],
    config: SedimentConfig,
    channel: Option<ChannelSettle<'_>>,
) -> SedimentTransport {
    plan_transport_with_covers(flow_deltas, voxel_deltas, config, channel, None)
}

/// Plans one transport phase with an optional in-channel ratio and ice cover.
///
/// The rules are those of [`plan_transport_with_channel`], with one further
/// substitution: the receiving cell of a hop raises its settle ratio by the
/// integer share of [`IceConfig::settle_gain`] its ice coverage admits. Both
/// substitutions are pure functions of the start-of-tick state, so replay
/// derives the same plan from the same records and the same stored ice.
pub fn plan_transport_with_covers(
    flow_deltas: &[FlowDelta],
    voxel_deltas: &[VoxelDelta],
    config: SedimentConfig,
    channel: Option<ChannelSettle<'_>>,
    ice: Option<IceSettle<'_>>,
) -> SedimentTransport {
    let mut edges = BTreeMap::<CellCoord, CellCoord>::new();
    for flow in flow_deltas {
        edges.insert(flow.from, flow.to);
    }

    let mut deposits = BTreeMap::<CellCoord, u64>::new();
    let mut exports = BTreeMap::<CellCoord, u64>::new();
    let mut washed = BTreeMap::<CellCoord, u64>::new();
    let mut eroded_mass = 0u64;
    let mut deposited_mass = 0u64;
    let mut exported_mass = 0u64;
    let mut routed_mass = 0u64;
    let mut hops = 0u32;
    let mut work = 0u32;

    for voxel in voxel_deltas {
        let mut carried = u64::from(voxel.removed_mass);
        if carried == 0 {
            continue;
        }
        work = work.saturating_add(1);
        eroded_mass = eroded_mass.saturating_add(carried);
        *washed.entry(voxel.coord).or_insert(0) += carried;
        let mut current = voxel.coord;
        let mut travelled = 0u32;
        loop {
            let Some(destination) = edges.get(&current).copied() else {
                *exports.entry(current).or_insert(0) += carried;
                exported_mass = exported_mass.saturating_add(carried);
                break;
            };
            if travelled >= config.max_hops {
                *deposits.entry(current).or_insert(0) += carried;
                deposited_mass = deposited_mass.saturating_add(carried);
                break;
            }
            let settle_ratio = match channel {
                Some(channel) if channel.cells.contains(&destination) => channel.settle_ratio,
                _ => config.settle_ratio,
            };
            let settle_ratio = match ice {
                Some(ice) => settle_ratio_with_ice(
                    settle_ratio,
                    ice.coverage.get(&destination).copied().unwrap_or(0),
                    ice.gain,
                ),
                None => settle_ratio,
            };
            let settled = carried * u64::from(settle_ratio) / 65_535;
            if settled > 0 {
                *deposits.entry(destination).or_insert(0) += settled;
                deposited_mass = deposited_mass.saturating_add(settled);
            }
            carried -= settled;
            hops = hops.saturating_add(1);
            travelled = travelled.saturating_add(1);
            work = work.saturating_add(1);
            if carried == 0 {
                break;
            }
            routed_mass = routed_mass.saturating_add(carried);
            current = destination;
        }
    }

    let mut nutrients = BTreeMap::<CellCoord, (u32, u32)>::new();
    let per_mass = u64::from(config.nutrient_per_mass);
    for (coord, mass) in &washed {
        let removed = saturate_u32(mass.saturating_mul(per_mass));
        nutrients.entry(*coord).or_insert((0, 0)).0 = removed;
    }
    for (coord, mass) in &deposits {
        let added = saturate_u32(mass.saturating_mul(per_mass));
        nutrients.entry(*coord).or_insert((0, 0)).1 = added;
    }

    let deposits: Vec<SedimentDeposit> = deposits
        .into_iter()
        .filter(|(_, mass)| *mass > 0)
        .map(|(coord, mass)| SedimentDeposit {
            coord,
            mass: saturate_u32(mass),
            nutrient: saturate_u32(mass.saturating_mul(per_mass)),
        })
        .collect();
    let exports: Vec<SedimentExport> = exports
        .into_iter()
        .filter(|(_, mass)| *mass > 0)
        .map(|(coord, mass)| SedimentExport {
            coord,
            mass: saturate_u32(mass),
        })
        .collect();
    let nutrients: Vec<NutrientDelta> = nutrients
        .into_iter()
        .filter(|(_, (removed, added))| *removed > 0 || *added > 0)
        .map(|(coord, (removed, added))| NutrientDelta {
            coord,
            removed,
            added,
        })
        .collect();

    let records = deposits.len() as u32 + exports.len() as u32 + nutrients.len() as u32;
    SedimentTransport {
        eroded_mass,
        deposited_mass,
        exported_mass,
        routed_mass,
        hops,
        retained_water: 0,
        required_units: work.saturating_add(records),
        deposits,
        exports,
        nutrients,
    }
}

fn saturate_u32(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Sparse discrete hydrology state.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HydrologyField {
    cells: BTreeMap<CellCoord, HydrologyCell>,
}

impl HydrologyField {
    /// Creates an empty hydrology field.
    pub const fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
        }
    }

    /// Inserts or replaces a hydrology cell.
    pub fn set(&mut self, coord: CellCoord, cell: HydrologyCell) {
        self.cells.insert(coord, cell);
    }

    /// Returns a hydrology cell by coordinate.
    pub fn get(&self, coord: CellCoord) -> Option<HydrologyCell> {
        self.cells.get(&coord).copied()
    }

    /// Returns water at a coordinate, or zero when the cell is absent.
    pub fn water_at(&self, coord: CellCoord) -> u32 {
        self.cells.get(&coord).map_or(0, |cell| cell.water)
    }

    /// Returns all coordinates in stable map order, optionally clipped to a region.
    pub fn coordinates(&self, region: Option<Region>) -> Vec<CellCoord> {
        self.cells
            .keys()
            .copied()
            .filter(|coord| region.is_none_or(|bounds| bounds.contains(*coord)))
            .collect()
    }

    /// Computes deterministic D8 routing, flow accumulation, basins, and rivers.
    ///
    /// Routing is evaluated only in the X/Z plane and never crosses a Y layer.
    /// A candidate must be strictly lower than its source; equal-height
    /// candidates are therefore never part of a route. When multiple lower
    /// candidates have the same elevation, the canonical [`CellCoord`] order
    /// selects the destination. The optional region constrains both analyzed
    /// sources and downstream candidates.
    ///
    /// The analysis is read-only. It consumes a fixed eight neighbor probes per
    /// selected cell, sorts only bounded coordinate lists, and reports checked
    /// arithmetic failures instead of returning partial output.
    pub fn analyze_d8(
        &self,
        region: Option<Region>,
        river_threshold: u64,
        budget: HydrologyAnalysisBudget,
    ) -> Result<HydrologyAnalysis, HydrologyAnalysisError> {
        let coordinates = self.coordinates(region);
        let cell_count =
            u64::try_from(coordinates.len()).map_err(|_| HydrologyAnalysisError::CountOverflow)?;
        if cell_count > budget.max_cells {
            return Err(HydrologyAnalysisError::CellBudgetExceeded {
                required: cell_count,
                limit: budget.max_cells,
            });
        }
        let probe_count = cell_count
            .checked_mul(D8_OFFSETS.len() as u64)
            .ok_or(HydrologyAnalysisError::CountOverflow)?;
        if probe_count > budget.max_neighbor_probes {
            return Err(HydrologyAnalysisError::NeighborProbeBudgetExceeded {
                required: probe_count,
                limit: budget.max_neighbor_probes,
            });
        }

        let mut routes = BTreeMap::<CellCoord, Option<(HydrologyDirection, CellCoord)>>::new();
        for source in coordinates.iter().copied() {
            let source_elevation = self
                .cells
                .get(&source)
                .map(|cell| cell.elevation)
                .expect("coordinates are sourced from the hydrology map");
            let mut selected = None;
            for (direction, dx, dz) in D8_OFFSETS {
                let Some(x) = source.x.checked_add(dx) else {
                    continue;
                };
                let Some(z) = source.z.checked_add(dz) else {
                    continue;
                };
                let candidate = CellCoord::new(x, source.y, z);
                if !region.is_none_or(|bounds| bounds.contains(candidate)) {
                    continue;
                }
                let Some(candidate_cell) = self.cells.get(&candidate) else {
                    continue;
                };
                if candidate_cell.elevation >= source_elevation {
                    continue;
                }
                let candidate_key = (candidate_cell.elevation, candidate);
                let replace = selected.is_none_or(|(_, current)| {
                    let current_cell = self
                        .cells
                        .get(&current)
                        .expect("selected route is sourced from the hydrology map");
                    candidate_key < (current_cell.elevation, current)
                });
                if replace {
                    selected = Some((direction, candidate));
                }
            }
            routes.insert(source, selected);
        }

        let mut descending = coordinates.clone();
        descending.sort_by(|left, right| {
            let left_elevation = self
                .cells
                .get(left)
                .expect("coordinates are sourced from the hydrology map")
                .elevation;
            let right_elevation = self
                .cells
                .get(right)
                .expect("coordinates are sourced from the hydrology map")
                .elevation;
            right_elevation
                .cmp(&left_elevation)
                .then_with(|| left.cmp(right))
        });

        let mut accumulations = BTreeMap::<CellCoord, u64>::new();
        for source in descending {
            let accumulation = accumulations
                .get(&source)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(HydrologyAnalysisError::AccumulationOverflow { coord: source })?;
            accumulations.insert(source, accumulation);
            if let Some((_, destination)) = routes.get(&source).copied().flatten() {
                let destination_accumulation = accumulations
                    .get(&destination)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(accumulation)
                    .ok_or(HydrologyAnalysisError::AccumulationOverflow { coord: destination })?;
                accumulations.insert(destination, destination_accumulation);
            }
        }

        let mut ascending = coordinates.clone();
        ascending.sort_by(|left, right| {
            let left_elevation = self
                .cells
                .get(left)
                .expect("coordinates are sourced from the hydrology map")
                .elevation;
            let right_elevation = self
                .cells
                .get(right)
                .expect("coordinates are sourced from the hydrology map")
                .elevation;
            left_elevation
                .cmp(&right_elevation)
                .then_with(|| left.cmp(right))
        });

        let mut basins = BTreeMap::<CellCoord, CellCoord>::new();
        for source in ascending {
            let basin = routes
                .get(&source)
                .copied()
                .flatten()
                .map(|(_, destination)| {
                    basins
                        .get(&destination)
                        .copied()
                        .expect("strictly lower destinations sort before their sources")
                })
                .unwrap_or(source);
            basins.insert(source, basin);
        }

        let mut cells = Vec::with_capacity(coordinates.len());
        for coord in coordinates {
            let (direction, downstream) = routes.get(&coord).copied().flatten().map_or(
                (HydrologyDirection::Sink, None),
                |(direction, destination)| (direction, Some(destination)),
            );
            let accumulation = accumulations
                .get(&coord)
                .copied()
                .expect("every analyzed coordinate has an accumulation");
            cells.push(HydrologyAnalysisCell {
                coord,
                elevation: self
                    .cells
                    .get(&coord)
                    .expect("coordinates are sourced from the hydrology map")
                    .elevation,
                direction,
                downstream,
                accumulation,
                basin: basins
                    .get(&coord)
                    .copied()
                    .expect("every analyzed coordinate has a basin"),
                is_river: accumulation >= river_threshold,
            });
        }

        Ok(HydrologyAnalysis {
            cells,
            river_threshold,
        })
    }

    pub(crate) fn route(
        &mut self,
        coupling: RouteCoupling<'_>,
        region: Option<Region>,
        budget: &mut BudgetLedger,
        dirty: &mut DirtyRegions,
        output: &mut Vec<FlowDelta>,
    ) {
        let coordinates = self.coordinates(region);
        let original_water: BTreeMap<CellCoord, u32> = self
            .cells
            .iter()
            .map(|(coord, cell)| (*coord, cell.water))
            .collect();
        let mut outgoing = BTreeMap::<CellCoord, u32>::new();
        let mut incoming = BTreeMap::<CellCoord, u32>::new();

        for source in coordinates {
            let Some(source_cell) = self.cells.get(&source).copied() else {
                continue;
            };
            let Some(source_water) = original_water.get(&source).copied() else {
                continue;
            };
            let Some((destination, destination_cell)) = source
                .horizontal_neighbors()
                .into_iter()
                .filter_map(|candidate| {
                    self.cells
                        .get(&candidate)
                        .copied()
                        .map(|cell| (candidate, cell))
                })
                .filter(|(_, cell)| cell.elevation < source_cell.elevation)
                .min_by_key(|(candidate, cell)| (cell.elevation, *candidate))
            else {
                if budget.can_take(1, 0) {
                    budget.take(1, 0);
                }
                continue;
            };

            let available =
                source_water.saturating_sub(outgoing.get(&source).copied().unwrap_or(0));
            let retained = match coupling.config {
                Some(config) => retained_water(
                    available,
                    coupling.ecology.cover_at(source),
                    config.retention_ratio,
                ),
                None => 0,
            };
            if retained > 0 {
                *coupling.retained_water =
                    coupling.retained_water.saturating_add(u64::from(retained));
            }
            let available = available.saturating_sub(retained);
            let available = match coupling.climate {
                Some(field) => apply_coefficient(available, field.coefficients(source).runoff),
                None => available,
            };
            // The event layer scales the climate-driven runoff; an event-free
            // sample is the identity multiplier and returns the value itself.
            let available = match coupling.weather {
                Some(field) => field.runoff_at(source).apply(available),
                None => available,
            };
            // A burn scar multiplies the runoff once more: bare, water-repellent
            // ground sheds more of the same rainfall than an intact canopy. The
            // multiplier is sampled before the tick routes and is the identity
            // outside the scar, so an undisturbed cell is bit-identical.
            let available = match coupling.disturbance {
                Some(field) => field.runoff_at(source).apply(available),
                None => available,
            };
            // Water standing in a ponded basin is not free to run off: the lake
            // layer scales the available water of a lake cell by the configured
            // discharge share, so the rest stays ponded until the basin spills.
            // The coefficient is sampled from the lakes extracted at the start
            // of the tick, and a cell outside every lake keeps the amount
            // untouched, so a world without the layer routes bit-identically to
            // the pre-layer baseline.
            let available = match coupling.lake.and_then(|map| map.get(&source).copied()) {
                Some(coefficient) => apply_coefficient(available, coefficient),
                None => available,
            };
            let downhill = u32::try_from(
                i64::from(source_cell.elevation) - i64::from(destination_cell.elevation),
            )
            .unwrap_or(u32::MAX);
            let quarter = available.saturating_add(3) / 4;
            let permeability = u32::from(source_cell.permeability);
            let slope_limit = downhill.saturating_add(1).saturating_add(permeability / 16);
            let free_space = destination_cell
                .capacity
                .saturating_sub(destination_cell.water)
                .saturating_sub(incoming.get(&destination).copied().unwrap_or(0));
            let amount = available.min(quarter).min(slope_limit).min(free_space);
            // Ice locks the surface, so the routed share shrinks by an integer
            // coefficient derived from the ice this cell held at the start of
            // the tick. An ice-free cell yields the identity coefficient and
            // the routed amount is returned untouched.
            let amount = match coupling.ice {
                Some(config) => apply_coefficient(
                    amount,
                    drain_coefficient(source_cell.water, source_cell.ice, config.lock_gain),
                ),
                None => amount,
            };
            if amount == 0 {
                if budget.can_take(1, 0) {
                    budget.take(1, 0);
                }
                continue;
            }
            let dirty_region = Region::covering(source, destination);
            if !budget.can_take(1, 1) || !dirty.try_insert(dirty_region) {
                continue;
            }
            budget.take(1, 1);
            outgoing.insert(source, outgoing.get(&source).copied().unwrap_or(0) + amount);
            incoming.insert(
                destination,
                incoming.get(&destination).copied().unwrap_or(0) + amount,
            );
            if let Some(cell) = self.cells.get_mut(&source) {
                cell.water = cell.water.saturating_sub(amount);
            }
            if let Some(cell) = self.cells.get_mut(&destination) {
                cell.water = cell.water.saturating_add(amount).min(cell.capacity);
            }
            output.push(FlowDelta {
                from: source,
                to: destination,
                amount,
            });
        }
    }

    pub(crate) fn cells_mut(&mut self) -> &mut BTreeMap<CellCoord, HydrologyCell> {
        &mut self.cells
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(cells: u64) -> HydrologyAnalysisBudget {
        HydrologyAnalysisBudget::new(cells, cells * 8)
    }

    #[test]
    fn d8_chain_accumulates_and_classifies_rivers() {
        let mut field = HydrologyField::new();
        let first = CellCoord::new(0, 0, 0);
        let second = CellCoord::new(1, 0, 0);
        let third = CellCoord::new(2, 0, 0);
        field.set(first, HydrologyCell::new(3, 0, 1, 0));
        field.set(second, HydrologyCell::new(2, 0, 1, 0));
        field.set(third, HydrologyCell::new(1, 0, 1, 0));

        let analysis = field.analyze_d8(None, 2, budget(3)).unwrap();

        assert_eq!(analysis.cells().len(), 3);
        assert_eq!(analysis.get(first).unwrap().accumulation, 1);
        assert_eq!(analysis.get(second).unwrap().accumulation, 2);
        assert_eq!(analysis.get(third).unwrap().accumulation, 3);
        assert_eq!(analysis.get(first).unwrap().basin, third);
        assert_eq!(analysis.get(second).unwrap().basin, third);
        assert_eq!(
            analysis.get(third).unwrap().direction,
            HydrologyDirection::Sink
        );
        assert_eq!(analysis.river_cells(), alloc::vec![second, third]);
        assert_eq!(
            analysis.river_segments(),
            alloc::vec![HydrologyRiverSegment {
                from: second,
                to: third,
                accumulation: 2,
            }]
        );
    }

    #[test]
    fn d8_selects_diagonal_and_stable_equal_height_tie_break() {
        let mut diagonal = HydrologyField::new();
        let source = CellCoord::new(0, 0, 0);
        let destination = CellCoord::new(1, 0, 1);
        diagonal.set(source, HydrologyCell::new(2, 0, 1, 0));
        diagonal.set(destination, HydrologyCell::new(1, 0, 1, 0));
        let diagonal_analysis = diagonal.analyze_d8(None, 1, budget(2)).unwrap();
        let diagonal_cell = diagonal_analysis.get(source).unwrap();
        assert_eq!(diagonal_cell.direction, HydrologyDirection::SouthEast);
        assert_eq!(diagonal_cell.downstream, Some(destination));

        let mut tied = HydrologyField::new();
        let west = CellCoord::new(-1, 0, 0);
        let east = CellCoord::new(1, 0, 0);
        tied.set(source, HydrologyCell::new(2, 0, 1, 0));
        tied.set(west, HydrologyCell::new(1, 0, 1, 0));
        tied.set(east, HydrologyCell::new(1, 0, 1, 0));
        let tied_analysis = tied.analyze_d8(None, 1, budget(3)).unwrap();
        let tied_cell = tied_analysis.get(source).unwrap();
        assert_eq!(tied_cell.direction, HydrologyDirection::West);
        assert_eq!(tied_cell.downstream, Some(west));
    }

    #[test]
    fn region_clips_sources_and_downstream_candidates() {
        let mut field = HydrologyField::new();
        let source = CellCoord::new(0, 0, 0);
        let outside = CellCoord::new(1, 0, 0);
        field.set(source, HydrologyCell::new(2, 0, 1, 0));
        field.set(outside, HydrologyCell::new(1, 0, 1, 0));

        let region = Region::cell(source);
        let analysis = field.analyze_d8(Some(region), 1, budget(1)).unwrap();

        assert_eq!(analysis.cells().len(), 1);
        assert_eq!(
            analysis.get(source).unwrap().direction,
            HydrologyDirection::Sink
        );
        assert_eq!(analysis.get(source).unwrap().basin, source);
    }

    #[test]
    fn budget_failure_is_explicit_and_analysis_does_not_mutate_field() {
        let mut field = HydrologyField::new();
        field.set(
            CellCoord::new(0, 0, 0),
            HydrologyCell::new(1, 7, 9, u16::MAX),
        );
        field.set(
            CellCoord::new(1, 0, 0),
            HydrologyCell::new(0, 3, 9, u16::MAX),
        );
        let before = field.clone();

        assert_eq!(
            field.analyze_d8(None, 1, HydrologyAnalysisBudget::new(2, 15)),
            Err(HydrologyAnalysisError::NeighborProbeBudgetExceeded {
                required: 16,
                limit: 15,
            })
        );
        assert_eq!(field, before);
    }

    #[test]
    fn d8_neighbor_arithmetic_is_safe_at_i32_boundaries() {
        let mut field = HydrologyField::new();
        let minimum = CellCoord::new(i32::MIN, 0, 0);
        let maximum = CellCoord::new(i32::MAX, 0, 0);
        field.set(minimum, HydrologyCell::new(0, 0, 1, 0));
        field.set(maximum, HydrologyCell::new(0, 0, 1, 0));

        let analysis = field.analyze_d8(None, 1, budget(2)).unwrap();

        assert_eq!(
            analysis.get(minimum).unwrap().direction,
            HydrologyDirection::Sink
        );
        assert_eq!(
            analysis.get(maximum).unwrap().direction,
            HydrologyDirection::Sink
        );
    }
}
