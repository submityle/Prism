//! Ponded lakes: integer priority-flood spill elevations, stable lake objects
//! and the per-tick lake water ledger.
//!
//! The layer sits between the existing water routing and the erosion phase. It
//! answers three questions with integers only:
//!
//! 1. **Where can water pond?** An integer priority-flood assigns every cell its
//!    *spill elevation*: the lowest level a water body covering that cell must
//!    reach to find a path to the boundary of the domain. The result is the
//!    minimax path value `min over paths to the rim of max elevation on the
//!    path`, so it never depends on the traversal order; `spill >= elevation`
//!    holds for every cell by construction.
//! 2. **Which cells form one lake?** A wet cell is a cell whose spill elevation
//!    is strictly above its own elevation. Wet cells connected through the four
//!    horizontal neighbours form one lake, whose level is the highest spill
//!    elevation of the component and whose outlet is its lowest dry neighbour.
//! 3. **How does the level evolve?** The phase credits precipitation, removes
//!    evaporation and releases the water above the spill elevation through the
//!    outlet cell. The ledger closes every tick:
//!    `before + inflow == after + outflow + spill_out`, with `inflow` the
//!    admitted precipitation and `outflow` the evaporation.
//!
//! Every quantity is an integer: elevations are `i32` millimetres, storage is
//! `u64` cell-millimetres (one cell contributes one unit per millimetre of
//! depth), and the ratios are `u16` fixed-point shares over
//! [`crate::climate::NEUTRAL_COEFFICIENT`]. Nothing here reads a clock, a random
//! source or a hash-ordered container, so two passes over the same state are
//! bit-identical.

use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::climate::{ClimateField, NEUTRAL_COEFFICIENT};
use crate::hydrology::{FlowDelta, HydrologyField};
use crate::types::{CellCoord, Region};

/// Neighbour-push work one cell costs in the priority flood.
///
/// One cell can be pushed at most once as a seed and once per neighbour that
/// lowers its spill elevation, so the flood never exceeds this many pushes per
/// cell. The constant is the admitted work per cell of the domain.
pub const SPILL_WORK_PER_CELL: u64 = 8;

/// Bytes one lake water record occupies in the delta encoding.
///
/// The record is a coordinate, the water before the phase and the water after
/// it: `12 + 4 + 4`.
pub const LAKE_ENTRY_BYTES: usize = 20;

/// Order in which the priority flood seeds and walks its frontier.
///
/// The spill elevation of a cell is the minimax path value to the domain rim,
/// which is a property of the elevation field alone. The order therefore only
/// changes the internal visit sequence, never the result; [`SpillOrder`] exists
/// so a test can assert exactly that.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpillOrder {
    /// Seeds and neighbours in ascending coordinate order.
    #[default]
    Canonical,
    /// Seeds and neighbours in the reverse of the canonical order.
    Reversed,
}

/// Budget dimensions of the lake phase.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LakeBudgetDimension {
    /// Number of lakes the extraction produced.
    Lakes,
    /// Number of cells the flood or the ledger walked.
    Cells,
    /// Priority-flood pushes plus ledger writes.
    Work,
}

/// Units the lake phase consumes, one field per admission dimension.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LakeRequirement {
    /// Lakes the extraction produced.
    pub lakes: u64,
    /// Cells the phase walked or wrote.
    pub cells: u64,
    /// Push and write work of the phase.
    pub work: u64,
}

impl LakeRequirement {
    /// The empty requirement.
    pub const ZERO: Self = Self {
        lakes: 0,
        cells: 0,
        work: 0,
    };

    /// Creates a requirement from the three dimensions.
    pub const fn new(lakes: u64, cells: u64, work: u64) -> Self {
        Self { lakes, cells, work }
    }

    /// Sums two requirements without overflowing.
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            lakes: self.lakes.saturating_add(other.lakes),
            cells: self.cells.saturating_add(other.cells),
            work: self.work.saturating_add(other.work),
        }
    }
}

/// Explicit admission limits of the lake phase.
///
/// The phase admits its whole requirement before it writes a single cell, so a
/// rejected tick leaves the water field bit-identical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LakeBudget {
    /// Maximum number of lakes.
    pub max_lakes: u64,
    /// Maximum number of cells the phase may walk or write.
    pub max_cells: u64,
    /// Maximum push and write work.
    pub max_work: u64,
}

impl LakeBudget {
    /// Creates explicit admission limits.
    pub const fn new(max_lakes: u64, max_cells: u64, max_work: u64) -> Self {
        Self {
            max_lakes,
            max_cells,
            max_work,
        }
    }

    /// Creates limits that admit every possible phase.
    pub const fn unbounded() -> Self {
        Self {
            max_lakes: u64::MAX,
            max_cells: u64::MAX,
            max_work: u64::MAX,
        }
    }

    /// Derives the limits from the shared tick budget.
    ///
    /// Cells are bounded by the tick work allowance, lakes by the smaller of
    /// the work and the output allowance, and the flood work by the work
    /// allowance times [`SPILL_WORK_PER_CELL`].
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let work = work_units as u64;
        let records = output_records as u64;
        let records = if records < work { records } else { work };
        Self {
            max_lakes: records,
            max_cells: work,
            max_work: work.saturating_mul(SPILL_WORK_PER_CELL),
        }
    }

    /// Admits a requirement as a whole, in a fixed dimension order.
    pub fn admit(&self, requirement: LakeRequirement) -> Result<(), LakeBudgetExceeded> {
        let checks = [
            (
                LakeBudgetDimension::Lakes,
                requirement.lakes,
                self.max_lakes,
            ),
            (
                LakeBudgetDimension::Cells,
                requirement.cells,
                self.max_cells,
            ),
            (LakeBudgetDimension::Work, requirement.work, self.max_work),
        ];
        for (dimension, required, limit) in checks {
            if required > limit {
                return Err(LakeBudgetExceeded {
                    dimension,
                    required,
                    limit,
                });
            }
        }
        Ok(())
    }

    /// Allows a different number of lakes while keeping the other limits.
    pub const fn with_max_lakes(mut self, max_lakes: u64) -> Self {
        self.max_lakes = max_lakes;
        self
    }

    /// Allows a different number of cells while keeping the other limits.
    pub const fn with_max_cells(mut self, max_cells: u64) -> Self {
        self.max_cells = max_cells;
        self
    }

    /// Allows a different amount of work while keeping the other limits.
    pub const fn with_max_work(mut self, max_work: u64) -> Self {
        self.max_work = max_work;
        self
    }
}

/// One exceeded lake budget dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LakeBudgetExceeded {
    /// Dimension the requirement overran.
    pub dimension: LakeBudgetDimension,
    /// Units the requirement needs.
    pub required: u64,
    /// Units the budget admits.
    pub limit: u64,
}

/// Parameters of the lake layer.
///
/// Both ratios are fixed-point shares over [`NEUTRAL_COEFFICIENT`]. The default
/// releases half of the routed water from a lake cell and evaporates a small
/// share of the standing storage per tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LakeConfig {
    /// Share of the routed water a lake cell releases downhill, over `65535`.
    ///
    /// Routing multiplies the water available at a lake cell by this
    /// coefficient before the slope and free-space limits, so the rest stays
    /// ponded and only the basin's own spill releases it. [`NEUTRAL_COEFFICIENT`]
    /// is the exact identity, and a cell that is not part of a lake is never
    /// multiplied.
    pub discharge_ratio: u16,
    /// Share of the standing storage lost to evaporation per tick, over `65535`.
    pub evaporation_ratio: u16,
}

impl LakeConfig {
    /// Creates parameters from the two ratios.
    pub const fn new(discharge_ratio: u16, evaporation_ratio: u16) -> Self {
        Self {
            discharge_ratio,
            evaporation_ratio,
        }
    }

    /// The parameters that change nothing about routing or evaporation.
    ///
    /// The discharge coefficient is the exact identity and the evaporation
    /// ratio removes nothing, so a lake cell forwards exactly the water it would
    /// forward without the layer. Precipitation is still credited to the basin
    /// cells, because rain falls on a water surface whether or not the layer is
    /// configured; a tick that has a climate sample but no lake cell therefore
    /// still produces no record, and a tick without a climate sample is
    /// bit-identical to the world without the layer.
    pub const NEUTRAL: Self = Self {
        discharge_ratio: NEUTRAL_COEFFICIENT,
        evaporation_ratio: 0,
    };
}

impl Default for LakeConfig {
    fn default() -> Self {
        Self {
            discharge_ratio: 32_768,
            evaporation_ratio: 256,
        }
    }
}

/// Stable identifier of a lake.
///
/// The identifier is derived from the spill elevation and the canonically
/// ordered cell set, never from an address, a clock or an allocation order, so
/// the same basin always carries the same identifier.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct LakeId(u64);

impl LakeId {
    /// Returns the raw identifier value.
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Derives the identifier of a lake from its spill elevation and cells.
///
/// The cells are folded in the order they are given, which is the canonical
/// ascending coordinate order the extraction produces. The function is a plain
/// FNV-1a fold over the little-endian bytes of the elevation, the cell count and
/// every coordinate.
pub fn lake_id(spill: i32, cells: &[CellCoord]) -> LakeId {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    fn absorb(hash: &mut u64, bytes: [u8; 4]) {
        for byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(PRIME);
        }
    }
    let mut hash = OFFSET;
    absorb(&mut hash, spill.to_le_bytes());
    let count = u64::try_from(cells.len()).unwrap_or(u64::MAX);
    for byte in count.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    for coord in cells {
        absorb(&mut hash, coord.x.to_le_bytes());
        absorb(&mut hash, coord.y.to_le_bytes());
        absorb(&mut hash, coord.z.to_le_bytes());
    }
    LakeId(hash)
}

/// Spill elevation of every cell of a domain.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SpillMap {
    levels: BTreeMap<CellCoord, i32>,
}

impl SpillMap {
    /// Returns the spill elevation of a coordinate, or `None` outside the domain.
    pub fn get(&self, coord: CellCoord) -> Option<i32> {
        self.levels.get(&coord).copied()
    }

    /// Returns every coordinate in canonical ascending order.
    pub fn coordinates(&self) -> Vec<CellCoord> {
        self.levels.keys().copied().collect()
    }

    /// Returns the number of cells in the map.
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Returns whether the map is empty.
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Returns whether the coordinate ponds water at its spill elevation.
    pub fn is_wet(&self, coord: CellCoord, elevation: i32) -> bool {
        matches!(self.get(coord), Some(level) if level > elevation)
    }
}

/// Computes the spill elevation of every cell of the domain.
///
/// The traversal uses the canonical start order; see
/// [`spill_elevations_in_order`] for the order-independent contract.
pub fn spill_elevations(
    field: &HydrologyField,
    region: Option<Region>,
    budget: LakeBudget,
) -> Result<SpillMap, LakeError> {
    spill_elevations_in_order(field, region, SpillOrder::Canonical, budget)
}

/// Computes the spill elevation of every cell with an explicit start order.
///
/// The flood is a deterministic priority flood over the four horizontal
/// neighbours:
///
/// * every cell with a horizontal neighbour outside the domain is a seed at its
///   own elevation, because water leaving the domain there leaves the model;
/// * the frontier is a binary heap ordered by `(spill elevation, coordinate)`,
///   so ties are broken by the canonical coordinate and never by insertion
///   order;
/// * relaxing a neighbour sets its spill to `max(neighbour elevation, popped
///   spill)`, which is the minimum over all escape paths of the maximum
///   elevation on the path.
///
/// Because the popped key of a tie is the same value, the final map is
/// independent of the order seeds were offered in and of the order the frontier
/// was walked in. The function returns the same map for [`SpillOrder::Canonical`]
/// and [`SpillOrder::Reversed`], which `text/unit/lake.rs` asserts bit for bit.
pub fn spill_elevations_in_order(
    field: &HydrologyField,
    region: Option<Region>,
    order: SpillOrder,
    budget: LakeBudget,
) -> Result<SpillMap, LakeError> {
    let mut coordinates = field.coordinates(region);
    if order == SpillOrder::Reversed {
        coordinates.reverse();
    }
    let cells = u64::try_from(coordinates.len()).unwrap_or(u64::MAX);
    budget.admit(LakeRequirement::new(
        0,
        cells,
        cells.saturating_mul(SPILL_WORK_PER_CELL),
    ))?;
    let mut elevations = BTreeMap::<CellCoord, i32>::new();
    for coord in &coordinates {
        let cell = field
            .get(*coord)
            .ok_or(LakeError::MissingCell { coord: *coord })?;
        elevations.insert(*coord, cell.elevation);
    }
    let mut levels = BTreeMap::<CellCoord, i32>::new();
    let mut frontier = BinaryHeap::<Reverse<(i32, CellCoord)>>::new();
    let mut work = 0u64;
    for coord in &coordinates {
        let Some(elevation) = elevations.get(coord).copied() else {
            continue;
        };
        let mut is_rim = false;
        for neighbour in coord.horizontal_neighbors() {
            if !elevations.contains_key(&neighbour) {
                is_rim = true;
                break;
            }
        }
        if !is_rim {
            continue;
        }
        levels.insert(*coord, elevation);
        frontier.push(Reverse((elevation, *coord)));
        work = work.saturating_add(1);
    }
    while let Some(Reverse((level, coord))) = frontier.pop() {
        if matches!(levels.get(&coord), Some(known) if *known < level) {
            continue;
        }
        for neighbour in coord.horizontal_neighbors() {
            let Some(elevation) = elevations.get(&neighbour).copied() else {
                continue;
            };
            let candidate = if elevation > level { elevation } else { level };
            if matches!(levels.get(&neighbour), Some(known) if *known <= candidate) {
                continue;
            }
            work = work.saturating_add(1);
            if work > budget.max_work {
                return Err(LakeError::Budget(LakeBudgetExceeded {
                    dimension: LakeBudgetDimension::Work,
                    required: work,
                    limit: budget.max_work,
                }));
            }
            levels.insert(neighbour, candidate);
            frontier.push(Reverse((candidate, neighbour)));
        }
    }
    Ok(SpillMap { levels })
}

/// Failure of the lake layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LakeError {
    /// The phase needed more than the lake budget admits.
    Budget(LakeBudgetExceeded),
    /// A requested level sat outside the closed range of the basin.
    ///
    /// The level is reported unchanged; nothing is clamped.
    LevelOutOfRange {
        /// Requested level in millimetres.
        level: i32,
        /// Lowest legal level, the basin bed.
        min: i32,
        /// Highest legal level, the spill elevation.
        max: i32,
    },
    /// A coordinate of the domain had no water cell.
    MissingCell {
        /// Coordinate that was absent from the field.
        coord: CellCoord,
    },
    /// A ponded component had no dry neighbour to spill through.
    NoOutlet {
        /// Spill elevation of the component.
        spill: i32,
    },
    /// An integer count or total did not fit the modelled domain.
    CountOverflow,
}

impl From<LakeBudgetExceeded> for LakeError {
    fn from(error: LakeBudgetExceeded) -> Self {
        Self::Budget(error)
    }
}

/// One ponded basin.
///
/// The cells are in canonical ascending coordinate order, and `elevations` is
/// parallel to them. `capacity` is the storage at the spill elevation, i.e.
/// `sum(spill - elevation)` over the cells, and `storage` is the water currently
/// standing in them in cell-millimetres. The level is the surface elevation
/// equivalent to that storage, so it always lies in the closed range
/// `bed ..= spill`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lake {
    id: LakeId,
    bed: i32,
    spill: i32,
    level: i32,
    capacity: u64,
    storage: u64,
    outlet: CellCoord,
    outlet_elevation: i32,
    cells: Vec<CellCoord>,
    elevations: Vec<i32>,
}

impl Lake {
    /// Assembles a lake and validates its level against the basin.
    fn assemble(
        id: LakeId,
        bed: i32,
        spill: i32,
        cells: Vec<CellCoord>,
        elevations: Vec<i32>,
        outlet: CellCoord,
        outlet_elevation: i32,
    ) -> Result<Self, LakeError> {
        let capacity = storage_at(&elevations, spill);
        let lake = Self {
            id,
            bed,
            spill,
            level: bed,
            capacity,
            storage: 0,
            outlet,
            outlet_elevation,
            cells,
            elevations,
        };
        lake.with_storage(0)
    }

    /// Returns the stable identifier.
    pub const fn id(&self) -> LakeId {
        self.id
    }

    /// Returns the lowest elevation of the basin.
    pub const fn bed(&self) -> i32 {
        self.bed
    }

    /// Returns the spill elevation of the basin.
    pub const fn spill(&self) -> i32 {
        self.spill
    }

    /// Returns the current level.
    pub const fn level(&self) -> i32 {
        self.level
    }

    /// Returns the storage at the spill elevation.
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Returns the water currently standing in the basin.
    pub const fn storage(&self) -> u64 {
        self.storage
    }

    /// Returns the outlet cell the basin spills through.
    pub const fn outlet(&self) -> CellCoord {
        self.outlet
    }

    /// Returns the elevation of the outlet cell.
    pub const fn outlet_elevation(&self) -> i32 {
        self.outlet_elevation
    }

    /// Returns the cells of the basin in canonical ascending order.
    pub fn cells(&self) -> &[CellCoord] {
        &self.cells
    }

    /// Returns the elevations parallel to [`Lake::cells`].
    pub fn elevations(&self) -> &[i32] {
        &self.elevations
    }

    /// Returns the number of cells in the basin.
    pub fn area(&self) -> u64 {
        u64::try_from(self.cells.len()).unwrap_or(u64::MAX)
    }

    /// Returns whether the basin covers a coordinate.
    pub fn contains(&self, coord: CellCoord) -> bool {
        self.cells.binary_search(&coord).is_ok()
    }

    /// Returns the storage a water surface at `level` would hold.
    ///
    /// The function is a pure integer measure and is defined for every level,
    /// but only `bed ..= spill` is a legal water surface of the basin.
    pub fn storage_at(&self, level: i32) -> u64 {
        storage_at(&self.elevations, level)
    }

    /// Returns the surface elevation equivalent to a storage total.
    ///
    /// The inverse is exact on the band boundaries and floors inside a band, so
    /// the returned level always satisfies `storage_at(level) <= storage`. A
    /// storage at or above the capacity maps to the spill elevation.
    pub fn level_for_storage(&self, storage: u64) -> i32 {
        level_for_storage(&self.elevations, self.bed, self.spill, storage)
    }

    /// Returns the lake with an explicit level.
    ///
    /// A level outside `bed ..= spill` is an explicit
    /// [`LakeError::LevelOutOfRange`]; the level is never clamped.
    pub fn with_level(self, level: i32) -> Result<Self, LakeError> {
        if level < self.bed || level > self.spill {
            return Err(LakeError::LevelOutOfRange {
                level,
                min: self.bed,
                max: self.spill,
            });
        }
        let storage = self.storage_at(level);
        Ok(Self {
            level,
            storage,
            ..self
        })
    }

    /// Returns the lake with an explicit storage total.
    ///
    /// A storage above the capacity is legal: a basin whose outlet cannot take
    /// the water stands brim-full at its spill elevation and keeps the surplus.
    /// The level is derived and validated against the basin, never clamped.
    pub fn with_storage(self, storage: u64) -> Result<Self, LakeError> {
        let level = self.level_for_storage(storage);
        if level < self.bed || level > self.spill {
            return Err(LakeError::LevelOutOfRange {
                level,
                min: self.bed,
                max: self.spill,
            });
        }
        Ok(Self {
            level,
            storage,
            ..self
        })
    }
}

/// The lakes of one domain, extracted from the water field.
///
/// The set is a pure function of the elevations of the field and of the
/// configuration, so a replay that starts from the same state extracts the same
/// set and the same identifiers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LakeSet {
    spill: SpillMap,
    lakes: Vec<Lake>,
    requirement: LakeRequirement,
    config: LakeConfig,
}

impl LakeSet {
    /// Extracts the lakes of a domain.
    ///
    /// The flood and its work are admitted before the flood runs, and the lake
    /// count is admitted before the set is published, so a rejected extraction
    /// leaves the water field bit-identical. The extraction never writes a cell.
    pub fn try_extract(
        field: &HydrologyField,
        region: Option<Region>,
        config: LakeConfig,
        budget: LakeBudget,
    ) -> Result<Self, LakeError> {
        let spill = spill_elevations(field, region, budget)?;
        let lakes = collect_lakes(field, &spill)?;
        let lake_count = u64::try_from(lakes.len()).unwrap_or(u64::MAX);
        budget.admit(LakeRequirement::new(lake_count, 0, 0))?;
        let cells = u64::try_from(spill.len()).unwrap_or(u64::MAX);
        let cell_count: u64 = lakes.iter().map(Lake::area).sum();
        let requirement = LakeRequirement::new(
            lake_count,
            cells,
            cells
                .saturating_mul(SPILL_WORK_PER_CELL)
                .saturating_add(cell_count),
        );
        Ok(Self {
            spill,
            lakes,
            requirement,
            config,
        })
    }

    /// Returns the spill elevation of every cell.
    pub const fn spill(&self) -> &SpillMap {
        &self.spill
    }

    /// Returns the lakes in canonical ascending first-cell order.
    pub fn lakes(&self) -> &[Lake] {
        &self.lakes
    }

    /// Returns the requirement the extraction admitted.
    pub const fn requirement(&self) -> LakeRequirement {
        self.requirement
    }

    /// Returns whether the domain holds no ponded basin.
    pub fn is_empty(&self) -> bool {
        self.lakes.is_empty()
    }

    /// Returns the routing coefficient of every lake cell.
    ///
    /// Routing multiplies the water available at a lake cell by the configured
    /// discharge share, so the water a lake keeps is bit-identical to the
    /// unmodified route only when the share is
    /// [`crate::climate::NEUTRAL_COEFFICIENT`].
    pub fn route_coefficients(&self) -> BTreeMap<CellCoord, u16> {
        let mut coefficients = BTreeMap::new();
        for lake in &self.lakes {
            for coord in &lake.cells {
                coefficients.insert(*coord, self.config.discharge_ratio);
            }
        }
        coefficients
    }

    /// Returns the lake covering a coordinate.
    pub fn lake_at(&self, coord: CellCoord) -> Option<&Lake> {
        self.lakes.iter().find(|lake| lake.contains(coord))
    }

    /// Sums the routed water that arrived at the lake cells of one tick.
    pub fn downflow_into(&self, flows: &[FlowDelta]) -> BTreeMap<LakeId, u64> {
        let mut totals = BTreeMap::<LakeId, u64>::new();
        for flow in flows {
            let Some(lake) = self.lake_at(flow.to) else {
                continue;
            };
            let entry = totals.entry(lake.id()).or_insert(0);
            *entry = entry.saturating_add(u64::from(flow.amount));
        }
        totals
    }
}

/// One water transition of the lake ledger.
///
/// The record describes the net change of one cell water value over the whole
/// lake phase of a tick, in canonical ascending coordinate order. The phase may
/// credit precipitation, remove evaporation and release a spill through the
/// outlet, and a cell touched by more than one of those steps appears once with
/// the net transition, which keeps the record replayable in one pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LakeDelta {
    /// Cell whose water changed.
    pub coord: CellCoord,
    /// Water before the lake phase.
    pub before_water: u32,
    /// Water after the lake phase.
    pub after_water: u32,
}

impl LakeDelta {
    /// Returns whether the record describes a real transition.
    pub const fn has_change(&self) -> bool {
        self.before_water != self.after_water
    }
}

/// One lake of one tick, with the closed ledger of the phase.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LakeSnapshot {
    /// Stable identifier of the basin.
    pub id: LakeId,
    /// Lowest elevation of the basin.
    pub bed: i32,
    /// Spill elevation of the basin.
    pub spill: i32,
    /// Level before the phase.
    pub level_before: i32,
    /// Level after the phase.
    pub level_after: i32,
    /// Storage at the spill elevation.
    pub capacity: u64,
    /// Water standing in the basin before the phase.
    pub storage_before: u64,
    /// Precipitation the basin admitted this tick.
    pub precipitation: u64,
    /// Routed water that arrived at the basin this tick.
    ///
    /// The routing phase already credited this water to the cells, so it is
    /// part of `storage_before`; the field is reported so a caller can attribute
    /// the lake inflow to its two sources.
    pub downflow: u64,
    /// Water removed by evaporation this tick.
    pub evaporation: u64,
    /// Water released through the outlet this tick.
    pub spill_out: u64,
    /// Water standing in the basin after the phase.
    pub storage_after: u64,
    /// Outlet cell of the basin.
    pub outlet: CellCoord,
    /// Number of cells in the basin.
    pub cells: u32,
}

impl LakeSnapshot {
    /// Returns whether the ledger of the phase closes.
    ///
    /// The identity is `before + inflow == after + outflow + spill_out` with
    /// `inflow = precipitation` and `outflow = evaporation`.
    pub const fn is_closed(&self) -> bool {
        let before = self.storage_before.saturating_add(self.precipitation);
        let after = self
            .storage_after
            .saturating_add(self.evaporation)
            .saturating_add(self.spill_out);
        before == after
    }
}

/// Result of one lake phase.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LakeReport {
    /// One snapshot per lake, in canonical ascending first-cell order.
    pub lakes: Vec<LakeSnapshot>,
    /// Requirement the phase admitted, extraction included.
    pub requirement: LakeRequirement,
}

impl LakeReport {
    /// Returns the storage the lakes of the tick held before the phase.
    pub fn storage_before(&self) -> u64 {
        self.lakes.iter().fold(0u64, |total, lake| {
            total.saturating_add(lake.storage_before)
        })
    }

    /// Returns the precipitation the lakes of the tick admitted.
    pub fn precipitation(&self) -> u64 {
        self.lakes
            .iter()
            .fold(0u64, |total, lake| total.saturating_add(lake.precipitation))
    }

    /// Returns the water the lakes of the tick lost to evaporation.
    pub fn evaporation(&self) -> u64 {
        self.lakes
            .iter()
            .fold(0u64, |total, lake| total.saturating_add(lake.evaporation))
    }

    /// Returns the water the lakes of the tick released through their outlets.
    pub fn spill_out(&self) -> u64 {
        self.lakes
            .iter()
            .fold(0u64, |total, lake| total.saturating_add(lake.spill_out))
    }

    /// Returns the storage the lakes of the tick hold after the phase.
    pub fn storage_after(&self) -> u64 {
        self.lakes
            .iter()
            .fold(0u64, |total, lake| total.saturating_add(lake.storage_after))
    }
}

/// Applies one lake phase to the water field.
///
/// The phase plans the whole tick against a snapshot of the affected cells,
/// admits the write requirement, and only then writes, so a rejected phase
/// leaves the field bit-identical. Steps per lake, in canonical order:
///
/// 1. credit `precipitation_mm / 1000` millimetres to every cell the cell can
///    still take, and count only what was admitted;
/// 2. remove `storage * evaporation_ratio / 65535` cell-millimetres from the
///    basin cells in canonical order, never more than the storage holds;
/// 3. when the resulting level reaches the spill elevation, release the storage
///    above the capacity through the outlet cell, bounded by the free space of
///    that cell, and keep the rest in the basin.
///
/// Every step is integer and order-independent, and the ledger of each lake
/// closes by construction: the removed amount is exactly `evaporation +
/// spill_out`.
pub fn apply_ponding(
    set: &LakeSet,
    field: &mut HydrologyField,
    climate: Option<&ClimateField>,
    flows: &[FlowDelta],
    budget: LakeBudget,
) -> Result<(Vec<LakeDelta>, LakeReport), LakeError> {
    let downflow = set.downflow_into(flows);
    let mut planned = Vec::<LakeSnapshot>::new();
    // Net transition of every touched cell, keyed by coordinate so the record
    // order is canonical and a cell touched twice is written once.
    let mut transitions = BTreeMap::<CellCoord, (u32, u32)>::new();
    // Working copy of every cell the phase can touch: the basin cells plus the
    // outlet of every basin. The field is not written until the budget admitted
    // the whole phase.
    let mut water = BTreeMap::<CellCoord, u32>::new();
    let mut capacities = BTreeMap::<CellCoord, u32>::new();
    for lake in &set.lakes {
        for coord in &lake.cells {
            let cell = field
                .get(*coord)
                .ok_or(LakeError::MissingCell { coord: *coord })?;
            water.insert(*coord, cell.water);
            capacities.insert(*coord, cell.capacity);
        }
        let outlet = field
            .get(lake.outlet)
            .ok_or(LakeError::MissingCell { coord: lake.outlet })?;
        water.insert(lake.outlet, outlet.water);
        capacities.insert(lake.outlet, outlet.capacity);
    }
    for lake in &set.lakes {
        let storage_before = {
            let mut total = 0u64;
            for coord in &lake.cells {
                total = total.saturating_add(u64::from(*water.get(coord).unwrap_or(&0)));
            }
            total
        };
        let level_before = lake.level_for_storage(storage_before);
        check_level(lake, level_before)?;
        let mut precipitation = 0u64;
        for coord in &lake.cells {
            let millimetres = match climate.and_then(|field| field.get(*coord)) {
                Some(cell) => u64::from(cell.precipitation_mm) / 1_000,
                None => 0,
            };
            if millimetres == 0 {
                continue;
            }
            let current = water.get(coord).copied().unwrap_or(0);
            let capacity = capacities.get(coord).copied().unwrap_or(0);
            let room = u64::from(capacity.saturating_sub(current));
            let admitted = if millimetres < room {
                millimetres
            } else {
                room
            };
            if admitted == 0 {
                continue;
            }
            let credited = u32::try_from(admitted).map_err(|_| LakeError::CountOverflow)?;
            precipitation = precipitation.saturating_add(admitted);
            let after = current.saturating_add(credited).min(capacity);
            water.insert(*coord, after);
            record_transition(&mut transitions, *coord, current, after);
        }
        let available = storage_before.saturating_add(precipitation);
        let evaporation = share(available, set.config.evaporation_ratio)
            .min(available)
            .min(storage_before.saturating_add(precipitation));
        take_from(&mut water, &lake.cells, evaporation, &mut transitions)?;
        let mut spill_out = 0u64;
        let mid = available.saturating_sub(evaporation);
        let overflow = mid.saturating_sub(lake.capacity);
        if overflow > 0 {
            let level = lake.level_for_storage(mid);
            if level != lake.spill {
                // A storage above the capacity is exactly a brim-full basin, so
                // a different level means the inverse and the capacity disagree.
                return Err(LakeError::LevelOutOfRange {
                    level,
                    min: lake.bed,
                    max: lake.spill,
                });
            }
            let current = water.get(&lake.outlet).copied().unwrap_or(0);
            let capacity = capacities.get(&lake.outlet).copied().unwrap_or(0);
            let room = u64::from(capacity.saturating_sub(current));
            let release = if overflow < room { overflow } else { room };
            if release > 0 {
                let credited = u32::try_from(release).map_err(|_| LakeError::CountOverflow)?;
                take_from(&mut water, &lake.cells, release, &mut transitions)?;
                let after = current.saturating_add(credited).min(capacity);
                water.insert(lake.outlet, after);
                record_transition(&mut transitions, lake.outlet, current, after);
                spill_out = release;
            }
        }
        let storage_after = {
            let mut total = 0u64;
            for coord in &lake.cells {
                total = total.saturating_add(u64::from(*water.get(coord).unwrap_or(&0)));
            }
            total
        };
        let level_after = lake.level_for_storage(storage_after);
        check_level(lake, level_after)?;
        let snapshot = LakeSnapshot {
            id: lake.id,
            bed: lake.bed,
            spill: lake.spill,
            level_before,
            level_after,
            capacity: lake.capacity,
            storage_before,
            precipitation,
            downflow: downflow.get(&lake.id).copied().unwrap_or(0),
            evaporation,
            spill_out,
            storage_after,
            outlet: lake.outlet,
            cells: u32::try_from(lake.cells.len()).unwrap_or(u32::MAX),
        };
        if !snapshot.is_closed() {
            return Err(LakeError::CountOverflow);
        }
        planned.push(snapshot);
    }
    let records: Vec<LakeDelta> = transitions
        .into_iter()
        .filter(|(_, (before, after))| before != after)
        .map(|(coord, (before_water, after_water))| LakeDelta {
            coord,
            before_water,
            after_water,
        })
        .collect();
    let writes = u64::try_from(records.len()).unwrap_or(u64::MAX);
    budget.admit(LakeRequirement::new(0, writes, writes))?;
    for record in &records {
        if let Some(cell) = field.cells_mut().get_mut(&record.coord) {
            cell.water = record.after_water;
        }
    }
    let mut requirement = set.requirement;
    requirement.cells = requirement.cells.saturating_add(writes);
    requirement.work = requirement.work.saturating_add(writes);
    Ok((
        records,
        LakeReport {
            lakes: planned,
            requirement,
        },
    ))
}

/// Records the running transition of one cell.
///
/// The first touch fixes the water the cell held when the phase started and
/// every later touch only moves the final value, so a cell touched by the
/// precipitation credit and by the spill release still ends with one record that
/// spans the whole phase.
fn record_transition(
    transitions: &mut BTreeMap<CellCoord, (u32, u32)>,
    coord: CellCoord,
    before: u32,
    after: u32,
) {
    transitions
        .entry(coord)
        .and_modify(|entry| entry.1 = after)
        .or_insert((before, after));
}

/// Removes `amount` cell-millimetres from the basin cells in canonical order.
fn take_from(
    water: &mut BTreeMap<CellCoord, u32>,
    cells: &[CellCoord],
    amount: u64,
    transitions: &mut BTreeMap<CellCoord, (u32, u32)>,
) -> Result<(), LakeError> {
    let mut remaining = amount;
    for coord in cells {
        if remaining == 0 {
            break;
        }
        let current = water.get(coord).copied().unwrap_or(0);
        let taken = if u64::from(current) < remaining {
            current
        } else {
            u32::try_from(remaining).map_err(|_| LakeError::CountOverflow)?
        };
        if taken == 0 {
            continue;
        }
        remaining -= u64::from(taken);
        let after = current.saturating_sub(taken);
        water.insert(*coord, after);
        record_transition(transitions, *coord, current, after);
    }
    if remaining != 0 {
        // The caller never asks for more than the storage holds, so a shortfall
        // means the storage accounting itself is inconsistent.
        return Err(LakeError::CountOverflow);
    }
    Ok(())
}

/// Rejects a level outside the closed range of its basin.
fn check_level(lake: &Lake, level: i32) -> Result<(), LakeError> {
    if level < lake.bed || level > lake.spill {
        return Err(LakeError::LevelOutOfRange {
            level,
            min: lake.bed,
            max: lake.spill,
        });
    }
    Ok(())
}

/// Returns `value * ratio / NEUTRAL_COEFFICIENT`, floored, without overflow.
fn share(value: u64, ratio: u16) -> u64 {
    u64::try_from((u128::from(value) * u128::from(ratio)) / u128::from(NEUTRAL_COEFFICIENT))
        .unwrap_or(u64::MAX)
}

/// Returns the storage a water surface at `level` holds over the elevations.
fn storage_at(elevations: &[i32], level: i32) -> u64 {
    let mut total = 0u64;
    for elevation in elevations {
        if *elevation < level {
            let depth = level - *elevation;
            total = total.saturating_add(u64::try_from(depth).unwrap_or(u64::MAX));
        }
    }
    total
}

/// Returns the levels at which the storage curve changes slope.
///
/// The returned breakpoints are the distinct elevations in ascending order with
/// the number of cells at or below each of them, plus the space above the
/// highest cell up to the spill elevation.
fn breakpoints(elevations: &[i32]) -> Vec<(i32, u64)> {
    let mut sorted = elevations.to_vec();
    sorted.sort_unstable();
    let mut points = Vec::<(i32, u64)>::new();
    for elevation in sorted {
        match points.last_mut() {
            Some((last, count)) if *last == elevation => *count = count.saturating_add(1),
            _ => points.push((elevation, 1)),
        }
    }
    points
}

/// Returns the surface elevation equivalent to a storage total.
fn level_for_storage(elevations: &[i32], bed: i32, spill: i32, storage: u64) -> i32 {
    if storage == 0 || elevations.is_empty() {
        return bed;
    }
    let points = breakpoints(elevations);
    let mut base = 0u64;
    let mut index = 0usize;
    while index < points.len() {
        let (level, count) = points[index];
        let next = match points.get(index + 1) {
            Some((next, _)) => *next,
            None => spill,
        };
        if next > level {
            let span = next - level;
            let band = count.saturating_mul(u64::try_from(span).unwrap_or(u64::MAX));
            if storage < base.saturating_add(band) {
                let offset = (storage - base) / count;
                let offset = i32::try_from(offset).unwrap_or(i32::MAX);
                return level.saturating_add(offset);
            }
            base = base.saturating_add(band);
        }
        index += 1;
    }
    spill
}

/// Collects the ponded components of a spill map into lakes.
fn collect_lakes(field: &HydrologyField, spill: &SpillMap) -> Result<Vec<Lake>, LakeError> {
    let mut visited = BTreeSet::<CellCoord>::new();
    let mut lakes = Vec::<Lake>::new();
    for coord in spill.coordinates() {
        let Some(level) = spill.get(coord) else {
            continue;
        };
        let cell = field.get(coord).ok_or(LakeError::MissingCell { coord })?;
        if level <= cell.elevation {
            continue;
        }
        if !visited.insert(coord) {
            continue;
        }
        let mut component = Vec::<CellCoord>::new();
        let mut stack = Vec::<CellCoord>::new();
        stack.push(coord);
        while let Some(current) = stack.pop() {
            component.push(current);
            for neighbour in current.horizontal_neighbors() {
                let Some(neighbour_level) = spill.get(neighbour) else {
                    continue;
                };
                let Some(neighbour_cell) = field.get(neighbour) else {
                    continue;
                };
                if neighbour_level <= neighbour_cell.elevation {
                    continue;
                }
                if visited.insert(neighbour) {
                    stack.push(neighbour);
                }
            }
        }
        component.sort_unstable();
        let mut lake_spill = i32::MIN;
        let mut bed = i32::MAX;
        for current in &component {
            let Some(current_level) = spill.get(*current) else {
                continue;
            };
            let Some(current_cell) = field.get(*current) else {
                continue;
            };
            lake_spill = lake_spill.max(current_level);
            bed = bed.min(current_cell.elevation);
        }
        if lake_spill == i32::MIN || bed == i32::MAX {
            return Err(LakeError::CountOverflow);
        }
        // The outlet is the lowest dry neighbour of the component, ties broken by
        // the coordinate, which is the pour point the flood escaped through.
        let mut outlet: Option<(i32, CellCoord)> = None;
        for current in &component {
            for neighbour in current.horizontal_neighbors() {
                let Some(neighbour_level) = spill.get(neighbour) else {
                    continue;
                };
                let Some(neighbour_cell) = field.get(neighbour) else {
                    continue;
                };
                if neighbour_level > neighbour_cell.elevation {
                    continue;
                }
                let candidate = (neighbour_cell.elevation, neighbour);
                if outlet.is_none_or(|known| candidate < known) {
                    outlet = Some(candidate);
                }
            }
        }
        let Some((outlet_elevation, outlet)) = outlet else {
            return Err(LakeError::NoOutlet { spill: lake_spill });
        };
        let mut elevations = Vec::with_capacity(component.len());
        for current in &component {
            let current_cell = field
                .get(*current)
                .ok_or(LakeError::MissingCell { coord: *current })?;
            elevations.push(current_cell.elevation);
        }
        let id = lake_id(lake_spill, &component);
        lakes.push(Lake::assemble(
            id,
            bed,
            lake_spill,
            component,
            elevations,
            outlet,
            outlet_elevation,
        )?);
    }
    Ok(lakes)
}
