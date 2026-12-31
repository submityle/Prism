//! Deterministic disturbance events and the secondary succession they leave behind.
//!
//! The layer follows the same discipline as the weather and snow layers:
//!
//! * every event is declared in a static spec table and activated by phase only
//!   (`tick % cycle_ticks` inside `[start, start + duration)`), so two runs that
//!   see the same tick sample the same disturbance and no random generator or
//!   clock is needed;
//! * an event removes biomass through a multiplicative fixed-point coefficient
//!   instead of a constant subtraction, so [`crate::ecology`] keeps owning the
//!   biomass write and a burned cell can only climb back through the existing
//!   growth channel, bounded by its residual fertility and the climate
//!   suitability of the cell;
//! * a scar decays linearly over `scar_ticks` and drives three coefficients
//!   ([`DisturbanceCoefficients`]) that enter the other layers as pure integer
//!   multipliers: the `ecology` suitability, the `vegetation` growth gate and the
//!   `hydrology` runoff;
//! * an empty configuration yields [`DisturbanceCoefficients::NEUTRAL`]
//!   everywhere, so a simulation without this layer stays bit-identical to the
//!   pre-layer baseline.
//!
//! Secondary succession is therefore not a second growth model: a fire clears the
//! cell, the scar scales suitability and the growth gate down for the next
//! `scar_ticks`, and [`crate::ecology::EcologyField::update`] grows the cell back
//! from whatever fertility survived. Because the potential growth is proportional
//! to `fertility * moisture / 65535` and then to the scar suitability, a burned
//! cell recovers strictly monotonically while staying below its unburned twin for
//! the whole scar window: the scar decays as `severity * (scar_ticks + 1 - age) /
//! (scar_ticks + 1)`, so the gain rises by a fixed step per tick and the biomass
//! difference can only shrink from one tick to the next.

use alloc::vec::Vec;

use crate::climate::{apply_coefficient, NEUTRAL_COEFFICIENT};
use crate::ecology::{nutrient_after, EcologyCell, EcologyField};
use crate::types::CellCoord;
use crate::weather::WeatherRatio;

/// Work units charged for sampling one cell of the disturbance layer.
pub const DISTURBANCE_WORK_PER_CELL: u64 = 2;

/// Work units charged for each event occurrence the sampler examines.
pub const DISTURBANCE_WORK_PER_OCCURRENCE: u64 = 1;

/// Bytes one disturbance transition occupies in a delta stream.
pub const DISTURBANCE_ENTRY_BYTES: u64 = 26;

/// Fixed-point scale of the runoff ratio, shared with [`WeatherRatio`].
const RATIO_SCALE: u64 = 65_535;

/// Scar age reported for a cell no visible occurrence covers.
const NO_SCAR_AGE: u32 = u32::MAX;

/// Kind of disturbance an event describes.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum DisturbanceKind {
    /// Fire: clears cover, volatilises part of the fertility and leaves ash.
    Fire,
    /// Wind throw: clears cover, keeps the fertility and adds deadwood nutrients.
    Windthrow,
    /// Infestation: drains vigour once per tick for the whole window instead of
    /// clearing the cell in one step.
    Infestation,
}

impl DisturbanceKind {
    /// Number of kinds; the length of every per-kind table.
    pub const COUNT: usize = 3;

    /// Returns the dense index of the kind.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fire => 0,
            Self::Windthrow => 1,
            Self::Infestation => 2,
        }
    }

    /// Returns the bit that marks the kind inside a kind mask.
    #[must_use]
    pub const fn bit(self) -> u8 {
        1 << self.index()
    }

    /// Returns the kind for a dense index, or `None` when the index is unused.
    #[must_use]
    pub const fn from_index(index: u16) -> Option<Self> {
        match index {
            0 => Some(Self::Fire),
            1 => Some(Self::Windthrow),
            2 => Some(Self::Infestation),
            _ => None,
        }
    }
}

/// Returns the kind stored at a dense index inside `0..DISTURBANCE_KIND_COUNT`.
const fn kind_at(index: usize) -> DisturbanceKind {
    match index {
        0 => DisturbanceKind::Fire,
        1 => DisturbanceKind::Windthrow,
        _ => DisturbanceKind::Infestation,
    }
}

/// Fixed-point gains one kind applies at full severity.
///
/// Returns `(suitability_gain, growth_gate_gain, runoff_gain)`; every gain is a
/// 0..=65535 share that is scaled by the decayed scar severity before use.
const fn kind_coefficients(kind: DisturbanceKind) -> (u16, u16, u16) {
    match kind {
        // A crown fire leaves bare soil: no suitability, no growth gate, and a
        // runoff factor of 1.5 compared with intact cover.
        DisturbanceKind::Fire => (65_535, 65_535, 32_768),
        // A wind throw opens the canopy but leaves roots and litter in place:
        // a quarter of the suitability is lost and runoff rises by a quarter.
        DisturbanceKind::Windthrow => (16_384, 32_768, 16_384),
        // An infestation thins the stand: growth is halved at full severity
        // while suitability and runoff move less.
        DisturbanceKind::Infestation => (32_768, 49_152, 8_192),
    }
}

/// Nutrient gains one kind applies: `(burn_gain, ash_gain, deadwood_gain)`.
const fn kind_nutrients(kind: DisturbanceKind) -> (u16, u16, u16) {
    match kind {
        // Fire burns away a quarter of the fertility of the consumed fuel and
        // returns a sixteenth of the consumed biomass as ash.
        DisturbanceKind::Fire => (16_384, 4_096, 0),
        // Deadwood returns an eighth of the consumed biomass as nutrients and
        // burns nothing.
        DisturbanceKind::Windthrow => (0, 0, 8_192),
        DisturbanceKind::Infestation => (0, 0, 0),
    }
}

/// Multiplicative integer coefficients a disturbance scar imposes on other layers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceCoefficients {
    /// Scale applied to the climate suitability of the cell, in 0..=65535.
    pub suitability: u16,
    /// Scale applied to the vegetation growth gate of the cell, in 0..=65535.
    pub growth_gate: u16,
    /// Scale applied to the runoff the routing phase may move, never below one.
    pub runoff: WeatherRatio,
}

impl DisturbanceCoefficients {
    /// Coefficients that leave every other layer bit-identical.
    pub const NEUTRAL: Self = Self {
        suitability: NEUTRAL_COEFFICIENT,
        growth_gate: NEUTRAL_COEFFICIENT,
        runoff: WeatherRatio::ONE,
    };

    /// Returns `true` when applying the coefficients cannot change a value.
    #[must_use]
    pub const fn is_neutral(self) -> bool {
        self.suitability == NEUTRAL_COEFFICIENT
            && self.growth_gate == NEUTRAL_COEFFICIENT
            && self.runoff.is_identity()
    }
}

/// Static description of a recurring disturbance event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceSpec {
    /// Kind of disturbance the event applies.
    pub kind: DisturbanceKind,
    /// Centre of the affected square.
    pub center: CellCoord,
    /// Chebyshev radius of the footprint in cells; vertical offset is ignored.
    pub radius_cells: i32,
    /// Tick offset inside the cycle at which an occurrence ignites.
    pub start_tick_offset: u64,
    /// Number of ticks the occurrence window stays open.
    pub duration: u64,
    /// Disturbance severity in 0..=65535; 65535 clears the cell completely.
    pub severity: u16,
}

impl DisturbanceSpec {
    /// Creates a spec, rejecting geometry or timing that no phase can honour.
    ///
    /// Returns `None` for a negative radius, a zero duration or severity, a
    /// window that does not fit inside the enclosing cycle, or an infestation
    /// shorter than two ticks (a one-tick infestation would clear the cell in a
    /// single step and stop being a gradual drain).
    #[must_use]
    pub const fn new(
        kind: DisturbanceKind,
        center: CellCoord,
        radius_cells: i32,
        start_tick_offset: u64,
        duration: u64,
        severity: u16,
    ) -> Option<Self> {
        if radius_cells < 0 || duration == 0 || severity == 0 {
            return None;
        }
        // An infestation drains a share per tick, so a one-tick window would be
        // a one-shot clearing in disguise and is rejected here.
        if matches!(kind, DisturbanceKind::Infestation) && duration < 2 {
            return None;
        }
        if start_tick_offset.checked_add(duration).is_none() {
            return None;
        }
        Some(Self {
            kind,
            center,
            radius_cells,
            start_tick_offset,
            duration,
            severity,
        })
    }

    /// Returns the exclusive end of the window inside one cycle.
    #[must_use]
    pub const fn end_tick_offset(self) -> u64 {
        self.start_tick_offset + self.duration
    }

    /// Returns `true` when the footprint covers `coord`.
    #[must_use]
    pub const fn covers(self, coord: CellCoord) -> bool {
        let dx = (coord.x as i64 - self.center.x as i64).abs();
        let dz = (coord.z as i64 - self.center.z as i64).abs();
        let radius = self.radius_cells as i64;
        dx <= radius && dz <= radius
    }
}

/// Configuration of the disturbance layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceConfig {
    cycle_ticks: u64,
    scar_ticks: u32,
    events: &'static [DisturbanceSpec],
}

impl DisturbanceConfig {
    /// Creates a configuration, rejecting specs that no phase can honour.
    ///
    /// `scar_ticks` bounds how long a disturbance stays visible and must be
    /// strictly smaller than `cycle_ticks`, so a cell can never accumulate two
    /// occurrences of the same event before the older scar has faded.
    #[must_use]
    pub const fn new(
        cycle_ticks: u64,
        scar_ticks: u32,
        events: &'static [DisturbanceSpec],
    ) -> Option<Self> {
        if cycle_ticks == 0 || scar_ticks as u64 >= cycle_ticks {
            return None;
        }
        let mut index = 0;
        while index < events.len() {
            let spec = events[index];
            if spec.radius_cells < 0
                || spec.duration == 0
                || spec.severity == 0
                || spec.start_tick_offset >= cycle_ticks
            {
                return None;
            }
            match spec.start_tick_offset.checked_add(spec.duration) {
                Some(end) => {
                    if end > cycle_ticks {
                        return None;
                    }
                }
                None => return None,
            }
            if matches!(spec.kind, DisturbanceKind::Infestation) && spec.duration < 2 {
                return None;
            }
            index += 1;
        }
        Some(Self {
            cycle_ticks,
            scar_ticks,
            events,
        })
    }

    /// Creates a configuration without any event.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            cycle_ticks: 1,
            scar_ticks: 0,
            events: &[],
        }
    }

    /// Returns the length of one disturbance cycle in ticks.
    #[must_use]
    pub const fn cycle_ticks(self) -> u64 {
        self.cycle_ticks
    }

    /// Returns the number of ticks a scar stays visible.
    #[must_use]
    pub const fn scar_ticks(self) -> u32 {
        self.scar_ticks
    }

    /// Returns the declared specs.
    #[must_use]
    pub const fn events(self) -> &'static [DisturbanceSpec] {
        self.events
    }

    /// Returns `true` when no event is declared.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.events.is_empty()
    }
}

impl Default for DisturbanceConfig {
    fn default() -> Self {
        Self::empty()
    }
}

/// One resolved occurrence of a [`DisturbanceSpec`] in absolute tick space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceEvent {
    /// Kind of disturbance the occurrence applies.
    pub kind: DisturbanceKind,
    /// Centre of the affected square.
    pub center: CellCoord,
    /// Chebyshev radius of the footprint in cells.
    pub radius_cells: i32,
    /// Severity of the occurrence in 0..=65535.
    pub severity: u16,
    /// Absolute tick at which the occurrence ignites.
    pub start_tick: u64,
    /// Absolute tick at which the occurrence window closes.
    pub end_tick: u64,
}

impl DisturbanceEvent {
    /// Returns `true` when the window contains `tick`.
    #[must_use]
    pub const fn is_active_at(self, tick: u64) -> bool {
        self.start_tick <= tick && tick < self.end_tick
    }

    /// Returns `true` when the footprint covers `coord`.
    #[must_use]
    pub const fn covers(self, coord: CellCoord) -> bool {
        let dx = (coord.x as i64 - self.center.x as i64).abs();
        let dz = (coord.z as i64 - self.center.z as i64).abs();
        let radius = self.radius_cells as i64;
        dx <= radius && dz <= radius
    }
}

/// Sampled disturbance state of one cell.
///
/// The removal shares are private because they are derived state: a caller
/// should never be able to inject a burn that the phase did not sample. Use
/// [`DisturbanceCell::removal`] to read one kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceCell {
    /// Coordinate the sample belongs to.
    pub coord: CellCoord,
    /// Mask of kinds that either scar the cell or drain it this tick.
    pub kinds: u8,
    /// Mask of kinds whose occurrence ignites exactly at this tick.
    pub ignitions: u8,
    /// Mask of kinds whose occurrence window contains this tick.
    pub active: u8,
    /// Decayed severity of the strongest visible scar, in 0..=65535.
    pub scar: u16,
    /// Ticks since the most recent visible occurrence, or [`u32::MAX`] if none.
    pub scar_age: u32,
    /// Coefficients the scar imposes on the other layers.
    pub coefficients: DisturbanceCoefficients,
    removal: [u16; DisturbanceKind::COUNT],
}

impl DisturbanceCell {
    /// Returns `true` when any kind touches the cell this tick.
    #[must_use]
    pub const fn is_affected(self) -> bool {
        self.kinds != 0
    }

    /// Returns `true` when a kind scars or drains the cell this tick.
    #[must_use]
    pub const fn has(self, kind: DisturbanceKind) -> bool {
        self.kinds & kind.bit() != 0
    }

    /// Returns `true` when a kind ignites exactly at this tick.
    #[must_use]
    pub const fn ignites(self, kind: DisturbanceKind) -> bool {
        self.ignitions & kind.bit() != 0
    }

    /// Returns `true` when a kind's window contains this tick.
    #[must_use]
    pub const fn is_active(self, kind: DisturbanceKind) -> bool {
        self.active & kind.bit() != 0
    }

    /// Returns the biomass share the kind removes this tick, in 0..=65535.
    #[must_use]
    pub const fn removal(self, kind: DisturbanceKind) -> u16 {
        self.removal[kind.index()]
    }

    /// Returns `true` when the cell removes biomass this tick.
    #[must_use]
    pub const fn removes_biomass(self) -> bool {
        let mut index = 0;
        while index < DisturbanceKind::COUNT {
            if self.removal[index] != 0 {
                return true;
            }
            index += 1;
        }
        false
    }
}

/// One disturbance transition applied to an ecological cell.
///
/// Both directions travel in the delta: [`crate::sim::SimulationDelta`] carries
/// the record forward to replay a tick and backward to reverse it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceDelta {
    /// Cell the transition applies to.
    pub coord: CellCoord,
    /// Kind that dominated the transition; ties resolve by kind order.
    pub kind: DisturbanceKind,
    /// Biomass before the transition.
    pub before_biomass: u32,
    /// Biomass after the transition.
    pub after_biomass: u32,
    /// Fertility before the transition.
    pub before_fertility: u16,
    /// Fertility after the transition.
    pub after_fertility: u16,
}

impl DisturbanceDelta {
    /// Returns `true` when the record describes a real state change.
    #[must_use]
    pub const fn has_change(self) -> bool {
        self.before_biomass != self.after_biomass || self.before_fertility != self.after_fertility
    }
}

/// Requirement one sampling of the disturbance layer poses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DisturbanceRequirement {
    /// Number of cells that must be sampled.
    pub cells: u64,
    /// Work units the sampling charges.
    pub work: u64,
    /// Upper bound of the transitions the sampling can emit.
    pub entries: u64,
}

impl DisturbanceRequirement {
    /// Requirement of a phase that samples nothing and charges nothing.
    pub const ZERO: Self = Self {
        cells: 0,
        work: 0,
        entries: 0,
    };

    /// Requirement of sampling `cells` cells that no event touches.
    #[must_use]
    pub const fn of_cells(cells: u64) -> Self {
        Self {
            cells,
            work: cells.saturating_mul(DISTURBANCE_WORK_PER_CELL),
            entries: 0,
        }
    }
}

/// Dimension of a [`DisturbanceBudget`] that can overflow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DisturbanceBudgetDimension {
    /// Number of sampled cells.
    Cells,
    /// Number of work units.
    Work,
    /// Number of emitted transitions.
    Entries,
}

/// Error reported when a disturbance phase outgrows its budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceBudgetExceeded {
    /// Dimension that overflowed.
    pub dimension: DisturbanceBudgetDimension,
    /// Units the phase would have needed.
    pub required: u64,
    /// Units the budget allows.
    pub limit: u64,
}

/// Limits the disturbance phase must stay inside.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisturbanceBudget {
    /// Largest number of sampled cells.
    pub max_cells: u64,
    /// Largest number of sampling work units.
    pub max_work: u64,
    /// Largest number of emitted transitions.
    pub max_entries: u64,
}

impl DisturbanceBudget {
    /// Creates explicit limits.
    #[must_use]
    pub const fn new(max_cells: u64, max_work: u64, max_entries: u64) -> Self {
        Self {
            max_cells,
            max_work,
            max_entries,
        }
    }

    /// Derives limits from the generic tick budget.
    ///
    /// The cell limit is the smaller of the work and output allowances, because
    /// one sampled cell costs both at least one work unit and one output record;
    /// the work limit follows the per-cell charge. A [`crate::TickBudget`]
    /// therefore never admits a disturbance field that would outgrow its own work
    /// or output allowance.
    #[must_use]
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let cells = if work_units < output_records {
            work_units as u64
        } else {
            output_records as u64
        };
        Self {
            max_cells: cells,
            max_work: (work_units as u64).saturating_mul(DISTURBANCE_WORK_PER_CELL),
            max_entries: output_records as u64,
        }
    }

    /// Admits a requirement, or reports the first dimension that overruns.
    ///
    /// # Errors
    ///
    /// Returns [`DisturbanceBudgetExceeded`] when any of the three dimensions is
    /// strictly larger than its limit.
    pub const fn admit(
        &self,
        required: DisturbanceRequirement,
    ) -> Result<(), DisturbanceBudgetExceeded> {
        if required.cells > self.max_cells {
            return Err(DisturbanceBudgetExceeded {
                dimension: DisturbanceBudgetDimension::Cells,
                required: required.cells,
                limit: self.max_cells,
            });
        }
        if required.work > self.max_work {
            return Err(DisturbanceBudgetExceeded {
                dimension: DisturbanceBudgetDimension::Work,
                required: required.work,
                limit: self.max_work,
            });
        }
        if required.entries > self.max_entries {
            return Err(DisturbanceBudgetExceeded {
                dimension: DisturbanceBudgetDimension::Entries,
                required: required.entries,
                limit: self.max_entries,
            });
        }
        Ok(())
    }
}

/// Disturbance layer sampled for one tick.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DisturbanceField {
    tick: u64,
    cycle_index: u64,
    events: Vec<DisturbanceEvent>,
    cells: Vec<DisturbanceCell>,
    requirement: DisturbanceRequirement,
}

impl DisturbanceField {
    /// Samples the layer for `tick` over `coordinates`.
    ///
    /// `coordinates` must be the cells the caller wants sampled; every cell is
    /// reported even when no event touches it, so a lookup never has to guess
    /// whether a miss means "unaffected" or "not sampled".
    #[must_use]
    pub fn build(config: DisturbanceConfig, tick: u64, coordinates: &[CellCoord]) -> Self {
        Self::assemble(config, tick, coordinates)
    }

    /// Samples the layer and admits its requirement against `budget`.
    ///
    /// # Errors
    ///
    /// Returns [`DisturbanceBudgetExceeded`] when the sampled field would outgrow
    /// the budget. The field is built before the admission because the number of
    /// emitted transitions depends on the sampled footprints, but nothing is
    /// written to the simulation before the admission succeeds.
    pub fn try_build(
        config: DisturbanceConfig,
        tick: u64,
        coordinates: &[CellCoord],
        budget: DisturbanceBudget,
    ) -> Result<Self, DisturbanceBudgetExceeded> {
        let field = Self::assemble(config, tick, coordinates);
        budget.admit(field.requirement)?;
        Ok(field)
    }

    fn assemble(config: DisturbanceConfig, tick: u64, coordinates: &[CellCoord]) -> Self {
        let cycle_ticks = config.cycle_ticks;
        let cycle_index = tick / cycle_ticks;
        let offset = tick % cycle_ticks;
        let mut events = Vec::new();
        for spec in config.events.iter() {
            if offset >= spec.start_tick_offset && offset < spec.end_tick_offset() {
                let start_tick = cycle_index
                    .saturating_mul(cycle_ticks)
                    .saturating_add(spec.start_tick_offset);
                events.push(DisturbanceEvent {
                    kind: spec.kind,
                    center: spec.center,
                    radius_cells: spec.radius_cells,
                    severity: spec.severity,
                    start_tick,
                    end_tick: start_tick.saturating_add(spec.duration),
                });
            }
        }
        events.sort_by_key(|event| (event.start_tick, event.kind, event.center));

        let mut cells = Vec::with_capacity(coordinates.len());
        let mut occurrences = 0u64;
        let mut entries = 0u64;
        for coord in coordinates {
            let (cell, examined) = sample_cell(config, tick, *coord);
            occurrences = occurrences.saturating_add(examined);
            if cell.removes_biomass() {
                entries = entries.saturating_add(1);
            }
            cells.push(cell);
        }
        cells.sort_by_key(|cell| cell.coord);

        let requirement = DisturbanceRequirement {
            cells: coordinates.len() as u64,
            work: (coordinates.len() as u64)
                .saturating_mul(DISTURBANCE_WORK_PER_CELL)
                .saturating_add(occurrences.saturating_mul(DISTURBANCE_WORK_PER_OCCURRENCE)),
            entries,
        };
        Self {
            tick,
            cycle_index,
            events,
            cells,
            requirement,
        }
    }

    /// Returns the sampled tick.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the index of the cycle the tick belongs to.
    #[must_use]
    pub const fn cycle_index(&self) -> u64 {
        self.cycle_index
    }

    /// Returns the occurrences that are active at the sampled tick.
    #[must_use]
    pub fn events(&self) -> &[DisturbanceEvent] {
        &self.events
    }

    /// Returns the sampled cells, ordered by coordinate.
    #[must_use]
    pub fn cells(&self) -> &[DisturbanceCell] {
        &self.cells
    }

    /// Returns the number of sampled cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Returns the requirement the sampling posed.
    #[must_use]
    pub const fn requirement(&self) -> DisturbanceRequirement {
        self.requirement
    }

    /// Returns the sample of `coord`, or `None` when the cell was not sampled.
    #[must_use]
    pub fn get(&self, coord: CellCoord) -> Option<DisturbanceCell> {
        self.cells
            .binary_search_by_key(&coord, |cell| cell.coord)
            .ok()
            .map(|index| self.cells[index])
    }

    /// Returns the coefficients of `coord`, neutral when the cell is unsampled.
    #[must_use]
    pub fn coefficients_at(&self, coord: CellCoord) -> DisturbanceCoefficients {
        match self.get(coord) {
            Some(cell) => cell.coefficients,
            None => DisturbanceCoefficients::NEUTRAL,
        }
    }

    /// Returns the runoff ratio of `coord`, identity when the cell is unsampled.
    #[must_use]
    pub fn runoff_at(&self, coord: CellCoord) -> WeatherRatio {
        self.coefficients_at(coord).runoff
    }

    /// Returns the ecology suitability scale of `coord`, neutral when unsampled.
    #[must_use]
    pub fn suitability_at(&self, coord: CellCoord) -> u16 {
        self.coefficients_at(coord).suitability
    }

    /// Returns the vegetation growth gate scale of `coord`, neutral when unsampled.
    #[must_use]
    pub fn growth_gate_at(&self, coord: CellCoord) -> u16 {
        self.coefficients_at(coord).growth_gate
    }

    /// Returns the decayed scar of `coord`, zero when the cell is unsampled.
    #[must_use]
    pub fn scar_at(&self, coord: CellCoord) -> u16 {
        match self.get(coord) {
            Some(cell) => cell.scar,
            None => 0,
        }
    }

    /// Returns `true` when no cell was sampled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// Applies the sampled disturbance to one ecological cell.
///
/// Returns `None` when the cell does not change this tick: a scar alone only
/// moves the coefficients, it never writes state. The kinds are applied in
/// [`DisturbanceKind`] order, each one reducing the biomass left by the previous
/// one, so the result is a fixed function of the sample and the cell.
#[must_use]
pub(crate) fn transition(sample: DisturbanceCell, cell: EcologyCell) -> Option<DisturbanceDelta> {
    let mut biomass = cell.biomass;
    let mut fertility = cell.fertility;
    let mut dominant = None;
    let mut dominant_share = 0u16;
    let mut index = 0;
    while index < DisturbanceKind::COUNT {
        let kind = kind_at(index);
        let share = sample.removal(kind);
        if share > 0 {
            let after = apply_coefficient(biomass, NEUTRAL_COEFFICIENT - share);
            let consumed = biomass.saturating_sub(after);
            let (burn_gain, ash_gain, deadwood_gain) = kind_nutrients(kind);
            let consumed_share = consumed_share(consumed, cell.capacity);
            let burn = apply_coefficient(u32::from(fertility), share_of(consumed_share, burn_gain));
            let addition = apply_coefficient(
                consumed.min(u32::from(NEUTRAL_COEFFICIENT)),
                ash_gain.saturating_add(deadwood_gain),
            );
            fertility = nutrient_after(fertility, burn, addition);
            biomass = after;
            if share > dominant_share {
                dominant_share = share;
                dominant = Some(kind);
            }
        }
        index += 1;
    }
    let kind = dominant?;
    let delta = DisturbanceDelta {
        coord: sample.coord,
        kind,
        before_biomass: cell.biomass,
        after_biomass: biomass,
        before_fertility: cell.fertility,
        after_fertility: fertility,
    };
    if delta.has_change() {
        Some(delta)
    } else {
        None
    }
}

/// Computes the transitions the sampled layer applies to `ecology`.
#[must_use]
pub(crate) fn transitions(
    field: &DisturbanceField,
    ecology: &EcologyField,
) -> Vec<DisturbanceDelta> {
    let mut output = Vec::new();
    for sample in &field.cells {
        if !sample.is_affected() {
            continue;
        }
        if let Some(current) = ecology.get(sample.coord)
            && let Some(delta) = transition(*sample, current)
        {
            output.push(delta);
        }
    }
    output
}

/// Computes the transitions the layer applies to a field whose cells the caller
/// supplies explicitly, which replay uses to rebuild a tick without mutating.
#[must_use]
pub(crate) fn planned_transitions<F>(field: &DisturbanceField, baseline: F) -> Vec<DisturbanceDelta>
where
    F: Fn(CellCoord) -> Option<EcologyCell>,
{
    let mut output = Vec::new();
    for sample in &field.cells {
        if !sample.is_affected() {
            continue;
        }
        if let Some(cell) = baseline(sample.coord)
            && let Some(delta) = transition(*sample, cell)
        {
            output.push(delta);
        }
    }
    output
}

/// Samples one cell and returns the sample plus the number of occurrences read.
fn sample_cell(config: DisturbanceConfig, tick: u64, coord: CellCoord) -> (DisturbanceCell, u64) {
    let cycle_ticks = config.cycle_ticks;
    let offset = tick % cycle_ticks;
    let mut occurrences = 0u64;
    let mut kinds = 0u8;
    let mut ignitions = 0u8;
    let mut active = 0u8;
    let mut removal = [0u16; DisturbanceKind::COUNT];
    let mut scars = [0u16; DisturbanceKind::COUNT];
    let mut scar = 0u16;
    let mut scar_age = NO_SCAR_AGE;
    for spec in config.events.iter() {
        if !spec.covers(coord) {
            continue;
        }
        occurrences = occurrences.saturating_add(1);
        let ignition = offset == spec.start_tick_offset;
        let in_window = offset >= spec.start_tick_offset && offset < spec.end_tick_offset();
        if in_window {
            active |= spec.kind.bit();
        }
        if ignition {
            ignitions |= spec.kind.bit();
        }
        if let Some(age) = occurrence_age(cycle_ticks, spec.start_tick_offset, tick)
            && age <= config.scar_ticks
        {
            let decayed = decay_severity(spec.severity, config.scar_ticks, age);
            let kind_index = spec.kind.index();
            if decayed > scars[kind_index] {
                scars[kind_index] = decayed;
            }
            kinds |= spec.kind.bit();
            if decayed > scar {
                scar = decayed;
            }
            if age < scar_age {
                scar_age = age;
            }
        }
        let share = match spec.kind {
            DisturbanceKind::Fire | DisturbanceKind::Windthrow => {
                if ignition {
                    spec.severity
                } else {
                    0
                }
            }
            DisturbanceKind::Infestation => {
                if in_window {
                    per_tick_share(spec.severity, spec.duration)
                } else {
                    0
                }
            }
        };
        if share > 0 {
            let kind_index = spec.kind.index();
            if share > removal[kind_index] {
                removal[kind_index] = share;
            }
            kinds |= spec.kind.bit();
        }
    }
    (
        DisturbanceCell {
            coord,
            kinds,
            ignitions,
            active,
            scar,
            scar_age,
            coefficients: coefficients_of(&scars),
            removal,
        },
        occurrences,
    )
}

/// Returns the age of the most recent occurrence ignited at or before `tick`.
fn occurrence_age(cycle_ticks: u64, start_offset: u64, tick: u64) -> Option<u32> {
    if tick < start_offset {
        return None;
    }
    let elapsed = tick - start_offset;
    let occurrence = elapsed / cycle_ticks;
    let age = elapsed - occurrence.saturating_mul(cycle_ticks);
    Some(age.min(u64::from(u32::MAX)) as u32)
}

/// Returns the severity a scar keeps `age` ticks after its occurrence.
///
/// The decay is linear and integer: the scar holds `severity` at age zero and
/// reaches zero only after `scar_ticks` have passed, so it never disappears
/// between two ticks and the derived growth gain rises by a fixed step.
fn decay_severity(severity: u16, scar_ticks: u32, age: u32) -> u16 {
    let span = u64::from(scar_ticks).saturating_add(1);
    let remaining = span.saturating_sub(u64::from(age));
    ((u64::from(severity) * remaining) / span) as u16
}

/// Returns the biomass share one infestation tick drains.
fn per_tick_share(severity: u16, duration: u64) -> u16 {
    let duration = if duration == 0 { 1 } else { duration };
    let share = u64::from(severity) / duration;
    let share = if share == 0 { 1 } else { share };
    if share > 65_534 {
        65_534
    } else {
        share as u16
    }
}

/// Returns the share of the capacity the transition consumed, in 0..=65535.
fn consumed_share(consumed: u32, capacity: u32) -> u32 {
    if capacity == 0 {
        return 0;
    }
    ((u64::from(consumed) * RATIO_SCALE) / u64::from(capacity)) as u32
}

/// Scales a 0..=65535 share by a 0..=65535 gain.
fn share_of(share: u32, gain: u16) -> u16 {
    ((u64::from(share) * u64::from(gain)) / RATIO_SCALE) as u16
}

/// Multiplies a value by a coefficient, saturating instead of truncating.
fn scale(value: u32, coefficient: u16) -> u16 {
    u16::try_from(apply_coefficient(value, coefficient)).unwrap_or(NEUTRAL_COEFFICIENT)
}

/// Combines the per-kind scars into the coefficients the other layers apply.
fn coefficients_of(scars: &[u16; DisturbanceKind::COUNT]) -> DisturbanceCoefficients {
    let mut coefficients = DisturbanceCoefficients::NEUTRAL;
    let mut index = 0;
    while index < DisturbanceKind::COUNT {
        let scar = scars[index];
        if scar > 0 {
            let (suitability_gain, growth_gain, runoff_gain) = kind_coefficients(kind_at(index));
            let suitability = NEUTRAL_COEFFICIENT - scale(u32::from(scar), suitability_gain);
            let growth = NEUTRAL_COEFFICIENT - scale(u32::from(scar), growth_gain);
            coefficients.suitability = scale(u32::from(coefficients.suitability), suitability);
            coefficients.growth_gate = scale(u32::from(coefficients.growth_gate), growth);
            let increase = scale(u32::from(scar), runoff_gain);
            let numerator = RATIO_SCALE.saturating_add(u64::from(increase));
            if let Some(ratio) = WeatherRatio::new(numerator, RATIO_SCALE) {
                coefficients.runoff = coefficients.runoff.compose(ratio);
            }
        }
        index += 1;
    }
    coefficients
}
