//! Deterministic snow pack and water phase (ice) layered on the atmosphere.
//!
//! The layer adds two pieces of state and four multiplicative couplings. It
//! draws no random number and reads no clock: the snow pack of a tick is a pure
//! integer function of the previous pack, the sampled climate and the stored
//! hydrology capacity, and the ice of a hydrology cell is a pure integer
//! function of its own liquid water, its own ice and the sampled temperature.
//!
//! # Units
//!
//! * Snow depth is stored in milli-millimetres, the same unit as
//!   [`ClimateCell::precipitation_mm`](crate::ClimateCell::precipitation_mm), so
//!   a length and a depth never need a unit conversion.
//! * The water equivalent of a depth is
//!   `apply_coefficient(depth, density_q16)`, and [`SNOW_DENSITY_Q16`] encodes
//!   the documented one-to-ten snow-to-water ratio: `10` units of depth hold
//!   `1` unit of water.
//! * Ice and liquid water share the water unit of
//!   [`HydrologyCell::water`](crate::HydrologyCell::water), so the phase identity
//!   `total = liquid + ice` is an identity over one unit system.
//!
//! # The identity guarantee
//!
//! Every coupling is a coefficient in `0..=65535` applied through
//! [`apply_coefficient`](crate::climate::apply_coefficient), whose
//! [`NEUTRAL_COEFFICIENT`] input is the exact identity. The coefficients are
//! derived from the *stored* depth and ice, and a zero depth or a zero ice
//! returns [`NEUTRAL_COEFFICIENT`] before any division happens. A world whose
//! snow is frozen and whose water never freezes therefore reproduces the world
//! without the layer bit for bit; the empty case is a structural fact of the
//! code, not an empirical observation.
//!
//! # Feed-forward discipline
//!
//! The snow phase runs before routing because melt water has to enter the water
//! that this tick routes, and it is a pure function of the climate and the
//! previous pack, so it cannot read a rate it steers. Erosion and growth read
//! the pack the tick started with, and routing, deposition and growth read the
//! ice the tick started with: the freeze phase itself runs at the *end* of the
//! tick, so the phase-to-flow feedback is delayed by exactly one tick, matching
//! the existing cover and climate delays.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::climate::{apply_coefficient, ClimateField, NEUTRAL_COEFFICIENT};
use crate::hydrology::HydrologyField;
use crate::types::{CellCoord, Region};

/// Depth produced by one unit of precipitation.
///
/// The documented snow-to-water ratio is one to ten, so ten units of depth hold
/// one unit of water. Melt inverts the ratio through [`SNOW_DENSITY_Q16`].
pub const SNOW_DEPTH_PER_PRECIPITATION: u32 = 10;

/// q16 density of freshly accumulated snow.
///
/// `apply_coefficient(depth, SNOW_DENSITY_Q16)` is the water equivalent of a
/// depth. The value is `65535 / 10`, i.e. the one-to-ten ratio above.
pub const SNOW_DENSITY_Q16: u16 = 6_553;

/// Default temperature below which precipitation accumulates as snow.
pub const SNOW_ACCUMULATE_BELOW_MDEG_C: i32 = 0;

/// Default temperature above which the pack melts.
///
/// The gap between this value and [`SNOW_ACCUMULATE_BELOW_MDEG_C`] is a
/// deliberate hysteresis window: between the two thresholds the pack neither
/// grows nor shrinks, so a temperature hovering at the freezing point cannot
/// oscillate the pack from tick to tick.
pub const SNOW_MELT_ABOVE_MDEG_C: i32 = 20_000;

/// Depth that melts per tick once the melt ramp is saturated, in milli-mm.
pub const SNOW_MELT_PER_TICK: u32 = 120_000;

/// Temperature span above the melt threshold over which melt ramps up.
pub const SNOW_MELT_SPAN_MDEG_C: i32 = 40_000;

/// Default maximum fractional erosion reduction of a fully protected pack.
pub const SNOW_PROTECTION_GAIN: u16 = 49_152;

/// Depth at which the erosion protection reaches its configured gain.
pub const SNOW_PROTECTION_DEPTH: u32 = 20_000;

/// Default maximum fractional growth reduction under a full pack.
pub const SNOW_SUITABILITY_GAIN: u16 = 32_768;

/// Depth at which the growth reduction reaches its configured gain.
pub const SNOW_SUITABILITY_DEPTH: u32 = 10_000;

/// Fraction of liquid water that freezes per tick below the freezing point.
pub const ICE_FREEZE_RATIO: u16 = 16_384;

/// Fraction of stored ice that thaws per tick above the thaw point.
pub const ICE_THAW_RATIO: u16 = 32_768;

/// Default maximum fractional drainage reduction of a fully iced cell.
pub const ICE_LOCK_GAIN: u16 = 32_768;

/// Default maximum fractional deposition increase of a fully iced cell.
pub const ICE_SETTLE_GAIN: u16 = 32_768;

/// Default maximum fractional growth reduction of a fully iced cell.
pub const ICE_SUITABILITY_GAIN: u16 = 32_768;

/// Default temperature at or below which liquid water freezes.
pub const ICE_FREEZE_BELOW_MDEG_C: i32 = 0;

/// Default temperature at or above which stored ice thaws.
pub const ICE_THAW_ABOVE_MDEG_C: i32 = 20_000;

/// Dimension of one cryosphere admission limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CryosphereBudgetDimension {
    /// Candidate cells the phase visits.
    Cells,
    /// Work units the phase charges.
    Work,
    /// Records the phase emits.
    Entries,
}

/// Admission limits a cryosphere phase can exceed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CryosphereBudgetExceeded {
    /// Dimension that rejected the phase.
    pub dimension: CryosphereBudgetDimension,
    /// Amount the phase needed.
    pub required: u64,
    /// Amount the budget admitted.
    pub limit: u64,
}

/// Admission limits of one cryosphere phase.
///
/// All three dimensions are admitted as a whole before any field is written, so
/// a phase that needs more than one limit is rejected without touching the
/// snow pack or the water field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CryosphereBudget {
    /// Maximum number of cells the phase visits.
    pub max_cells: u64,
    /// Maximum work units the phase charges.
    pub max_work: u64,
    /// Maximum number of records the phase emits.
    pub max_entries: u64,
}

impl CryosphereBudget {
    /// Creates explicit admission limits.
    pub const fn new(max_cells: u64, max_work: u64, max_entries: u64) -> Self {
        Self {
            max_cells,
            max_work,
            max_entries,
        }
    }

    /// Derives the three limits from a tick's work and output allowance.
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        Self {
            max_cells: work_units as u64,
            max_work: work_units as u64,
            max_entries: output_records as u64,
        }
    }

    /// Admits one requirement, or reports the first exceeded dimension.
    ///
    /// The dimensions are checked in [`CryosphereBudgetDimension`] order so a
    /// rejection is deterministic even when several limits are exceeded at once.
    pub const fn admit(
        &self,
        requirement: CryosphereRequirement,
    ) -> Result<(), CryosphereBudgetExceeded> {
        if requirement.cells > self.max_cells {
            return Err(CryosphereBudgetExceeded {
                dimension: CryosphereBudgetDimension::Cells,
                required: requirement.cells,
                limit: self.max_cells,
            });
        }
        if requirement.work > self.max_work {
            return Err(CryosphereBudgetExceeded {
                dimension: CryosphereBudgetDimension::Work,
                required: requirement.work,
                limit: self.max_work,
            });
        }
        if requirement.entries > self.max_entries {
            return Err(CryosphereBudgetExceeded {
                dimension: CryosphereBudgetDimension::Entries,
                required: requirement.entries,
                limit: self.max_entries,
            });
        }
        Ok(())
    }
}

/// Work one cryosphere phase of a tick needs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CryosphereRequirement {
    /// Candidate cells the phase visits.
    pub cells: u64,
    /// Work units the phase charges.
    pub work: u64,
    /// Records the phase emits.
    pub entries: u64,
}

impl CryosphereRequirement {
    /// The empty requirement.
    pub const ZERO: Self = Self {
        cells: 0,
        work: 0,
        entries: 0,
    };

    /// Creates a requirement from the three dimensions.
    pub const fn new(cells: u64, work: u64, entries: u64) -> Self {
        Self {
            cells,
            work,
            entries,
        }
    }

    /// Builds the requirement of a scan over `cells` sampled coordinates.
    pub const fn of_cells(cells: u64) -> Self {
        Self {
            cells,
            work: cells,
            entries: 0,
        }
    }
}

/// Integer snow parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SnowConfig {
    /// Temperature strictly below which positive precipitation accumulates.
    pub accumulate_below_mdeg_c: i32,
    /// Temperature strictly above which the pack melts.
    pub melt_above_mdeg_c: i32,
    /// Depth that melts per tick once the melt ramp is saturated.
    pub melt_per_tick: u32,
    /// Maximum fractional erosion reduction of a fully protected pack.
    pub protection_gain: u16,
    /// Maximum fractional growth reduction under a full pack.
    pub suitability_gain: u16,
}

impl SnowConfig {
    /// Creates snow parameters, rejecting an inverted hysteresis window.
    pub const fn new(
        accumulate_below_mdeg_c: i32,
        melt_above_mdeg_c: i32,
        melt_per_tick: u32,
    ) -> Option<Self> {
        if melt_above_mdeg_c < accumulate_below_mdeg_c {
            None
        } else {
            Some(Self {
                accumulate_below_mdeg_c,
                melt_above_mdeg_c,
                melt_per_tick,
                protection_gain: SNOW_PROTECTION_GAIN,
                suitability_gain: SNOW_SUITABILITY_GAIN,
            })
        }
    }

    /// Replaces the erosion and growth gains.
    pub const fn with_gains(mut self, protection_gain: u16, suitability_gain: u16) -> Self {
        self.protection_gain = protection_gain;
        self.suitability_gain = suitability_gain;
        self
    }

    /// Snow that never accumulates and never melts.
    ///
    /// The window is empty, so no cell ever leaves a zero depth and the pack is
    /// identically zero. Every coefficient the pack feeds is then
    /// [`NEUTRAL_COEFFICIENT`], which makes a world configured with this snow
    /// bit-identical to a world without a snow phase at all.
    pub const fn frozen() -> Self {
        Self {
            accumulate_below_mdeg_c: i32::MIN,
            melt_above_mdeg_c: i32::MAX,
            melt_per_tick: 0,
            protection_gain: 0,
            suitability_gain: 0,
        }
    }
}

impl Default for SnowConfig {
    fn default() -> Self {
        Self {
            accumulate_below_mdeg_c: SNOW_ACCUMULATE_BELOW_MDEG_C,
            melt_above_mdeg_c: SNOW_MELT_ABOVE_MDEG_C,
            melt_per_tick: SNOW_MELT_PER_TICK,
            protection_gain: SNOW_PROTECTION_GAIN,
            suitability_gain: SNOW_SUITABILITY_GAIN,
        }
    }
}

/// Integer water-phase parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IceConfig {
    /// Temperature at or below which liquid water freezes.
    pub freeze_below_mdeg_c: i32,
    /// Temperature at or above which stored ice thaws.
    pub thaw_above_mdeg_c: i32,
    /// Fraction of liquid water that freezes per tick.
    pub freeze_ratio: u16,
    /// Fraction of stored ice that thaws per tick.
    pub thaw_ratio: u16,
    /// Maximum fractional drainage reduction of a fully iced cell.
    pub lock_gain: u16,
    /// Maximum fractional deposition increase of a fully iced cell.
    pub settle_gain: u16,
    /// Maximum fractional growth reduction of a fully iced cell.
    pub suitability_gain: u16,
}

impl IceConfig {
    /// Creates water-phase parameters, rejecting an inverted hysteresis window.
    pub const fn new(
        freeze_below_mdeg_c: i32,
        thaw_above_mdeg_c: i32,
        freeze_ratio: u16,
        thaw_ratio: u16,
    ) -> Option<Self> {
        if thaw_above_mdeg_c < freeze_below_mdeg_c {
            None
        } else {
            Some(Self {
                freeze_below_mdeg_c,
                thaw_above_mdeg_c,
                freeze_ratio,
                thaw_ratio,
                lock_gain: ICE_LOCK_GAIN,
                settle_gain: ICE_SETTLE_GAIN,
                suitability_gain: ICE_SUITABILITY_GAIN,
            })
        }
    }

    /// Replaces the drainage, deposition and growth gains.
    pub const fn with_gains(
        mut self,
        lock_gain: u16,
        settle_gain: u16,
        suitability_gain: u16,
    ) -> Self {
        self.lock_gain = lock_gain;
        self.settle_gain = settle_gain;
        self.suitability_gain = suitability_gain;
        self
    }

    /// Water that never freezes and ice that never thaws.
    ///
    /// Both ratios are zero and both windows are empty, so no liquid turns into
    /// ice and the phase identity `total = liquid + ice` holds with a zero ice
    /// side. Every coefficient the phase feeds is [`NEUTRAL_COEFFICIENT`], which
    /// makes a world configured with this phase bit-identical to a world without
    /// a phase at all.
    pub const fn disabled() -> Self {
        Self {
            freeze_below_mdeg_c: i32::MIN,
            thaw_above_mdeg_c: i32::MAX,
            freeze_ratio: 0,
            thaw_ratio: 0,
            lock_gain: 0,
            settle_gain: 0,
            suitability_gain: 0,
        }
    }
}

impl Default for IceConfig {
    fn default() -> Self {
        Self {
            freeze_below_mdeg_c: ICE_FREEZE_BELOW_MDEG_C,
            thaw_above_mdeg_c: ICE_THAW_ABOVE_MDEG_C,
            freeze_ratio: ICE_FREEZE_RATIO,
            thaw_ratio: ICE_THAW_RATIO,
            lock_gain: ICE_LOCK_GAIN,
            settle_gain: ICE_SETTLE_GAIN,
            suitability_gain: ICE_SUITABILITY_GAIN,
        }
    }
}

/// Stored snow at one cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SnowCell {
    /// Coordinate of the pack.
    pub coord: CellCoord,
    /// Pack depth in milli-millimetres.
    pub depth_mm: u32,
    /// q16 density relating depth to water equivalent.
    pub density_q16: u16,
}

impl SnowCell {
    /// Creates a snow cell.
    pub const fn new(coord: CellCoord, depth_mm: u32, density_q16: u16) -> Self {
        Self {
            coord,
            depth_mm,
            density_q16,
        }
    }

    /// Water equivalent of the stored depth.
    pub fn water_equivalent(self) -> u32 {
        apply_coefficient(self.depth_mm, self.density_q16)
    }
}

/// One applied snow transition.
///
/// The record is part of [`SimulationDelta`](crate::SimulationDelta), so a
/// receiver replays the stored pack transition instead of re-deriving it, and a
/// reversal restores the exact pre-tick depth.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SnowDelta {
    /// Coordinate of the pack.
    pub coord: CellCoord,
    /// Depth before the tick.
    pub before_depth_mm: u32,
    /// Depth after the tick.
    pub after_depth_mm: u32,
    /// Depth added by this tick's precipitation.
    pub accumulated_mm: u32,
    /// Depth removed by this tick's melt.
    pub melted_mm: u32,
    /// Water released into the hydrology cell by the melt.
    pub melt_water: u32,
}

/// Planned snow transitions of one tick.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SnowPlan {
    /// Transitions in stable coordinate order.
    pub entries: Vec<SnowDelta>,
    /// Admission requirement of the phase that produced the plan.
    pub requirement: CryosphereRequirement,
}

impl SnowPlan {
    /// Total depth accumulated by the plan.
    pub fn accumulated_mm(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::from(entry.accumulated_mm))
        })
    }

    /// Total depth melted by the plan.
    pub fn melted_mm(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::from(entry.melted_mm))
        })
    }

    /// Total water the plan releases into the hydrology field.
    pub fn melt_water(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::from(entry.melt_water))
        })
    }

    /// Whether the plan changes no cell.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Sparse snow pack of the world.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnowField {
    config: SnowConfig,
    cells: BTreeMap<CellCoord, SnowCell>,
}

impl SnowField {
    /// Creates an empty pack governed by `config`.
    pub const fn new(config: SnowConfig) -> Self {
        Self {
            config,
            cells: BTreeMap::new(),
        }
    }

    /// Creates an empty pack whose snow never accumulates.
    pub const fn frozen() -> Self {
        Self::new(SnowConfig::frozen())
    }

    /// Returns the governing parameters.
    pub const fn config(&self) -> SnowConfig {
        self.config
    }

    /// Returns the stored cell at `coord`.
    pub fn get(&self, coord: CellCoord) -> Option<SnowCell> {
        self.cells.get(&coord).copied()
    }

    /// Inserts or replaces a snow cell, dropping a zero-depth cell.
    pub fn set(&mut self, cell: SnowCell) {
        if cell.depth_mm == 0 {
            self.cells.remove(&cell.coord);
        } else {
            self.cells.insert(cell.coord, cell);
        }
    }

    /// Returns the stored depth at `coord`, or zero.
    pub fn depth_at(&self, coord: CellCoord) -> u32 {
        match self.cells.get(&coord) {
            Some(cell) => cell.depth_mm,
            None => 0,
        }
    }

    /// Returns coordinates in stable map order, optionally clipped to a region.
    pub fn coordinates(&self, region: Option<Region>) -> Vec<CellCoord> {
        self.cells
            .keys()
            .copied()
            .filter(|coord| region.is_none_or(|bounds| bounds.contains(*coord)))
            .collect()
    }

    /// Number of cells holding a non-zero pack.
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Whether the pack is empty.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Total stored depth of the whole pack.
    pub fn total_depth_mm(&self) -> u64 {
        self.cells.values().fold(0u64, |total, cell| {
            total.saturating_add(u64::from(cell.depth_mm))
        })
    }

    /// Total water equivalent of the whole pack.
    pub fn total_water_equivalent(&self) -> u64 {
        self.cells.values().fold(0u64, |total, cell| {
            total.saturating_add(u64::from(cell.water_equivalent()))
        })
    }

    /// Erosion coefficient of the pack at `coord`.
    ///
    /// A zero depth returns [`NEUTRAL_COEFFICIENT`] before any division, so a
    /// cell without a pack keeps the uncoupled erosion rate exactly.
    pub fn protection_at(&self, coord: CellCoord) -> u16 {
        snow_protection(self.depth_at(coord), self.config.protection_gain)
    }

    /// Growth coefficient of the pack at `coord`.
    ///
    /// A zero depth returns [`NEUTRAL_COEFFICIENT`] before any division.
    pub fn suitability_at(&self, coord: CellCoord) -> u16 {
        snow_suitability(self.depth_at(coord), self.config.suitability_gain)
    }

    /// Applies one planned transition set.
    pub fn apply(&mut self, plan: &SnowPlan) {
        for entry in &plan.entries {
            self.set(SnowCell::new(
                entry.coord,
                entry.after_depth_mm,
                SNOW_DENSITY_Q16,
            ));
        }
    }
}

impl Default for SnowField {
    fn default() -> Self {
        Self::frozen()
    }
}

/// One applied water-phase transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IceDelta {
    /// Coordinate of the hydrology cell.
    pub coord: CellCoord,
    /// Liquid water before the tick.
    pub before_water: u32,
    /// Liquid water after the tick.
    pub after_water: u32,
    /// Ice before the tick.
    pub before_ice: u32,
    /// Ice after the tick.
    pub after_ice: u32,
    /// Liquid water that froze this tick.
    pub frozen: u32,
    /// Ice that thawed this tick.
    pub thawed: u32,
}

impl IceDelta {
    /// Change of the liquid side.
    pub const fn water_change(self) -> i64 {
        (self.after_water as i64) - (self.before_water as i64)
    }

    /// Change of the frozen side.
    pub const fn ice_change(self) -> i64 {
        (self.after_ice as i64) - (self.before_ice as i64)
    }
}

/// Planned water-phase transitions of one tick.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IcePlan {
    /// Transitions in stable coordinate order.
    pub entries: Vec<IceDelta>,
    /// Admission requirement of the phase that produced the plan.
    pub requirement: CryosphereRequirement,
}

impl IcePlan {
    /// Total liquid water frozen by the plan.
    pub fn frozen(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::from(entry.frozen))
        })
    }

    /// Total ice thawed by the plan.
    pub fn thawed(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::from(entry.thawed))
        })
    }

    /// Whether the plan changes no cell.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Coefficient that reduces a depth-driven rate.
///
/// Returns [`NEUTRAL_COEFFICIENT`] for a zero depth, so no division ever scales
/// the uncoupled rate.
fn depth_coefficient(depth_mm: u32, reference_mm: u32, gain: u16) -> u16 {
    if depth_mm == 0 || reference_mm == 0 || gain == 0 {
        return NEUTRAL_COEFFICIENT;
    }
    let clamped = depth_mm.min(reference_mm);
    let share = (u64::from(clamped) * u64::from(NEUTRAL_COEFFICIENT) / u64::from(reference_mm))
        .min(u64::from(NEUTRAL_COEFFICIENT));
    let reduction = (share * u64::from(gain) / u64::from(NEUTRAL_COEFFICIENT))
        .min(u64::from(NEUTRAL_COEFFICIENT));
    NEUTRAL_COEFFICIENT - reduction as u16
}

/// Erosion coefficient of a snow depth.
///
/// This is the same value [`SnowField::protection_at`] returns, exposed for a
/// caller that holds a planned depth instead of a stored pack, such as a replay
/// validating the erosion of the tick that produced the depth. A zero depth is
/// the exact identity.
pub fn snow_protection(depth_mm: u32, gain: u16) -> u16 {
    depth_coefficient(depth_mm, SNOW_PROTECTION_DEPTH, gain)
}

/// Growth coefficient of a snow depth.
///
/// This is the same value [`SnowField::suitability_at`] returns, exposed for a
/// caller holding a planned depth. A zero depth is the exact identity.
pub fn snow_suitability(depth_mm: u32, gain: u16) -> u16 {
    depth_coefficient(depth_mm, SNOW_SUITABILITY_DEPTH, gain)
}

/// Ice share of the total water of a cell, in `0..=65535`.
///
/// A cell without water and without ice reports zero, which is also the value a
/// liquid cell reports. The share is the only quantity the phase couplings read,
/// so a zero ice side makes every coupling the exact identity.
pub fn ice_coverage(water: u32, ice: u32) -> u16 {
    let total = u64::from(water).saturating_add(u64::from(ice));
    if total == 0 || ice == 0 {
        return 0;
    }
    (u64::from(ice) * u64::from(NEUTRAL_COEFFICIENT) / total).min(u64::from(NEUTRAL_COEFFICIENT))
        as u16
}

/// Drainage coefficient of a partly frozen cell.
///
/// Ice locks the surface, so the routed share shrinks towards
/// `NEUTRAL_COEFFICIENT - lock_gain`. A cell without ice returns
/// [`NEUTRAL_COEFFICIENT`] before any division.
pub fn drain_coefficient(water: u32, ice: u32, lock_gain: u16) -> u16 {
    if ice == 0 || lock_gain == 0 {
        return NEUTRAL_COEFFICIENT;
    }
    let coverage = ice_coverage(water, ice);
    let locked = apply_coefficient(u32::from(coverage), lock_gain).min(u32::from(lock_gain));
    NEUTRAL_COEFFICIENT - locked as u16
}

/// Settle ratio of a receiving cell under ice cover.
///
/// Ice lowers the carrying capacity, so the deposition share grows towards
/// `settle_ratio + settle_ratio * gain / 65535`, clamped to `65535`. A cell
/// without ice returns `settle_ratio` untouched, which is the identity of the
/// open-surface rule.
pub fn settle_ratio_with_ice(settle_ratio: u16, coverage: u16, gain: u16) -> u16 {
    if coverage == 0 || gain == 0 {
        return settle_ratio;
    }
    // The boost is the share of the gain a partly covered cell admits, and the
    // extra settle is the same share of the ratio it would otherwise use.
    let boost = u64::from(coverage) * u64::from(gain) / u64::from(NEUTRAL_COEFFICIENT);
    let extra = u64::from(settle_ratio) * boost / u64::from(NEUTRAL_COEFFICIENT);
    let total = u64::from(settle_ratio).saturating_add(extra);
    total.min(u64::from(u16::MAX)) as u16
}

/// Growth coefficient of a partly frozen cell.
///
/// A cell without ice returns [`NEUTRAL_COEFFICIENT`].
pub fn ice_suitability_at(water: u32, ice: u32, gain: u16) -> u16 {
    if ice == 0 || gain == 0 {
        return NEUTRAL_COEFFICIENT;
    }
    let coverage = ice_coverage(water, ice);
    let reduction = apply_coefficient(u32::from(coverage), gain).min(u32::from(gain));
    NEUTRAL_COEFFICIENT - reduction as u16
}

/// Plans the snow transitions of `tick` without mutating any field.
///
/// The plan visits the sampled climate domain in stable order. A cell whose
/// temperature is strictly below the accumulation threshold turns its whole
/// precipitation into depth; a cell strictly above the melt threshold releases
/// a temperature-ramped depth back into water; between the two thresholds the
/// pack holds still. Melt is bounded by the water capacity left in the
/// hydrology cell, so the melt water always fits and a cell without a hydrology
/// cell never melts.
pub fn plan_snow(
    config: SnowConfig,
    climate: &ClimateField,
    previous: &SnowField,
    hydrology: &HydrologyField,
    region: Option<Region>,
) -> SnowPlan {
    let mut entries = Vec::new();
    let mut visited = 0u64;
    for cell in climate.cells() {
        if let Some(bounds) = region
            && !bounds.contains(cell.coord)
        {
            continue;
        }
        visited = visited.saturating_add(1);
        let before = previous.depth_at(cell.coord);
        let mut depth = before;
        let mut accumulated = 0u32;
        if cell.temperature_mdeg_c < config.accumulate_below_mdeg_c && cell.precipitation_mm > 0 {
            accumulated = cell
                .precipitation_mm
                .saturating_mul(SNOW_DEPTH_PER_PRECIPITATION);
            depth = depth.saturating_add(accumulated);
        }
        let mut melted = 0u32;
        let mut melt_water = 0u32;
        if cell.temperature_mdeg_c > config.melt_above_mdeg_c && depth > 0 {
            let span = u32::try_from(cell.temperature_mdeg_c - config.melt_above_mdeg_c)
                .unwrap_or(u32::MAX)
                .min(SNOW_MELT_SPAN_MDEG_C as u32);
            let ramp = (u64::from(span) * u64::from(NEUTRAL_COEFFICIENT)
                / u64::from(SNOW_MELT_SPAN_MDEG_C as u32))
            .min(u64::from(NEUTRAL_COEFFICIENT)) as u16;
            let planned = apply_coefficient(config.melt_per_tick, ramp);
            let meltable = planned.min(depth);
            let headroom = match hydrology.get(cell.coord) {
                Some(cell) => cell.capacity.saturating_sub(cell.water),
                None => 0,
            };
            let capacity_depth = depth_for_water(headroom);
            melted = meltable.min(capacity_depth);
            melt_water = apply_coefficient(melted, SNOW_DENSITY_Q16);
            depth -= melted;
        }
        if depth == before && accumulated == 0 && melted == 0 {
            continue;
        }
        entries.push(SnowDelta {
            coord: cell.coord,
            before_depth_mm: before,
            after_depth_mm: depth,
            accumulated_mm: accumulated,
            melted_mm: melted,
            melt_water,
        });
    }
    SnowPlan {
        requirement: CryosphereRequirement::new(visited, visited, entries.len() as u64),
        entries,
    }
}

/// Deepest pack whose water equivalent fits in `water` units.
///
/// The inverse of [`SNOW_DENSITY_Q16`]: a depth of at most
/// `water * 65535 / density` holds at most `water` units of water, because
/// [`apply_coefficient`] floors.
fn depth_for_water(water: u32) -> u32 {
    if water == 0 {
        return 0;
    }
    let depth = u64::from(water) * u64::from(NEUTRAL_COEFFICIENT) / u64::from(SNOW_DENSITY_Q16);
    depth.min(u64::from(u32::MAX)) as u32
}

/// Plans the water-phase transitions of `tick` without mutating any field.
///
/// Freezing only touches cells at or below the freeze threshold, thawing only
/// cells at or above the thaw threshold, and the gap between the two keeps a
/// cell from oscillating. Both directions clamp to the available water or ice on
/// their own side of the identity, so `water + ice` is preserved by every entry.
pub fn plan_ice(
    config: IceConfig,
    climate: &ClimateField,
    hydrology: &HydrologyField,
    region: Option<Region>,
) -> IcePlan {
    let mut entries = Vec::new();
    let mut visited = 0u64;
    for coord in hydrology.coordinates(region) {
        visited = visited.saturating_add(1);
        let Some(cell) = hydrology.get(coord) else {
            continue;
        };
        if cell.water == 0 && cell.ice == 0 {
            continue;
        }
        let Some(sample) = climate.get(coord) else {
            continue;
        };
        let mut water = cell.water;
        let mut ice = cell.ice;
        let mut frozen = 0u32;
        let mut thawed = 0u32;
        if sample.temperature_mdeg_c <= config.freeze_below_mdeg_c && water > 0 {
            frozen = apply_coefficient(water, config.freeze_ratio).min(water);
            water -= frozen;
            ice = ice.saturating_add(frozen);
        }
        if sample.temperature_mdeg_c >= config.thaw_above_mdeg_c && ice > 0 {
            let wanted = apply_coefficient(ice, config.thaw_ratio).min(ice);
            let headroom = cell.capacity.saturating_sub(water);
            thawed = wanted.min(headroom);
            ice -= thawed;
            water = water.saturating_add(thawed);
        }
        if frozen == 0 && thawed == 0 {
            continue;
        }
        entries.push(IceDelta {
            coord,
            before_water: cell.water,
            after_water: water,
            before_ice: cell.ice,
            after_ice: ice,
            frozen,
            thawed,
        });
    }
    IcePlan {
        requirement: CryosphereRequirement::new(visited, visited, entries.len() as u64),
        entries,
    }
}

/// Applies one planned water-phase transition set.
pub fn apply_ice(plan: &IcePlan, hydrology: &mut HydrologyField) {
    for entry in &plan.entries {
        if let Some(cell) = hydrology.cells_mut().get_mut(&entry.coord) {
            cell.water = entry.after_water;
            cell.ice = entry.after_ice;
        }
    }
}

/// Report of the snow phase of one tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SnowReport {
    /// Cells holding a non-zero pack after the tick.
    pub cells: u64,
    /// Depth accumulated by this tick.
    pub accumulated_mm: u64,
    /// Depth melted by this tick.
    pub melted_mm: u64,
    /// Water the melt released into the hydrology field.
    pub melt_water: u64,
    /// Total stored depth after the tick.
    pub depth_mm: u64,
    /// Total water equivalent stored after the tick.
    pub water_equivalent: u64,
    /// Admission requirement of the phase.
    pub requirement: CryosphereRequirement,
}

/// Report of the water-phase section of one tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IceReport {
    /// Cells holding a non-zero ice side after the tick.
    pub cells: u64,
    /// Liquid water frozen by this tick.
    pub frozen: u64,
    /// Ice thawed by this tick.
    pub thawed: u64,
    /// Total stored ice after the tick.
    pub ice_total: u64,
    /// Total stored liquid water after the tick.
    pub liquid_total: u64,
    /// Admission requirement of the phase.
    pub requirement: CryosphereRequirement,
}

impl IceReport {
    /// Total water of the field, `liquid + ice`.
    pub const fn total_water(&self) -> u64 {
        self.liquid_total.saturating_add(self.ice_total)
    }
}

/// Builds the snow report of one completed phase.
pub fn snow_report(field: &SnowField, plan: &SnowPlan) -> SnowReport {
    SnowReport {
        cells: field.cell_count() as u64,
        accumulated_mm: plan.accumulated_mm(),
        melted_mm: plan.melted_mm(),
        melt_water: plan.melt_water(),
        depth_mm: field.total_depth_mm(),
        water_equivalent: field.total_water_equivalent(),
        requirement: plan.requirement,
    }
}

/// Builds the water-phase report of one completed phase.
pub fn ice_report(hydrology: &HydrologyField, plan: &IcePlan) -> IceReport {
    let mut cells = 0u64;
    let mut ice_total = 0u64;
    let mut liquid_total = 0u64;
    for coord in hydrology.coordinates(None) {
        let Some(cell) = hydrology.get(coord) else {
            continue;
        };
        if cell.ice > 0 {
            cells = cells.saturating_add(1);
        }
        ice_total = ice_total.saturating_add(u64::from(cell.ice));
        liquid_total = liquid_total.saturating_add(u64::from(cell.water));
    }
    IceReport {
        cells,
        frozen: plan.frozen(),
        thawed: plan.thawed(),
        ice_total,
        liquid_total,
        requirement: plan.requirement,
    }
}
