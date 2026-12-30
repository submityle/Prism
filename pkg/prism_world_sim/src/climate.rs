//! Deterministic integer climate field for the coupled world simulation.
//!
//! The field is a pure function of the world coordinate, the explicit tick and
//! a [`ClimateConfig`]: it never reads a clock, a random source or any mutable
//! simulation state. Two runs with the same configuration therefore produce
//! bit-identical temperatures, precipitation amounts and coupling coefficients,
//! and the climate of a replayed tick is identical to the climate the sender
//! observed.
//!
//! Because the samples depend on nothing but `(tick, coord, config)`, folding
//! the field into routing, erosion and vegetation growth can only ever be a
//! feed-forward term: the climate of one tick cannot observe the biology of the
//! same tick, so the integer feedback loop that already forces the cover
//! coupling to lag by one tick cannot reappear here.
//!
//! All quantities are fixed point integers:
//!
//! * temperature is milli-degrees Celsius (`28_000` is `28.000 °C`),
//! * precipitation is milli-millimetres per tick (`1_000` is `1 mm`),
//! * coupling coefficients are shares in `0..=65_535`, where
//!   [`NEUTRAL_COEFFICIENT`] means "admit the whole baseline rate".

use alloc::vec::Vec;

use crate::types::CellCoord;

/// One complete annual cycle of the season phase, in milli-degrees.
///
/// A phase enters this range by wrapping modulo this period, so phase `0` and
/// phase `360_000` describe the same instant of the year.
pub const ANNUAL_PHASE_MDEG: u32 = 360_000;

/// Coefficient that admits the whole baseline rate, i.e. `1.0` in fixed point.
///
/// Every climate coefficient is applied as
/// `value * coefficient / NEUTRAL_COEFFICIENT`, which is exact and equal to
/// `value` for this constant. A climate whose gains are all zero therefore
/// reproduces the uncoupled baseline bit for bit.
pub const NEUTRAL_COEFFICIENT: u16 = 65_535;

/// Work units charged for evaluating the season phase of one tick.
pub const CLIMATE_SEASON_WORK: u64 = 1;

/// Work units charged per sampled climate cell.
pub const CLIMATE_WORK_PER_CELL: u64 = 4;

/// Latitude of a pole, in milli-degrees.
const LATITUDE_LIMIT_MDEG: i64 = 90_000;

/// Largest sampled distance from sea level, in metres.
const ALTITUDE_LIMIT_M: i64 = 10_000;

/// Fixed point one, used by the trigonometric evaluation.
const COSINE_ONE: i64 = 1_000_000;

/// Mean annual temperature at the equator, in milli-degrees Celsius.
const MEAN_EQUATOR_MDEG_C: i64 = 28_000;

/// Mean annual temperature at a pole, in milli-degrees Celsius.
const MEAN_POLAR_MDEG_C: i64 = -30_000;

/// Temperature lost per kilometre of altitude, in milli-degrees Celsius.
const LAPSE_MDEG_C_PER_KM: i64 = 6_500;

/// Peak seasonal excursion at a pole, in milli-degrees Celsius.
const SEASONAL_AMPLITUDE_MDEG_C: i64 = 15_000;

/// Lowest precipitation admitted for a warm, wet climate, as a share.
const RUNOFF_MIN: u16 = 26_214;

/// Precipitation at which [`RUNOFF_MIN`] is reached, in milli-millimetres.
const RUNOFF_REFERENCE_MM: u32 = 9_000;

/// Erosion share at and below [`ERODIBILITY_COLD_MDEG_C`].
const ERODIBILITY_MIN: u16 = 6_553;

/// Temperature at which erosion reaches [`ERODIBILITY_MIN`].
const ERODIBILITY_COLD_MDEG_C: i32 = -10_000;

/// Temperature at and above which the climate admits the whole erosion rate.
const ERODIBILITY_WARM_MDEG_C: i32 = 10_000;

/// Temperature of the widest vegetation window, in milli-degrees Celsius.
const SUITABILITY_OPTIMUM_MDEG_C: i32 = 20_000;

/// Half width of the vegetation temperature window.
const SUITABILITY_SPAN_MDEG_C: i32 = 30_000;

/// Precipitation at which vegetation growth is fully water-saturated.
const SUITABILITY_PRECIPITATION_MM: u32 = 6_000;

/// Precipitation lost per 100 metres of altitude, in milli-millimetres.
const PRECIPITATION_DRYING_MM_PER_100M: u32 = 1_000;

/// Meteorological season of the northern hemisphere.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Season {
    /// Phase `0..90_000`: the northern hemisphere is at its warmest.
    Summer,
    /// Phase `90_000..180_000`: cooling towards the winter solstice.
    Autumn,
    /// Phase `180_000..270_000`: the northern hemisphere is at its coldest.
    Winter,
    /// Phase `270_000..360_000`: warming towards the summer solstice.
    Spring,
}

impl Season {
    /// Season a wrapped phase belongs to.
    #[must_use]
    pub const fn of_phase(phase_mdeg: u32) -> Self {
        match (phase_mdeg % ANNUAL_PHASE_MDEG) / 90_000 {
            0 => Self::Summer,
            1 => Self::Autumn,
            2 => Self::Winter,
            _ => Self::Spring,
        }
    }

    /// Stable index of the season, `0` for summer through `3` for spring.
    #[must_use]
    pub const fn index(self) -> u8 {
        match self {
            Self::Summer => 0,
            Self::Autumn => 1,
            Self::Winter => 2,
            Self::Spring => 3,
        }
    }
}

/// Parameters of the deterministic climate field.
///
/// The geometry turns world coordinates into a latitude and an altitude; the
/// phase step turns the explicit tick into a season; the gains decide how much
/// of each climate signal reaches the simulation. A gain of `0` keeps that
/// signal out of the tick entirely, exact to the bit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClimateConfig {
    /// Phase advance per tick, in milli-degrees. Zero freezes the season.
    pub phase_step_mdeg: u32,
    /// Latitude gained per `+1` on the `z` axis, in milli-degrees.
    pub latitude_per_cell_mdeg: i32,
    /// Altitude gained per `+1` on the `y` axis, in metres.
    pub meters_per_cell: i32,
    /// `y` layer that maps to sea level.
    pub sea_level_y: i32,
    /// How much precipitation reaches runoff, as a gain in `0..=65_535`.
    pub runoff_gain: u16,
    /// How much temperature reaches the erosion rate, as a gain.
    pub erodibility_gain: u16,
    /// How much temperature and precipitation reach vegetation growth.
    pub suitability_gain: u16,
}

impl ClimateConfig {
    /// Creates a climate geometry with every coupling gain switched off.
    ///
    /// Returns `None` when the per-cell latitude step exceeds a pole, the
    /// per-cell altitude step exceeds the sampled altitude window, or the phase
    /// step is longer than a full year, because such a configuration would make
    /// the clamps dominate and destroy the documented monotonicity.
    #[must_use]
    pub const fn new(
        phase_step_mdeg: u32,
        latitude_per_cell_mdeg: i32,
        meters_per_cell: i32,
        sea_level_y: i32,
    ) -> Option<Self> {
        if phase_step_mdeg > ANNUAL_PHASE_MDEG {
            return None;
        }
        if latitude_per_cell_mdeg.unsigned_abs() > LATITUDE_LIMIT_MDEG as u32 {
            return None;
        }
        if meters_per_cell.unsigned_abs() > ALTITUDE_LIMIT_M as u32 {
            return None;
        }
        Some(Self {
            phase_step_mdeg,
            latitude_per_cell_mdeg,
            meters_per_cell,
            sea_level_y,
            runoff_gain: 0,
            erodibility_gain: 0,
            suitability_gain: 0,
        })
    }

    /// Replaces the three coupling gains.
    #[must_use]
    pub const fn with_gains(mut self, runoff: u16, erodibility: u16, suitability: u16) -> Self {
        self.runoff_gain = runoff;
        self.erodibility_gain = erodibility;
        self.suitability_gain = suitability;
        self
    }

    /// Replaces the phase advance per tick, in milli-degrees.
    #[must_use]
    pub const fn with_phase_step(mut self, phase_step_mdeg: u32) -> Self {
        self.phase_step_mdeg = phase_step_mdeg;
        self
    }

    /// A climate that never changes and never couples: one constant season.
    ///
    /// This is the configuration that must leave a simulation bit-identical to
    /// the same simulation without any climate at all.
    #[must_use]
    pub const fn frozen() -> Self {
        Self {
            phase_step_mdeg: 0,
            latitude_per_cell_mdeg: 1_000,
            meters_per_cell: 100,
            sea_level_y: 0,
            runoff_gain: 0,
            erodibility_gain: 0,
            suitability_gain: 0,
        }
    }
}

impl Default for ClimateConfig {
    fn default() -> Self {
        Self {
            phase_step_mdeg: 1_000,
            latitude_per_cell_mdeg: 1_000,
            meters_per_cell: 100,
            sea_level_y: 0,
            runoff_gain: 0,
            erodibility_gain: 0,
            suitability_gain: 0,
        }
    }
}

/// Phase of a given tick, in milli-degrees within `0..ANNUAL_PHASE_MDEG`.
///
/// The conversion is the only clock of the climate: it depends on nothing but
/// the explicit tick counter and the configured step, so it is a pure function
/// and wraps exactly once per `ANNUAL_PHASE_MDEG / phase_step_mdeg` ticks.
#[must_use]
pub fn phase_for_tick(config: &ClimateConfig, tick: u64) -> u32 {
    let period = u128::from(ANNUAL_PHASE_MDEG);
    ((u128::from(tick) * u128::from(config.phase_step_mdeg)) % period) as u32
}

/// Evaluates the annual cosine of a phase, in `-1_000_000..=1_000_000`.
///
/// The phase is reduced modulo [`ANNUAL_PHASE_MDEG`] first, so
/// `annual_cosine(p) == annual_cosine(p + ANNUAL_PHASE_MDEG)` for every `p` and
/// the yearly wrap is exact rather than approximately continuous. The reduced
/// quadrant is evaluated by an integer Taylor series with six terms, which
/// bounds the truncation error by one unit and makes the result `1`-Lipschitz
/// up to rounding: advancing the phase by `s` milli-degrees changes the value
/// by at most `ceil(s * PI / 180_000)` plus two units.
#[must_use]
pub fn annual_cosine(phase_mdeg: u32) -> i64 {
    let mut phase = i64::from(phase_mdeg % ANNUAL_PHASE_MDEG);
    let mut sign = 1i64;
    if phase >= 180_000 {
        // cos(x + PI) = -cos(x).
        phase -= 180_000;
        sign = -1;
    }
    if phase > 90_000 {
        // cos(x) = -cos(PI - x) folds the second quadrant onto the first.
        phase = 180_000 - phase;
        sign = -sign;
    }
    // Phase in milli-degrees to radians in microradians: PI / 180_000 rad per
    // milli-degree is 17.45329 microradians.
    let radians = phase * 1_745_329 / 100_000;
    let squared = radians * radians / COSINE_ONE;
    let mut term = COSINE_ONE;
    let mut sum = COSINE_ONE;
    let mut index = 1i64;
    while index <= 6 {
        let divisor = (2 * index - 1) * (2 * index) * COSINE_ONE;
        term = -(term * squared / divisor);
        sum += term;
        index += 1;
    }
    (sign * sum).clamp(-COSINE_ONE, COSINE_ONE)
}

/// Fixed-point requirement of one climate phase, before any write.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ClimateRequirement {
    /// Number of climate cells that must be sampled.
    pub cells: u64,
    /// Work units the sampling charges.
    pub work: u64,
    /// Report entries the sampling emits.
    pub entries: u64,
}

impl ClimateRequirement {
    /// Requirement of a phase that samples nothing and charges nothing.
    pub const ZERO: Self = Self {
        cells: 0,
        work: 0,
        entries: 0,
    };

    /// Requirement of sampling `cells` distinct coordinates.
    ///
    /// A phase always charges the season evaluation once plus a fixed cost per
    /// sampled cell, and emits exactly one entry per cell.
    #[must_use]
    pub const fn of_cells(cells: u64) -> Self {
        Self {
            cells,
            work: CLIMATE_SEASON_WORK.saturating_add(cells.saturating_mul(CLIMATE_WORK_PER_CELL)),
            entries: cells,
        }
    }
}

/// Dimension of a climate budget that a phase overran.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ClimateBudgetDimension {
    /// Distinct climate cells.
    Cells,
    /// Climate work units.
    Work,
    /// Climate report entries.
    Entries,
}

/// A climate phase that does not fit its budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClimateBudgetExceeded {
    /// Dimension that overflowed.
    pub dimension: ClimateBudgetDimension,
    /// Units the phase would have needed.
    pub required: u64,
    /// Units the budget allows.
    pub limit: u64,
}

/// Fail-closed limits for one climate phase.
///
/// All three dimensions are checked, in the order cells, work and entries, and
/// the first overrun aborts the tick before a single field is written. The
/// limits are checked independently on purpose: a domain can stay under the
/// cell limit while its entry count is already unbounded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClimateBudget {
    /// Largest number of sampled cells.
    pub max_cells: u64,
    /// Largest number of climate work units.
    pub max_work: u64,
    /// Largest number of report entries.
    pub max_entries: u64,
}

impl ClimateBudget {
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
    /// one sampled cell costs both one work unit and one report entry; the work
    /// limit follows the same per-cell charge the phase reports; the entry limit
    /// follows the output-records limit. A [`crate::TickBudget`] therefore never
    /// admits a climate that would outgrow its own work or output allowance.
    #[must_use]
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let cells = if work_units < output_records {
            work_units as u64
        } else {
            output_records as u64
        };
        Self {
            max_cells: cells,
            max_work: CLIMATE_SEASON_WORK
                .saturating_add((work_units as u64).saturating_mul(CLIMATE_WORK_PER_CELL)),
            max_entries: output_records as u64,
        }
    }

    /// Admits a requirement, or reports the first dimension that overruns.
    ///
    /// # Errors
    ///
    /// Returns [`ClimateBudgetExceeded`] when any of the three dimensions is
    /// strictly larger than its limit.
    pub const fn admit(&self, required: ClimateRequirement) -> Result<(), ClimateBudgetExceeded> {
        if required.cells > self.max_cells {
            return Err(ClimateBudgetExceeded {
                dimension: ClimateBudgetDimension::Cells,
                required: required.cells,
                limit: self.max_cells,
            });
        }
        if required.work > self.max_work {
            return Err(ClimateBudgetExceeded {
                dimension: ClimateBudgetDimension::Work,
                required: required.work,
                limit: self.max_work,
            });
        }
        if required.entries > self.max_entries {
            return Err(ClimateBudgetExceeded {
                dimension: ClimateBudgetDimension::Entries,
                required: required.entries,
                limit: self.max_entries,
            });
        }
        Ok(())
    }
}

/// Coefficients the climate admits at one coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClimateCoefficients {
    /// Share of available water admitted to runoff.
    pub runoff: u16,
    /// Share of the baseline erosion rate admitted.
    pub erodibility: u16,
    /// Share of the baseline vegetation growth admitted.
    pub suitability: u16,
}

impl ClimateCoefficients {
    /// The coefficients that change nothing: every rate at its baseline.
    pub const NEUTRAL: Self = Self {
        runoff: NEUTRAL_COEFFICIENT,
        erodibility: NEUTRAL_COEFFICIENT,
        suitability: NEUTRAL_COEFFICIENT,
    };
}

/// Scales a rate by a climate coefficient, exact at [`NEUTRAL_COEFFICIENT`].
#[must_use]
pub fn apply_coefficient(value: u32, coefficient: u16) -> u32 {
    (u64::from(value) * u64::from(coefficient) / u64::from(NEUTRAL_COEFFICIENT)) as u32
}

/// One sampled climate cell: the atmosphere at one world coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClimateCell {
    /// Coordinate this sample describes.
    pub coord: CellCoord,
    /// Latitude with sign, in milli-degrees within `-90_000..=90_000`.
    pub latitude_mdeg: i32,
    /// Altitude above sea level in metres, within `-10_000..=10_000`.
    pub altitude_m: i32,
    /// Air temperature in milli-degrees Celsius.
    pub temperature_mdeg_c: i32,
    /// Precipitation per tick in milli-millimetres.
    pub precipitation_mm: u32,
    /// Coefficients this cell admits into the simulation.
    pub coefficients: ClimateCoefficients,
}

/// Sample of the whole climate of one tick.
///
/// The cells are sorted by coordinate and free of duplicates, which makes the
/// sample independent of the order the domain was offered in and cheap to
/// compare field by field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClimateField {
    config: ClimateConfig,
    tick: u64,
    phase_mdeg: u32,
    season: Season,
    cells: Vec<ClimateCell>,
}

impl ClimateField {
    /// Samples the climate of `tick` over `coordinates`.
    ///
    /// The domain is sorted and deduplicated, so the sample depends only on the
    /// set of coordinates and not on their order.
    #[must_use]
    pub fn build(config: ClimateConfig, tick: u64, coordinates: &[CellCoord]) -> Self {
        let mut domain: Vec<CellCoord> = coordinates.to_vec();
        domain.sort_unstable();
        domain.dedup();
        Self::sample_domain(config, tick, &domain)
    }

    /// Samples the climate of `tick` only if the budget admits the domain.
    ///
    /// The domain is sorted and deduplicated first, because only the distinct
    /// coordinates cost anything, and admission is decided from that count
    /// before a single sample is computed. A rejected phase therefore performs
    /// no sampling at all and, since the caller has not written a field either,
    /// leaves the simulation untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ClimateBudgetExceeded`] when the deduplicated domain overruns
    /// any of the three dimensions.
    pub fn try_build(
        config: ClimateConfig,
        tick: u64,
        coordinates: &[CellCoord],
        budget: ClimateBudget,
    ) -> Result<Self, ClimateBudgetExceeded> {
        let mut domain: Vec<CellCoord> = coordinates.to_vec();
        domain.sort_unstable();
        domain.dedup();
        budget.admit(ClimateRequirement::of_cells(domain.len() as u64))?;
        Ok(Self::sample_domain(config, tick, &domain))
    }

    /// Samples an already sorted and deduplicated domain.
    fn sample_domain(config: ClimateConfig, tick: u64, domain: &[CellCoord]) -> Self {
        let phase_mdeg = phase_for_tick(&config, tick);
        let season = Season::of_phase(phase_mdeg);
        let mut cells = Vec::with_capacity(domain.len());
        for coord in domain {
            cells.push(sample(&config, *coord, phase_mdeg));
        }
        Self {
            config,
            tick,
            phase_mdeg,
            season,
            cells,
        }
    }

    /// Configuration the sample was taken with.
    #[must_use]
    pub const fn config(&self) -> ClimateConfig {
        self.config
    }

    /// Tick the sample describes.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Season phase of the sample, in milli-degrees.
    #[must_use]
    pub const fn phase_mdeg(&self) -> u32 {
        self.phase_mdeg
    }

    /// Season of the sample.
    #[must_use]
    pub const fn season(&self) -> Season {
        self.season
    }

    /// Sampled cells, sorted by coordinate.
    #[must_use]
    pub fn cells(&self) -> &[ClimateCell] {
        &self.cells
    }

    /// Number of sampled cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Sample of one coordinate, if the domain contained it.
    #[must_use]
    pub fn get(&self, coord: CellCoord) -> Option<ClimateCell> {
        self.cells
            .binary_search_by(|cell| cell.coord.cmp(&coord))
            .ok()
            .map(|index| self.cells[index])
    }

    /// Coefficients at one coordinate, neutral outside the sampled domain.
    #[must_use]
    pub fn coefficients(&self, coord: CellCoord) -> ClimateCoefficients {
        self.get(coord)
            .map_or(ClimateCoefficients::NEUTRAL, |cell| cell.coefficients)
    }

    /// Mean temperature of the sample, floor divided, in milli-degrees Celsius.
    ///
    /// An empty domain reports `0`, so the summary is always defined.
    #[must_use]
    pub fn mean_temperature_mdeg_c(&self) -> i32 {
        if self.cells.is_empty() {
            return 0;
        }
        let mut sum = 0i64;
        for cell in &self.cells {
            sum += i64::from(cell.temperature_mdeg_c);
        }
        let count = self.cells.len() as i64;
        i32::try_from(sum.div_euclid(count)).unwrap_or(i32::MIN)
    }

    /// Mean latitude of the sample, floor divided, in milli-degrees.
    #[must_use]
    pub fn mean_latitude_mdeg(&self) -> i32 {
        if self.cells.is_empty() {
            return 0;
        }
        let mut sum = 0i64;
        for cell in &self.cells {
            sum += i64::from(cell.latitude_mdeg);
        }
        let count = self.cells.len() as i64;
        i32::try_from(sum.div_euclid(count)).unwrap_or(i32::MIN)
    }

    /// Whole-sample precipitation, the sum over all cells, in milli-millimetres.
    #[must_use]
    pub fn total_precipitation_mm(&self) -> u64 {
        let mut total = 0u64;
        for cell in &self.cells {
            total = total.saturating_add(u64::from(cell.precipitation_mm));
        }
        total
    }

    /// Requirement this sample had before it was taken.
    #[must_use]
    pub fn requirement(&self) -> ClimateRequirement {
        ClimateRequirement::of_cells(self.cells.len() as u64)
    }

    /// Latitude in milli-degrees for one coordinate.
    #[must_use]
    pub fn latitude_mdeg(&self, coord: CellCoord) -> i32 {
        latitude_mdeg(&self.config, coord)
    }

    /// Altitude above sea level in metres for one coordinate.
    #[must_use]
    pub fn altitude_m(&self, coord: CellCoord) -> i32 {
        altitude_m(&self.config, coord)
    }
}

/// Latitude of one coordinate, clamped to the poles.
fn latitude_mdeg(config: &ClimateConfig, coord: CellCoord) -> i32 {
    let raw = i64::from(coord.z) * i64::from(config.latitude_per_cell_mdeg);
    raw.clamp(-LATITUDE_LIMIT_MDEG, LATITUDE_LIMIT_MDEG) as i32
}

/// Altitude of one coordinate, clamped to the sampled window.
fn altitude_m(config: &ClimateConfig, coord: CellCoord) -> i32 {
    let layers = i64::from(coord.y) - i64::from(config.sea_level_y);
    let metres = layers * i64::from(config.meters_per_cell);
    metres.clamp(-ALTITUDE_LIMIT_M, ALTITUDE_LIMIT_M) as i32
}

/// Temperature of one coordinate for a given phase, in milli-degrees Celsius.
fn temperature_mdeg_c(config: &ClimateConfig, coord: CellCoord, phase_mdeg: u32) -> i32 {
    let latitude = i64::from(latitude_mdeg(config, coord));
    let absolute = latitude.abs();
    let mean = MEAN_EQUATOR_MDEG_C
        - (MEAN_EQUATOR_MDEG_C - MEAN_POLAR_MDEG_C) * absolute / LATITUDE_LIMIT_MDEG;
    let lapse = i64::from(altitude_m(config, coord)) * LAPSE_MDEG_C_PER_KM / 1_000;
    let amplitude = SEASONAL_AMPLITUDE_MDEG_C * absolute / LATITUDE_LIMIT_MDEG;
    // The southern hemisphere runs half a year out of phase.
    let seasonal_phase = if latitude < 0 {
        phase_mdeg.wrapping_add(180_000) % ANNUAL_PHASE_MDEG
    } else {
        phase_mdeg
    };
    let swing = amplitude * annual_cosine(seasonal_phase) / COSINE_ONE;
    let value = mean - lapse + swing;
    i32::try_from(value.clamp(-90_000, 90_000)).unwrap_or(0)
}

/// Latitude-dependent base precipitation, in milli-millimetres.
///
/// The curve is piecewise linear over the equator, the subtropical dry belt,
/// the temperate wet belt and the pole, and it is non-increasing in `z` for a
/// positive latitude step because every segment is interpolated on the same
/// absolute latitude.
fn base_precipitation_mm(absolute_latitude: i64) -> u32 {
    const KNOTS: [(i64, i64); 4] = [(0, 12_000), (30_000, 3_000), (60_000, 6_000), (90_000, 500)];
    let latitude = absolute_latitude.clamp(0, LATITUDE_LIMIT_MDEG);
    let mut index = 0usize;
    while index + 1 < KNOTS.len() {
        let (start, start_value) = KNOTS[index];
        let (end, end_value) = KNOTS[index + 1];
        if latitude <= end {
            let value =
                start_value + (end_value - start_value) * (latitude - start) / (end - start);
            return u32::try_from(value).unwrap_or(0);
        }
        index += 1;
    }
    u32::try_from(KNOTS[KNOTS.len() - 1].1).unwrap_or(0)
}

/// Precipitation of one coordinate for a given phase, in milli-millimetres.
fn precipitation_mm(config: &ClimateConfig, coord: CellCoord, phase_mdeg: u32) -> u32 {
    let latitude = latitude_mdeg(config, coord);
    let seasonal_phase = if latitude < 0 {
        phase_mdeg.wrapping_add(180_000) % ANNUAL_PHASE_MDEG
    } else {
        phase_mdeg
    };
    // 0.25 at the winter solstice through 0.75 at the summer solstice.
    let factor = 32_768 + annual_cosine(seasonal_phase) * 16_384 / COSINE_ONE;
    let base = u64::from(base_precipitation_mm(i64::from(latitude).abs()));
    let seasonal = base * u64::try_from(factor).unwrap_or(0) / 65_535;
    let drying = u64::from(altitude_m(config, coord).max(0) as u32)
        * u64::from(PRECIPITATION_DRYING_MM_PER_100M)
        / 100;
    u32::try_from(seasonal.saturating_sub(drying)).unwrap_or(0)
}

/// Runoff share of a precipitation amount, monotone non-decreasing.
fn runoff_coefficient(precipitation_mm: u32) -> u16 {
    let settled = u64::from(precipitation_mm.min(RUNOFF_REFERENCE_MM));
    let share =
        settled * u64::from(NEUTRAL_COEFFICIENT - RUNOFF_MIN) / u64::from(RUNOFF_REFERENCE_MM);
    u16::try_from(u64::from(RUNOFF_MIN) + share).unwrap_or(NEUTRAL_COEFFICIENT)
}

/// Erosion share of a temperature, monotone non-decreasing.
fn erodibility_coefficient(temperature_mdeg_c: i32) -> u16 {
    let clamped = temperature_mdeg_c.clamp(ERODIBILITY_COLD_MDEG_C, ERODIBILITY_WARM_MDEG_C);
    let span = u64::from((ERODIBILITY_WARM_MDEG_C - ERODIBILITY_COLD_MDEG_C) as u32);
    let warm = u64::from((clamped - ERODIBILITY_COLD_MDEG_C) as u32);
    let share = warm * u64::from(NEUTRAL_COEFFICIENT - ERODIBILITY_MIN) / span;
    u16::try_from(u64::from(ERODIBILITY_MIN) + share).unwrap_or(NEUTRAL_COEFFICIENT)
}

/// Vegetation share of a temperature and a precipitation amount.
///
/// The share is the product of a temperature window and a precipitation
/// saturation, so it is zero outside the window and beyond the wet limit it
/// only depends on temperature.
fn suitability_coefficient(temperature_mdeg_c: i32, precipitation_mm: u32) -> u16 {
    let span = i64::from(SUITABILITY_SPAN_MDEG_C);
    let deviation = i64::from(temperature_mdeg_c) - i64::from(SUITABILITY_OPTIMUM_MDEG_C);
    let distance = deviation.abs();
    let thermal = if distance >= span {
        0
    } else {
        (span - distance) * i64::from(NEUTRAL_COEFFICIENT) / span
    };
    let settled = u64::from(precipitation_mm.min(SUITABILITY_PRECIPITATION_MM));
    let water = settled * u64::from(NEUTRAL_COEFFICIENT) / u64::from(SUITABILITY_PRECIPITATION_MM);
    let combined = u64::try_from(thermal).unwrap_or(0) * water / u64::from(NEUTRAL_COEFFICIENT);
    u16::try_from(combined).unwrap_or(0)
}

/// Vegetation share of a temperature and a precipitation amount, before gain.
///
/// The share is the product of a temperature window and a precipitation
/// saturation: it is zero more than `30.000 °C` away from the `20.000 °C`
/// optimum, and it stops growing once precipitation reaches `6 mm` per tick.
/// The result is monotone non-decreasing in precipitation at every
/// temperature, and monotone non-decreasing in temperature while the
/// temperature rises towards the optimum.
///
/// [`ClimateField`] blends this raw shape with the neutral coefficient through
/// [`ClimateConfig::suitability_gain`] before it stores
/// [`ClimateCoefficients::suitability`]; this function exposes the unblended
/// shape so callers and tests can reason about the raw climate signal.
#[must_use]
pub fn vegetation_suitability(temperature_mdeg_c: i32, precipitation_mm: u32) -> u16 {
    suitability_coefficient(temperature_mdeg_c, precipitation_mm)
}

/// Blends a raw coefficient with the neutral one according to a gain.
///
/// `gain == 0` returns [`NEUTRAL_COEFFICIENT`] exactly, and `gain == 65_535`
/// returns `raw` exactly, so a disabled or fully enabled signal never loses a
/// unit to rounding. The blend is monotone non-decreasing in `gain` and in
/// `raw`, which is what lets a caller raise a budgeted signal without ever
/// lowering the resulting rate.
#[must_use]
pub fn blend_coefficient(gain: u16, raw: u16) -> u16 {
    let distance = u64::from(NEUTRAL_COEFFICIENT - raw);
    let taken = u64::from(gain) * distance / u64::from(NEUTRAL_COEFFICIENT);
    u16::try_from(u64::from(NEUTRAL_COEFFICIENT) - taken).unwrap_or(NEUTRAL_COEFFICIENT)
}

/// Samples the climate of one coordinate.
fn sample(config: &ClimateConfig, coord: CellCoord, phase_mdeg: u32) -> ClimateCell {
    let temperature = temperature_mdeg_c(config, coord, phase_mdeg);
    let precipitation = precipitation_mm(config, coord, phase_mdeg);
    let coefficients = ClimateCoefficients {
        runoff: blend_coefficient(config.runoff_gain, runoff_coefficient(precipitation)),
        erodibility: blend_coefficient(
            config.erodibility_gain,
            erodibility_coefficient(temperature),
        ),
        suitability: blend_coefficient(
            config.suitability_gain,
            suitability_coefficient(temperature, precipitation),
        ),
    };
    ClimateCell {
        coord,
        latitude_mdeg: latitude_mdeg(config, coord),
        altitude_m: altitude_m(config, coord),
        temperature_mdeg_c: temperature,
        precipitation_mm: precipitation,
        coefficients,
    }
}
