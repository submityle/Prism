//! Deterministic weather events layered on top of the climate sample.
//!
//! The layer adds discrete events (storm, drought, cold snap) with an explicit
//! start tick, end tick, intensity, and radius. Nothing here draws a random
//! number: an event list is part of the configuration, and whether a listed
//! event is active in a tick is decided by `tick % cycle_ticks` alone. The
//! events of one cycle are therefore reproduced exactly, and two runs that
//! sample the same tick produce bit-identical multipliers.
//!
//! Every effect is a multiplicative integer coefficient applied to a climate
//! rate, never a replacement of it:
//!
//! ```text
//! adjusted = value * numerator / denominator        (floor)
//! ```
//!
//! With no active event covering a cell every multiplier is the exact identity
//! `1/1`, and [`WeatherRatio::apply`] returns the input untouched before it
//! divides. A world configured with an event layer but no active event is
//! therefore bit-identical to a world without the layer at all; the empty case
//! is a structural fact of the code, not an empirical one.

use alloc::vec::Vec;

use crate::climate::ClimateField;
use crate::river_network::{WatershedBudget, WatershedBudgetExceeded, WatershedRequirement};
use crate::types::CellCoord;

/// Denominator of an intensity-scaled ratio, matching the neutral coefficient
/// domain of the climate layer.
const RATIO_SCALE: u64 = 65_535;

/// Integer multiplier applied to one climate-driven rate.
///
/// The ratio is stored as an exact fraction, so a neutral ratio built from two
/// equal sides is the identity even when it is not `1/1`, and
/// [`WeatherRatio::is_identity`] reports that case honestly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeatherRatio {
    numerator: u64,
    denominator: u64,
}

impl WeatherRatio {
    /// The identity multiplier.
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    /// Creates a ratio, rejecting a zero denominator.
    pub const fn new(numerator: u64, denominator: u64) -> Option<Self> {
        if denominator == 0 {
            None
        } else {
            Some(Self {
                numerator,
                denominator,
            })
        }
    }

    /// Returns whether the ratio leaves every value untouched.
    pub const fn is_identity(self) -> bool {
        self.numerator == self.denominator
    }

    /// Applies the ratio with floored integer division.
    ///
    /// The identity returns `value` before dividing, which is what makes an
    /// event-free tick bit-identical to a tick without the weather layer.
    pub const fn apply(self, value: u32) -> u32 {
        if self.is_identity() {
            return value;
        }
        let scaled = value as u128 * self.numerator as u128 / self.denominator as u128;
        if scaled > u32::MAX as u128 {
            u32::MAX
        } else {
            scaled as u32
        }
    }

    /// Multiplies two ratios.
    ///
    /// Every factor of one cell is one ratio per event kind, and there are three
    /// kinds, so the product stays far inside `u64`. The clamp only protects a
    /// caller that composes ratios by hand.
    pub const fn compose(self, other: Self) -> Self {
        let numerator = self.numerator as u128 * other.numerator as u128;
        let denominator = self.denominator as u128 * other.denominator as u128;
        let numerator = if numerator > u64::MAX as u128 {
            u64::MAX
        } else {
            numerator as u64
        };
        let denominator = if denominator > u64::MAX as u128 {
            u64::MAX
        } else {
            denominator as u64
        };
        Self {
            numerator,
            denominator,
        }
    }

    /// Numerator of the fraction.
    pub const fn numerator(self) -> u64 {
        self.numerator
    }

    /// Denominator of the fraction.
    pub const fn denominator(self) -> u64 {
        self.denominator
    }
}

/// Kind of a weather event.
///
/// The discriminant orders the kinds, which fixes the multiplication order when
/// several kinds cover the same cell and keeps the composed ratio independent of
/// the order the events are listed in.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WeatherEventKind {
    /// Heavy rain: precipitation, runoff, and erosion all rise.
    Storm,
    /// Drought: precipitation, runoff, and erosion all fall.
    Drought,
    /// Cold snap: precipitation still falls as snow, runoff and erosion fall.
    ColdSnap,
}

impl WeatherEventKind {
    /// Number of kinds the layer models.
    pub const COUNT: usize = 3;

    /// Index of the kind in the per-cell accumulator.
    pub const fn index(self) -> usize {
        match self {
            Self::Storm => 0,
            Self::Drought => 1,
            Self::ColdSnap => 2,
        }
    }

    /// Bit of the kind in [`WeatherCell::kinds`].
    pub const fn bit(self) -> u8 {
        1 << self.index()
    }
}

/// One event of the configuration.
///
/// The event occupies the tick window
/// `start_tick_offset .. start_tick_offset + duration` of every cycle. The
/// window must lie inside one cycle, so an event never wraps around the cycle
/// boundary and its start and end ticks are always exact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeatherEventSpec {
    /// Kind of the event.
    pub kind: WeatherEventKind,
    /// Horizontal centre of the affected area.
    pub center: CellCoord,
    /// Chebyshev radius in cells; the vertical coordinate is ignored.
    pub radius_cells: i32,
    /// Tick offset inside the cycle where the event starts.
    pub start_tick_offset: u64,
    /// Number of ticks the event stays active.
    pub duration: u64,
    /// Strength in `1..=65535`, scaled against [`RATIO_SCALE`].
    pub intensity: u16,
}

impl WeatherEventSpec {
    /// Creates a validated event specification.
    pub const fn new(
        kind: WeatherEventKind,
        center: CellCoord,
        radius_cells: i32,
        start_tick_offset: u64,
        duration: u64,
        intensity: u16,
    ) -> Option<Self> {
        if radius_cells < 0 || duration == 0 || intensity == 0 {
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
            intensity,
        })
    }
}

/// Deterministic weather-event schedule.
///
/// The schedule is a pure function of the tick: cycle `tick / cycle_ticks`
/// holds the same events as every other cycle, and the tick inside the cycle
/// selects the active window. A schedule is validated when it is created, so an
/// invalid window can never reach the simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeatherConfig {
    cycle_ticks: u64,
    events: &'static [WeatherEventSpec],
}

impl WeatherConfig {
    /// Creates a schedule, rejecting an empty cycle or an invalid event window.
    pub const fn new(cycle_ticks: u64, events: &'static [WeatherEventSpec]) -> Option<Self> {
        if cycle_ticks == 0 {
            return None;
        }
        let mut index = 0;
        while index < events.len() {
            let event = events[index];
            if event.radius_cells < 0 || event.duration == 0 || event.intensity == 0 {
                return None;
            }
            if event.start_tick_offset >= cycle_ticks {
                return None;
            }
            match event.start_tick_offset.checked_add(event.duration) {
                Some(end) if end <= cycle_ticks => {}
                _ => return None,
            }
            index += 1;
        }
        Some(Self {
            cycle_ticks,
            events,
        })
    }

    /// Creates a schedule that never activates an event.
    pub const fn empty() -> Self {
        Self {
            cycle_ticks: 1,
            events: &[],
        }
    }

    /// Length of one cycle in ticks.
    pub const fn cycle_ticks(self) -> u64 {
        self.cycle_ticks
    }

    /// Configured events.
    pub const fn events(self) -> &'static [WeatherEventSpec] {
        self.events
    }
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self::empty()
    }
}

/// One active event of a tick, with resolved absolute ticks.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct WeatherEvent {
    /// Kind of the event.
    pub kind: WeatherEventKind,
    /// Horizontal centre of the affected area.
    pub center: CellCoord,
    /// Chebyshev radius in cells.
    pub radius_cells: i32,
    /// Strength in `1..=65535`.
    pub intensity: u16,
    /// First tick the event is active.
    pub start_tick: u64,
    /// First tick the event is no longer active.
    pub end_tick: u64,
}

impl WeatherEvent {
    /// Returns whether the event is active in `tick`.
    pub const fn is_active_at(self, tick: u64) -> bool {
        tick >= self.start_tick && tick < self.end_tick
    }

    /// Returns whether the event covers `coord` on the horizontal plane.
    pub const fn covers(self, coord: CellCoord) -> bool {
        let dx = coord.x as i64 - self.center.x as i64;
        let dz = coord.z as i64 - self.center.z as i64;
        let dx = if dx < 0 { -dx } else { dx };
        let dz = if dz < 0 { -dz } else { dz };
        dx <= self.radius_cells as i64 && dz <= self.radius_cells as i64
    }
}

/// Weather state sampled for one cell of one tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeatherCell {
    /// Coordinate this sample describes.
    pub coord: CellCoord,
    /// Bit set of the [`WeatherEventKind`] values covering the cell.
    pub kinds: u8,
    /// Number of active events covering the cell.
    pub event_count: u8,
    /// Multiplier applied to the sampled precipitation.
    pub precipitation: WeatherRatio,
    /// Multiplier applied to the climate runoff coefficient.
    pub runoff: WeatherRatio,
    /// Multiplier applied to the erodibility coefficient.
    pub erosion: WeatherRatio,
    /// Sampled precipitation after the multiplier, in climate units.
    pub precipitation_mm: u32,
}

impl WeatherCell {
    /// Returns whether any active event covers the cell.
    pub const fn is_affected(self) -> bool {
        self.event_count > 0
    }

    /// Returns whether `kind` covers the cell.
    pub const fn has(self, kind: WeatherEventKind) -> bool {
        self.kinds & kind.bit() != 0
    }
}

/// Deterministic weather sample of one tick.
///
/// The sample is derived from the climate field of the same tick and the
/// configured schedule, and it is never written back into the climate. A field
/// built for a tick without an active event reports identity ratios for every
/// cell, so routing, erosion, and the reported atmosphere stay bit-identical to
/// the world without the layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeatherField {
    tick: u64,
    cycle_index: u64,
    events: Vec<WeatherEvent>,
    cells: Vec<WeatherCell>,
    requirement: WatershedRequirement,
}

impl WeatherField {
    /// Samples the weather of `tick` without admission limits.
    pub fn build(config: WeatherConfig, tick: u64, climate: &ClimateField) -> Self {
        let (events, cells) = sample(config, tick, climate);
        let requirement = WatershedRequirement {
            events: events.len() as u64,
            ..WatershedRequirement::ZERO
        };
        Self {
            tick,
            cycle_index: cycle_index(config, tick),
            events,
            cells,
            requirement,
        }
    }

    /// Samples the weather of `tick` and admits the active events first.
    ///
    /// The admission happens before the sample is returned and therefore before
    /// any field write of the owning tick.
    pub fn try_build(
        config: WeatherConfig,
        tick: u64,
        climate: &ClimateField,
        budget: WatershedBudget,
    ) -> Result<Self, WatershedBudgetExceeded> {
        let field = Self::build(config, tick, climate);
        budget.admit(field.requirement)?;
        Ok(field)
    }

    /// Tick the sample describes.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Cycle index the tick belongs to.
    pub const fn cycle_index(&self) -> u64 {
        self.cycle_index
    }

    /// Active events of the tick in canonical order.
    pub fn events(&self) -> &[WeatherEvent] {
        &self.events
    }

    /// Per-cell samples in canonical coordinate order.
    pub fn cells(&self) -> &[WeatherCell] {
        &self.cells
    }

    /// Returns the sample of one cell.
    pub fn get(&self, coord: CellCoord) -> Option<WeatherCell> {
        self.cells
            .binary_search_by_key(&coord, |cell| cell.coord)
            .ok()
            .and_then(|index| self.cells.get(index))
            .copied()
    }

    /// Returns the runoff multiplier of one cell, identity when unsampled.
    pub fn runoff_at(&self, coord: CellCoord) -> WeatherRatio {
        self.get(coord)
            .map_or(WeatherRatio::ONE, |cell| cell.runoff)
    }

    /// Returns the erosion multiplier of one cell, identity when unsampled.
    pub fn erosion_at(&self, coord: CellCoord) -> WeatherRatio {
        self.get(coord)
            .map_or(WeatherRatio::ONE, |cell| cell.erosion)
    }

    /// Returns the precipitation multiplier of one cell, identity when unsampled.
    pub fn precipitation_at(&self, coord: CellCoord) -> WeatherRatio {
        self.get(coord)
            .map_or(WeatherRatio::ONE, |cell| cell.precipitation)
    }

    /// Returns the adjusted precipitation of one cell, if it was sampled.
    pub fn precipitation_mm(&self, coord: CellCoord) -> Option<u32> {
        self.get(coord).map(|cell| cell.precipitation_mm)
    }

    /// Total adjusted precipitation over the sampled cells.
    pub fn total_precipitation_mm(&self) -> u64 {
        self.cells.iter().fold(0u64, |total, cell| {
            total.saturating_add(u64::from(cell.precipitation_mm))
        })
    }

    /// Units the sample consumed.
    pub const fn requirement(&self) -> WatershedRequirement {
        self.requirement
    }

    /// Returns whether any event is active in the tick.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// Returns the cycle index of `tick`.
const fn cycle_index(config: WeatherConfig, tick: u64) -> u64 {
    tick / config.cycle_ticks
}

/// Multipliers of one kind at one intensity.
///
/// Storm scales precipitation, runoff, and erosion up by `1 + intensity`, a
/// drought scales the same three rates down by `1 - intensity`, and a cold snap
/// keeps the precipitation (the snow still falls and is counted) while it scales
/// runoff and erosion down, because frozen ground routes less water and resists
/// detachment. Intensity `65535` is the extreme of every kind: a storm doubles
/// the rates, a drought or a cold snap suppresses them completely.
const fn kind_ratios(
    kind: WeatherEventKind,
    intensity: u16,
) -> (WeatherRatio, WeatherRatio, WeatherRatio) {
    let up = RATIO_SCALE + intensity as u64;
    let down = RATIO_SCALE - intensity as u64;
    match kind {
        WeatherEventKind::Storm => {
            let ratio = WeatherRatio {
                numerator: up,
                denominator: RATIO_SCALE,
            };
            (ratio, ratio, ratio)
        }
        WeatherEventKind::Drought => {
            let ratio = WeatherRatio {
                numerator: down,
                denominator: RATIO_SCALE,
            };
            (ratio, ratio, ratio)
        }
        WeatherEventKind::ColdSnap => (
            WeatherRatio::ONE,
            WeatherRatio {
                numerator: down,
                denominator: RATIO_SCALE,
            },
            WeatherRatio {
                numerator: down,
                denominator: RATIO_SCALE,
            },
        ),
    }
}

/// Samples the active events and the per-cell multipliers of one tick.
fn sample(
    config: WeatherConfig,
    tick: u64,
    climate: &ClimateField,
) -> (Vec<WeatherEvent>, Vec<WeatherCell>) {
    let cycle_ticks = config.cycle_ticks();
    let index = cycle_index(config, tick);
    let offset = tick % cycle_ticks;
    let mut events = Vec::new();
    for spec in config.events() {
        if offset < spec.start_tick_offset || offset >= spec.start_tick_offset + spec.duration {
            continue;
        }
        let start_tick = index.saturating_mul(cycle_ticks) + spec.start_tick_offset;
        events.push(WeatherEvent {
            kind: spec.kind,
            center: spec.center,
            radius_cells: spec.radius_cells,
            intensity: spec.intensity,
            start_tick,
            end_tick: start_tick.saturating_add(spec.duration),
        });
    }
    events.sort_by_key(|event| (event.start_tick, event.kind, event.center));

    let mut cells = Vec::with_capacity(climate.cells().len());
    for sampled in climate.cells() {
        let mut kinds = 0u8;
        let mut event_count = 0u8;
        let mut intensities = [0u16; WeatherEventKind::COUNT];
        for event in &events {
            if !event.covers(sampled.coord) {
                continue;
            }
            kinds |= event.kind.bit();
            event_count = event_count.saturating_add(1);
            let slot = &mut intensities[event.kind.index()];
            if event.intensity > *slot {
                *slot = event.intensity;
            }
        }
        let mut precipitation = WeatherRatio::ONE;
        let mut runoff = WeatherRatio::ONE;
        let mut erosion = WeatherRatio::ONE;
        let mut kind_index = 0;
        while kind_index < WeatherEventKind::COUNT {
            let intensity = intensities[kind_index];
            if intensity > 0 {
                let kind = match kind_index {
                    0 => WeatherEventKind::Storm,
                    1 => WeatherEventKind::Drought,
                    _ => WeatherEventKind::ColdSnap,
                };
                let (cell_precipitation, cell_runoff, cell_erosion) = kind_ratios(kind, intensity);
                precipitation = precipitation.compose(cell_precipitation);
                runoff = runoff.compose(cell_runoff);
                erosion = erosion.compose(cell_erosion);
            }
            kind_index += 1;
        }
        cells.push(WeatherCell {
            coord: sampled.coord,
            kinds,
            event_count,
            precipitation,
            runoff,
            erosion,
            precipitation_mm: precipitation.apply(sampled.precipitation_mm),
        });
    }
    cells.sort_by_key(|cell| cell.coord);
    (events, cells)
}
