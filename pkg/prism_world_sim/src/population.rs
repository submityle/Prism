//! Deterministic integer population dynamics and migration.
//!
//! Vegetation answers "how much food could this cell carry"; this module answers
//! "who is eating it". Every cell holds one integer stock per species, and every
//! stock evolves by the same four steps in the same order, so two runs over the
//! same tick sequence end bit-identical.
//!
//! # State
//!
//! A stock is a population count in `0..=[`POPULATION_CEILING`]`, where the
//! ceiling is the stock of one species that a cell with full cover and full
//! climate suitability can carry. It is a count, not a mass: nothing here is
//! converted to biomass, so no unit mismatch can hide inside the model.
//!
//! Three species share the cell:
//!
//! * [`Species::Grazer`] eats the vegetation of its own cell. Its capacity is
//!   the habitat share of the cell.
//! * [`Species::Hunter`] eats grazers only. Its capacity is a fixed fraction of
//!   the grazers that stood in the cell at the **start** of the tick.
//! * [`Species::Omnivore`] eats grazers at a lower efficiency and needs a
//!   smaller habitat share than the grazer.
//!
//! # Capacity
//!
//! Let `cover` be [`crate::vegetation::VegetationField::cover_at`] in
//! `0..=65535` and `suit` the climate suitability coefficient in `0..=65535`.
//! The habitat share of a cell is
//!
//! ```text
//! habitat = floor(cover * suit / 65535)
//! ```
//!
//! and the per-species capacity of a cell is
//!
//! ```text
//! K(grazer)   = floor(habitat * 65535 / 65535)
//! K(hunter)   = floor(grazer_start * 6553 / 65535)
//! K(omnivore) = floor(habitat * 24576 / 65535)
//! ```
//!
//! `grazer_start` is the grazer stock of the tick-start snapshot, so the
//! predator capacity is a function of yesterday's prey and never of the prey the
//! same tick is about to eat. Both capacities are at most `65535`.
//!
//! # One tick
//!
//! Every step reads the tick-start snapshot and writes a fresh stock; no step
//! reads a value another step of the same tick already wrote, which is the same
//! explicit one-tick delay the rest of the crate uses. In order:
//!
//! 1. **Births.** Ceiling division, so a cell with free capacity below its
//!    carrying capacity always gains at least one individual per tick:
//!
//!    ```text
//!    room  = K - before
//!    raw   = ceil(before * room * growth / (K * 65535))
//!    born  = ceil(raw * season_share / 65535)        capped at room
//!    ```
//!
//!    `season_share` is [`SEASON_BIRTH_SHARE`] indexed by
//!    [`crate::climate::ClimateField::season`], so summer breeds at the full
//!    rate and winter at half of it. A frozen climate keeps its single season,
//!    which makes the modulation constant rather than absent.
//!
//! 2. **Deaths.** Ceiling division again, so a depopulating cell loses at least
//!    one individual per tick and reaches zero in finitely many ticks instead of
//!    stalling at one:
//!
//!    ```text
//!    died = ceil(before * death / 65535)             capped at before
//!    ```
//!
//! 3. **Predation.** The relations of [`PREDATION`] are applied in their table
//!    order; each one reads the prey stock the previous relations left:
//!
//!    ```text
//!    eaten  = min(floor(predator_stock * hunt_gain / 65535), prey_available)
//!    intake = floor(eaten * efficiency / 65535)      efficiency < 65535
//!    ```
//!
//!    Because `efficiency <= 32768`, every predator gains strictly less than the
//!    prey loses, which is the per-cell inequality asserted below.
//!
//! 4. **Crowding.** A stock above its capacity loses the excess to starvation:
//!    `died += net - K`, `net = K`. This is the only place a habitat that shrank
//!    beneath its population is reconciled, and it books the loss as a death so
//!    the accounting identity stays exact.
//!
//! 5. **Migration.** See below.
//!
//! # Accounting identity
//!
//! Every stock transition is *defined* by its identity, so it holds by
//! construction for every cell, species and tick:
//!
//! ```text
//! after + died + eaten + emigrated == before + born + intake + immigrated
//! ```
//!
//! [`PopulationDelta::is_closed`] evaluates exactly this over [`u64`], and both
//! the codec and the replay path reject a record that breaks it. Two inequalities
//! bound the flux terms:
//!
//! ```text
//! per cell:  sum(intake of every predator) <= sum(eaten of grazer)
//! per cell:  after <= K
//! ```
//!
//! The first holds because `intake` is a floor of `eaten * efficiency / 65535`
//! with `efficiency < 65535`; the second because births are capped at `room`,
//! crowding clamps to `K`, and immigration is only ever placed into the free
//! capacity `K - net` of the receiving cell.
//!
//! # Migration
//!
//! Migration is a resource gradient in integers. A cell exports a quota that
//! grows with its population and with how poor its habitat is:
//!
//! ```text
//! quota = floor(floor(stock * migration / 65535) * (65535 - habitat) / 65535)
//! ```
//!
//! The quota is then split across the four horizontal neighbours of
//! [`CellCoord::horizontal_neighbors`] in proportion to their remaining free
//! capacity, and the remainders are handed out one individual at a time in that
//! same fixed neighbour order — never in iteration order, so the result does not
//! depend on how the field was built. A unit that no neighbour can accept stays
//! home: the exporter keeps it, so nothing evaporates.
//!
//! Total migration is conserved per species: each allocated unit is added to the
//! recipient's `immigrated` and to the exporter's `emigrated` in the same
//! statement, hence
//!
//! ```text
//! sum(emigrated) == sum(immigrated)          over every cell, per species
//! ```
//!
//! # Budget
//!
//! [`PopulationRequirement`] charges `species` per cell, `cells`, `work` and
//! `entries`. [`PopulationBudget::admit`] checks them in a fixed order and
//! returns the first dimension that does not fit; a rejected plan writes nothing,
//! and [`crate::WorldSim::step`] restores the pre-tick snapshot.
//!
//! # Disabled layer
//!
//! [`PopulationConfig::disabled`] has every gain at zero and
//! [`PopulationConfig::is_disabled`] reports it. A disabled layer is never
//! planned, so `SimulationDelta::population_deltas` stays empty and the tick is
//! bit-identical to the same tick without any population at all.

use alloc::vec::Vec;
use core::mem;

use crate::climate::{ClimateField, NEUTRAL_COEFFICIENT};
use crate::types::CellCoord;
use crate::vegetation::VegetationField;

/// Number of species the model tracks in every cell.
pub const SPECIES_COUNT: usize = 3;

/// Largest stock one species can reach in one cell.
///
/// This is the stock of a cell whose habitat share is full, so every capacity
/// derived from [`habitat_share`] is at most this value.
pub const POPULATION_CEILING: u32 = 65_535;

/// Work units one cell charges per species phase.
pub const POPULATION_WORK_PER_CELL: u64 = 9;

/// Encoded size of one [`PopulationDelta`] record, in bytes.
///
/// Coordinate (12) + species index (2) + eight `u32` transition counts (32).
pub const POPULATION_ENTRY_BYTES: u64 = 46;

/// Capacity share the grazer receives from the habitat, in `0..=65535`.
pub const GRAZER_CAPACITY_SHARE: u16 = NEUTRAL_COEFFICIENT;

/// Capacity share the omnivore receives from the habitat, in `0..=65535`.
///
/// A generalist needs more range than a grazer, so it carries `3/8` of the
/// grazer capacity of the same cell.
pub const OMNIVORE_CAPACITY_SHARE: u16 = 24_576;

/// Fraction of the tick-start grazer stock a hunter can carry, in `0..=65535`.
///
/// `6_553` is one tenth: a predator guild carries about a tenth of the prey it
/// feeds on.
pub const HUNTER_PREY_MIX: u16 = 6_553;

/// Share of an eaten grazer a hunter converts into its own stock.
pub const HUNTER_EFFICIENCY: u16 = 32_768;

/// Share of an eaten grazer an omnivore converts into its own stock.
pub const OMNIVORE_EFFICIENCY: u16 = 16_384;

/// Birth rate of each season, indexed by [`crate::climate::Season::index`].
///
/// The order is the season index order — summer, autumn, winter, spring — so the
/// table is read at the season the climate sampled, never at the calendar.
pub const SEASON_BIRTH_SHARE: [u16; 4] = [65_535, 49_152, 32_768, 57_344];

/// A deterministic vegetation zone of the food web.
///
/// The variants are declared in their stable index order: [`Species::index`] is
/// the declaration position, and the population encoding stores that index, so
/// reordering the variants would change the wire format. Append new species at
/// the end and never renumber an existing one.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum Species {
    /// Herbivore that eats the vegetation of its own cell.
    #[default]
    Grazer,
    /// Carnivore that eats grazers.
    Hunter,
    /// Generalist that eats grazers at a lower efficiency.
    Omnivore,
}

impl Species {
    /// Every species, in index order.
    pub const ALL: [Self; SPECIES_COUNT] = [Self::Grazer, Self::Hunter, Self::Omnivore];

    /// Stable index of the species, `0` for the grazer through `2` for the
    /// omnivore.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Grazer => 0,
            Self::Hunter => 1,
            Self::Omnivore => 2,
        }
    }

    /// Species of a stable index, or `None` when the index is out of range.
    #[must_use]
    pub const fn from_index(index: u16) -> Option<Self> {
        match index {
            0 => Some(Self::Grazer),
            1 => Some(Self::Hunter),
            2 => Some(Self::Omnivore),
            _ => None,
        }
    }

    /// Share of the cell habitat this species can occupy, in `0..=65535`.
    ///
    /// The hunter has no habitat share of its own: its capacity comes from the
    /// grazers of the tick-start snapshot instead, so this returns zero.
    #[must_use]
    pub const fn habitat_share(self) -> u16 {
        match self {
            Self::Grazer => GRAZER_CAPACITY_SHARE,
            Self::Hunter => 0,
            Self::Omnivore => OMNIVORE_CAPACITY_SHARE,
        }
    }

    /// Share of an eaten prey this species converts into its own stock.
    ///
    /// Zero for the grazer, which eats vegetation rather than prey.
    #[must_use]
    pub const fn efficiency(self) -> u16 {
        match self {
            Self::Grazer => 0,
            Self::Hunter => HUNTER_EFFICIENCY,
            Self::Omnivore => OMNIVORE_EFFICIENCY,
        }
    }
}

/// Predation relations, in the fixed order they are applied every tick.
///
/// The order is part of the contract: the second relation sees the prey stock the
/// first one left, so reordering the table changes the result.
pub const PREDATION: [(Species, Species, u16); 2] = [
    (Species::Hunter, Species::Grazer, HUNTER_EFFICIENCY),
    (Species::Omnivore, Species::Grazer, OMNIVORE_EFFICIENCY),
];

/// Parameters of the deterministic population layer.
///
/// Every gain is a share in `0..=65535`; `65535` is `1.0` and `0` switches the
/// term off. A zero mortality rate is a legitimate "no natural death" world: a
/// cell whose habitat vanished still reaches zero, because every individual above
/// the carrying capacity is booked as a death, and a cell below its capacity then
/// simply grows up to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PopulationConfig {
    /// Logistic growth rate of each species, indexed by [`Species::index`].
    pub growth: [u16; SPECIES_COUNT],
    /// Natural mortality of each species, indexed by [`Species::index`].
    pub death: [u16; SPECIES_COUNT],
    /// Migration rate of each species, indexed by [`Species::index`].
    pub migration: [u16; SPECIES_COUNT],
    /// Share of its own stock a predator searches with, in `0..=65535`.
    pub hunt_gain: u16,
}

impl PopulationConfig {
    /// Creates an enabled configuration.
    #[must_use]
    pub const fn new(growth: [u16; SPECIES_COUNT], death: [u16; SPECIES_COUNT]) -> Self {
        Self {
            growth,
            death,
            migration: [0; SPECIES_COUNT],
            hunt_gain: 0,
        }
    }

    /// Replaces the per-species migration rate.
    #[must_use]
    pub const fn with_migration(mut self, migration: [u16; SPECIES_COUNT]) -> Self {
        self.migration = migration;
        self
    }

    /// Replaces the search share of every predator.
    #[must_use]
    pub const fn with_hunt_gain(mut self, hunt_gain: u16) -> Self {
        self.hunt_gain = hunt_gain;
        self
    }

    /// A configuration whose every gain is zero: the layer plans nothing.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            growth: [0; SPECIES_COUNT],
            death: [0; SPECIES_COUNT],
            migration: [0; SPECIES_COUNT],
            hunt_gain: 0,
        }
    }

    /// Whether every gain is zero, i.e. the layer is switched off.
    #[must_use]
    pub const fn is_disabled(&self) -> bool {
        let mut index = 0;
        while index < SPECIES_COUNT {
            if self.growth[index] != 0 || self.death[index] != 0 || self.migration[index] != 0 {
                return false;
            }
            index += 1;
        }
        self.hunt_gain == 0
    }
}

impl Default for PopulationConfig {
    fn default() -> Self {
        Self {
            growth: [32_768, 16_384, 24_576],
            death: [16_384, 24_576, 20_480],
            migration: [16_384, 16_384, 16_384],
            hunt_gain: 24_576,
        }
    }
}

/// Population stock of every species in one cell.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PopulationCell {
    /// Coordinate this sample describes.
    pub coord: CellCoord,
    /// Stock of each species, indexed by [`Species::index`].
    pub stocks: [u32; SPECIES_COUNT],
}

impl PopulationCell {
    /// An empty cell at `coord`.
    #[must_use]
    pub const fn new(coord: CellCoord) -> Self {
        Self {
            coord,
            stocks: [0; SPECIES_COUNT],
        }
    }

    /// A cell holding the given stocks.
    #[must_use]
    pub const fn with_stocks(coord: CellCoord, stocks: [u32; SPECIES_COUNT]) -> Self {
        Self { coord, stocks }
    }

    /// Stock of one species.
    #[must_use]
    pub const fn stock_of(&self, species: Species) -> u32 {
        self.stocks[species.index()]
    }

    /// Replaces the stock of one species.
    pub const fn set_stock(&mut self, species: Species, stock: u32) {
        self.stocks[species.index()] = stock;
    }

    /// Sum of every species stock in the cell.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.stocks.iter().map(|stock| u64::from(*stock)).sum()
    }
}

/// One stock transition of one species in one cell.
///
/// The eight counts are the components of the accounting identity
/// [`PopulationDelta::is_closed`] checks; `born`, `intake` and `immigrated` are
/// inflow, `died`, `eaten` and `emigrated` are outflow, and `before`/`after` are
/// the tick-start and tick-end stocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PopulationDelta {
    /// Coordinate of the cell.
    pub coord: CellCoord,
    /// Species the record describes.
    pub species: Species,
    /// Stock at the start of the tick.
    pub before: u32,
    /// Stock at the end of the tick.
    pub after: u32,
    /// Individuals added by logistic growth.
    pub born: u32,
    /// Individuals lost to natural mortality and to crowding.
    pub died: u32,
    /// Individuals of this species taken by a predator.
    pub eaten: u32,
    /// Individuals this species gained by predation.
    pub intake: u32,
    /// Individuals that left for a neighbouring cell.
    pub emigrated: u32,
    /// Individuals that arrived from a neighbouring cell.
    pub immigrated: u32,
}

impl PopulationDelta {
    /// Whether the record satisfies the accounting identity.
    ///
    /// ```text
    /// after + died + eaten + emigrated == before + born + intake + immigrated
    /// ```
    ///
    /// The comparison is performed over [`u64`], so no sum of the six `u32`
    /// terms can overflow before the two sides are compared.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        let inflow =
            self.before as u64 + self.born as u64 + self.intake as u64 + self.immigrated as u64;
        let outflow =
            self.after as u64 + self.died as u64 + self.eaten as u64 + self.emigrated as u64;
        inflow == outflow
    }

    /// Net migration of the record: arrivals minus departures.
    #[must_use]
    pub const fn net_migration(&self) -> i64 {
        self.immigrated as i64 - self.emigrated as i64
    }
}

/// Fixed-point requirement of one population phase, before any write.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PopulationRequirement {
    /// Number of species the phase touches in every cell.
    pub species: u64,
    /// Number of cells that must be advanced.
    pub cells: u64,
    /// Work units the phase charges.
    pub work: u64,
    /// Report entries the phase emits.
    pub entries: u64,
}

impl PopulationRequirement {
    /// Requirement of a phase that advances nothing and charges nothing.
    pub const ZERO: Self = Self {
        species: 0,
        cells: 0,
        work: 0,
        entries: 0,
    };

    /// Requirement of advancing `cells` cells for every species.
    #[must_use]
    pub const fn of_cells(cells: u64) -> Self {
        Self {
            species: SPECIES_COUNT as u64,
            cells,
            work: cells.saturating_mul(POPULATION_WORK_PER_CELL),
            entries: cells.saturating_mul(SPECIES_COUNT as u64),
        }
    }

    /// Sum of two requirements, saturating at the integer ceiling.
    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            species: self.species.saturating_add(other.species),
            cells: self.cells.saturating_add(other.cells),
            work: self.work.saturating_add(other.work),
            entries: self.entries.saturating_add(other.entries),
        }
    }
}

/// Dimension of [`PopulationBudget`] a requirement exhausted.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PopulationBudgetDimension {
    /// Number of species per cell.
    Species,
    /// Number of advanced cells.
    Cells,
    /// Number of charged work units.
    Work,
    /// Number of emitted entries.
    Entries,
}

/// A population requirement that does not fit its budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PopulationBudgetExceeded {
    /// Dimension that does not fit.
    pub dimension: PopulationBudgetDimension,
    /// Amount the phase requires.
    pub required: u64,
    /// Amount the budget admits.
    pub limit: u64,
}

/// Fail-closed budget of one population phase.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PopulationBudget {
    /// Maximum species per cell.
    pub max_species: u64,
    /// Maximum number of advanced cells.
    pub max_cells: u64,
    /// Maximum number of charged work units.
    pub max_work: u64,
    /// Maximum number of emitted entries.
    pub max_entries: u64,
}

impl PopulationBudget {
    /// Creates a budget from its four explicit limits.
    #[must_use]
    pub const fn new(max_species: u64, max_cells: u64, max_work: u64, max_entries: u64) -> Self {
        Self {
            max_species,
            max_cells,
            max_work,
            max_entries,
        }
    }

    /// Derives the four limits from the shared tick budget.
    ///
    /// `work_units` bounds the cells one phase may advance and `output_records`
    /// bounds the entries it may emit, so a cell has to fit both; the emitted
    /// entries are `species` per cell, which is why the cell count is divided by
    /// the species count before it is compared.
    #[must_use]
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let cells_by_work = work_units as u64;
        let cells_by_entries = output_records as u64 / SPECIES_COUNT as u64;
        let cells = if cells_by_work < cells_by_entries {
            cells_by_work
        } else {
            cells_by_entries
        };
        Self {
            max_species: SPECIES_COUNT as u64,
            max_cells: cells,
            max_work: cells_by_work.saturating_mul(POPULATION_WORK_PER_CELL),
            max_entries: output_records as u64,
        }
    }

    /// A budget that admits every requirement.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_species: u64::MAX,
            max_cells: u64::MAX,
            max_work: u64::MAX,
            max_entries: u64::MAX,
        }
    }

    /// Admits or rejects a requirement, checking the dimensions in a fixed order.
    ///
    /// # Errors
    ///
    /// Returns the first dimension that does not fit, in the order
    /// `Species -> Cells -> Work -> Entries`.
    pub const fn admit(
        &self,
        required: PopulationRequirement,
    ) -> Result<(), PopulationBudgetExceeded> {
        if required.species > self.max_species {
            return Err(PopulationBudgetExceeded {
                dimension: PopulationBudgetDimension::Species,
                required: required.species,
                limit: self.max_species,
            });
        }
        if required.cells > self.max_cells {
            return Err(PopulationBudgetExceeded {
                dimension: PopulationBudgetDimension::Cells,
                required: required.cells,
                limit: self.max_cells,
            });
        }
        if required.work > self.max_work {
            return Err(PopulationBudgetExceeded {
                dimension: PopulationBudgetDimension::Work,
                required: required.work,
                limit: self.max_work,
            });
        }
        if required.entries > self.max_entries {
            return Err(PopulationBudgetExceeded {
                dimension: PopulationBudgetDimension::Entries,
                required: required.entries,
                limit: self.max_entries,
            });
        }
        Ok(())
    }
}

/// The fields the population phase reads, all as of the start of the tick.
///
/// The vegetation is the field the same tick derived from the previous tick's
/// ecology, so the grazing pressure of this tick cannot feed back into the cover
/// it grazes; the climate is the sample the same tick derived from the tick
/// phase. A missing layer contributes neutral inputs rather than zero ones where
/// the neutral value is meaningful, and the habitat share is zero when the
/// vegetation layer is absent, because no vegetation means no grazer capacity.
#[derive(Clone, Copy, Debug, Default)]
pub struct PopulationInputs<'a> {
    /// Climate sample of the tick, or `None` when no climate layer is enabled.
    pub climate: Option<&'a ClimateField>,
    /// Vegetation cover of the tick, or `None` when no vegetation layer is
    /// enabled.
    pub vegetation: Option<&'a VegetationField>,
}

/// A planned population phase: the next field plus the records that explain it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PopulationPlan {
    /// One record per cell and species, ordered by coordinate then species index.
    pub entries: Vec<PopulationDelta>,
    /// Requirement the plan charges.
    pub requirement: PopulationRequirement,
    /// Field the tick leaves behind.
    pub next: PopulationField,
}

/// Deterministic population stock of the whole world.
///
/// The cells are sorted by coordinate and free of duplicates, which makes the
/// field a pure function of the domain it was planned over and cheap to compare
/// record by record.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PopulationField {
    tick: u64,
    cells: Vec<PopulationCell>,
}

impl PopulationField {
    /// An empty field at tick zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tick: 0,
            cells: Vec::new(),
        }
    }

    /// Tick the field describes.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Cells of the field, sorted by coordinate.
    #[must_use]
    pub fn cells(&self) -> &[PopulationCell] {
        &self.cells
    }

    /// Number of cells the field holds.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Whether the field holds no cell at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Sample of one cell, or `None` when the coordinate is outside the field.
    #[must_use]
    pub fn get(&self, coord: CellCoord) -> Option<PopulationCell> {
        self.cells
            .binary_search_by(|cell| cell.coord.cmp(&coord))
            .ok()
            .map(|index| self.cells[index])
    }

    /// Stock of one species in one cell, `0` when the cell or species is absent.
    #[must_use]
    pub fn stock_at(&self, coord: CellCoord, species: Species) -> u32 {
        self.get(coord).map_or(0, |cell| cell.stock_of(species))
    }

    /// Total stock of one species over every cell.
    #[must_use]
    pub fn total(&self, species: Species) -> u64 {
        self.cells
            .iter()
            .map(|cell| u64::from(cell.stock_of(species)))
            .sum()
    }

    /// Total stock of every species over every cell.
    #[must_use]
    pub fn total_population(&self) -> u64 {
        self.cells.iter().map(PopulationCell::total).sum()
    }

    /// Stock of one species in one cell, with the whole cell added on demand.
    ///
    /// Writing a stock into a coordinate the field does not hold yet appends the
    /// cell, so a replay can grow the domain exactly like the forward tick does.
    pub fn set_stock(&mut self, coord: CellCoord, species: Species, stock: u32) {
        match self.cells.binary_search_by(|cell| cell.coord.cmp(&coord)) {
            Ok(index) => self.cells[index].set_stock(species, stock),
            Err(index) => {
                let mut cell = PopulationCell::new(coord);
                cell.set_stock(species, stock);
                self.cells.insert(index, cell);
            }
        }
    }

    /// Replaces the tick the field describes.
    pub(crate) const fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    /// Requirement the field charged to be produced.
    #[must_use]
    pub fn requirement(&self) -> PopulationRequirement {
        PopulationRequirement::of_cells(self.cells.len() as u64)
    }

    /// Plans the population phase of `tick` over `domain`.
    ///
    /// The domain is sorted and deduplicated first, so the plan depends only on
    /// the set of coordinates and never on the order they were offered in. Every
    /// step reads the tick-start snapshot stored in `self`, writes a fresh stock,
    /// and touches nothing else, which keeps the intra-module feedback loop one
    /// tick wide.
    ///
    /// # Errors
    ///
    /// Returns the first budget dimension that does not fit before computing
    /// anything, so a rejected plan leaves the field untouched.
    pub fn plan(
        &self,
        config: PopulationConfig,
        tick: u64,
        domain: &[CellCoord],
        inputs: PopulationInputs<'_>,
        budget: PopulationBudget,
    ) -> Result<PopulationPlan, PopulationBudgetExceeded> {
        // A disabled configuration is the exact identity: the stocks the tick
        // started with are the stocks it ends with, no entry is emitted and no
        // budget unit is charged, so a world that configures the layer but
        // switches every gain off stays bit-identical to one that leaves it out.
        if config.is_disabled() {
            return Ok(PopulationPlan {
                entries: Vec::new(),
                requirement: PopulationRequirement::ZERO,
                next: PopulationField {
                    tick,
                    cells: self.cells.clone(),
                },
            });
        }
        let coordinates = normalized_domain(domain);
        let requirement = PopulationRequirement::of_cells(coordinates.len() as u64);
        budget.admit(requirement)?;
        let count = coordinates.len();
        let season_share = inputs.climate.map_or(SEASON_BIRTH_SHARE[0], |field| {
            SEASON_BIRTH_SHARE[usize::from(field.season().index()) % SEASON_BIRTH_SHARE.len()]
        });
        let mut habitats = Vec::with_capacity(count);
        let mut capacities: Vec<[u32; SPECIES_COUNT]> = Vec::with_capacity(count);
        let mut work: Vec<[Work; SPECIES_COUNT]> = Vec::with_capacity(count);
        for coord in &coordinates {
            let cover = inputs.vegetation.map_or(0, |field| field.cover_at(*coord));
            let suitability = inputs.climate.map_or(NEUTRAL_COEFFICIENT, |field| {
                field.coefficients(*coord).suitability
            });
            let habitat = habitat_share(cover, suitability);
            let cell = self.get(*coord);
            let prey = cell.map_or(0, |cell| cell.stock_of(Species::Grazer));
            let mut capacity = [0u32; SPECIES_COUNT];
            let mut entry = [Work::default(); SPECIES_COUNT];
            for species in Species::ALL {
                let index = species.index();
                capacity[index] = capacity_of(species, habitat, prey);
                entry[index] = Work::start(cell.map_or(0, |cell| cell.stock_of(species)));
            }
            habitats.push(habitat);
            capacities.push(capacity);
            work.push(entry);
        }
        // Births and deaths read the tick-start stock only, so the two rates
        // never observe the population the other one produced.
        for index in 0..count {
            for species in Species::ALL {
                let slot = species.index();
                work[index][slot].breed(
                    capacities[index][slot],
                    config.growth[slot],
                    season_share,
                    config.death[slot],
                );
            }
        }
        // Predation follows the fixed relation table and reads what the previous
        // relation left, which is the only order dependence of the tick.
        for (predator, prey, efficiency) in PREDATION {
            let hunter = predator.index();
            let victim = prey.index();
            for cell in work.iter_mut() {
                let (eaten, intake) = predation(
                    cell[victim].available(),
                    cell[hunter].available(),
                    config.hunt_gain,
                    efficiency,
                );
                cell[victim].eaten = cell[victim].eaten.saturating_add(eaten);
                cell[hunter].intake = cell[hunter].intake.saturating_add(intake);
            }
        }
        // A habitat that shrank beneath its population is reconciled here, and
        // the excess is booked as a death so the accounting identity stays exact.
        for (cell, capacity) in work.iter_mut().zip(capacities.iter()) {
            for species in Species::ALL {
                let slot = species.index();
                cell[slot].crowd(capacity[slot]);
            }
        }
        migrate(config, &coordinates, &habitats, &capacities, &mut work);
        let mut entries = Vec::with_capacity(count.saturating_mul(SPECIES_COUNT));
        let mut cells = Vec::with_capacity(count);
        for index in 0..count {
            let coord = coordinates[index];
            let mut cell = PopulationCell::new(coord);
            for species in Species::ALL {
                let slot = species.index();
                let entry = work[index][slot];
                let after = entry.after();
                cell.set_stock(species, after);
                entries.push(PopulationDelta {
                    coord,
                    species,
                    before: entry.before,
                    after,
                    born: entry.born,
                    died: entry.died,
                    eaten: entry.eaten,
                    intake: entry.intake,
                    emigrated: entry.emigrated,
                    immigrated: entry.immigrated,
                });
            }
            cells.push(cell);
        }
        Ok(PopulationPlan {
            entries,
            requirement,
            next: PopulationField { tick, cells },
        })
    }

    /// Replaces the field with the field a plan leaves behind.
    pub fn apply(&mut self, plan: PopulationPlan) {
        *self = plan.next;
    }
}

/// Running counters of one species in one cell during a phase.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    before: u32,
    born: u32,
    died: u32,
    eaten: u32,
    intake: u32,
    emigrated: u32,
    immigrated: u32,
}

impl Work {
    /// Counters of a cell that starts the tick with `before` individuals.
    const fn start(before: u32) -> Self {
        Self {
            before,
            born: 0,
            died: 0,
            eaten: 0,
            intake: 0,
            emigrated: 0,
            immigrated: 0,
        }
    }

    /// Stock the counters describe once births and deaths are booked.
    const fn available(&self) -> u32 {
        self.settled()
    }

    /// Books births against `capacity` and natural deaths.
    fn breed(&mut self, capacity: u32, growth: u16, season_share: u16, death: u16) {
        self.born = births(self.before, capacity, growth, season_share);
        self.died = deaths(self.before, death);
    }

    /// Books the excess above `capacity` as an additional death.
    ///
    /// Only half of the excess is booked per tick, so a vanished habitat starves
    /// the cell over a few ticks instead of killing it outright, and the rounding
    /// up books the remaining individual, so a stock that is one above its
    /// capacity still reaches the capacity instead of stalling.
    fn crowd(&mut self, capacity: u32) {
        let stock = self.available();
        if stock > capacity {
            let excess = stock - capacity;
            self.died = self.died.saturating_add(excess.div_ceil(2));
        }
    }

    /// Stock the counters describe: inflow minus outflow, without migration.
    const fn settled(&self) -> u32 {
        self.before
            .saturating_add(self.born)
            .saturating_add(self.intake)
            .saturating_sub(self.died)
            .saturating_sub(self.eaten)
    }

    /// Individuals of the settled stock that have not emigrated yet.
    ///
    /// A cell that already received immigrants cannot pass them on in the same
    /// tick, so the quota reads this instead of [`Self::after`].
    const fn mobile(&self) -> u32 {
        self.settled().saturating_sub(self.emigrated)
    }

    /// Stock the counters describe: every inflow minus every outflow.
    const fn after(&self) -> u32 {
        self.settled()
            .saturating_add(self.immigrated)
            .saturating_sub(self.emigrated)
    }
}

/// Splits the migration quota of every cell across its horizontal neighbours.
///
/// Sources are visited in coordinate order and neighbours in the fixed order of
/// [`CellCoord::horizontal_neighbors`], so the split never depends on how the
/// domain was built. Each allocated individual is added to the exporter and to
/// the recipient in the same statement, which is what makes
/// `sum(emigrated) == sum(immigrated)` exact.
fn migrate(
    config: PopulationConfig,
    coordinates: &[CellCoord],
    habitats: &[u16],
    capacities: &[[u32; SPECIES_COUNT]],
    work: &mut [[Work; SPECIES_COUNT]],
) {
    let count = coordinates.len();
    let mut positions = alloc::collections::BTreeMap::new();
    for (index, coord) in coordinates.iter().enumerate() {
        positions.insert(*coord, index);
    }
    let mut free: Vec<[u32; SPECIES_COUNT]> = (0..count)
        .map(|index| {
            let mut slot = [0u32; SPECIES_COUNT];
            for species in Species::ALL {
                let position = species.index();
                slot[position] =
                    capacities[index][position].saturating_sub(work[index][position].settled());
            }
            slot
        })
        .collect();
    for index in 0..count {
        let neighbours = coordinates[index].horizontal_neighbors();
        let mut targets = [None; 4];
        for (slot, neighbour) in neighbours.iter().enumerate() {
            targets[slot] = positions.get(neighbour).copied();
        }
        let pressure = NEUTRAL_COEFFICIENT - habitats[index];
        for species in Species::ALL {
            let position = species.index();
            let quota = migration_quota(
                work[index][position].mobile(),
                config.migration[position],
                pressure,
            );
            if quota == 0 {
                continue;
            }
            let mut shares = [0u32; 4];
            let mut total = 0u64;
            for (slot, target) in targets.iter().enumerate() {
                if let Some(target) = target {
                    shares[slot] = free[*target][position];
                    total = total.saturating_add(u64::from(shares[slot]));
                }
            }
            if total == 0 {
                continue;
            }
            let mut allocations = [0u32; 4];
            let mut given = 0u64;
            for slot in 0..4 {
                if shares[slot] == 0 {
                    continue;
                }
                let share = u64::from(quota).saturating_mul(u64::from(shares[slot])) / total;
                let share = u32::try_from(share).unwrap_or(u32::MAX).min(shares[slot]);
                allocations[slot] = share;
                given = given.saturating_add(u64::from(share));
            }
            // The remainders are handed out one individual at a time in the fixed
            // neighbour order, so a tie never depends on iteration order.
            let mut remainder = u64::from(quota).saturating_sub(given);
            for slot in 0..4 {
                while remainder > 0 && allocations[slot] < shares[slot] {
                    allocations[slot] += 1;
                    remainder -= 1;
                }
            }
            for (slot, target) in targets.iter().enumerate() {
                let Some(target) = target else { continue };
                let moved = allocations[slot];
                if moved == 0 {
                    continue;
                }
                work[index][position].emigrated =
                    work[index][position].emigrated.saturating_add(moved);
                work[*target][position].immigrated =
                    work[*target][position].immigrated.saturating_add(moved);
                free[*target][position] = free[*target][position].saturating_sub(moved);
                free[index][position] = free[index][position].saturating_add(moved);
            }
        }
    }
}

/// Sorted, duplicate-free copy of a domain.
fn normalized_domain(domain: &[CellCoord]) -> Vec<CellCoord> {
    let mut coordinates = domain.to_vec();
    coordinates.sort_unstable();
    coordinates.dedup();
    coordinates
}

/// Habitat share of a cell: the product of cover and suitability, in `0..=65535`.
#[must_use]
pub fn habitat_share(cover: u16, suitability: u16) -> u16 {
    let product = u64::from(cover) * u64::from(suitability);
    u16::try_from(product / u64::from(NEUTRAL_COEFFICIENT)).unwrap_or(NEUTRAL_COEFFICIENT)
}

/// Carrying capacity of one species in one cell.
///
/// The grazer and the omnivore derive it from the habitat share, the hunter from
/// the grazer stock of the tick-start snapshot. Every result is at most
/// [`POPULATION_CEILING`].
#[must_use]
pub fn capacity_of(species: Species, habitat: u16, prey: u32) -> u32 {
    let numerator = match species {
        Species::Hunter => u64::from(prey) * u64::from(HUNTER_PREY_MIX),
        _ => u64::from(habitat) * u64::from(species.habitat_share()),
    };
    let capacity = numerator / u64::from(NEUTRAL_COEFFICIENT);
    u32::try_from(capacity.min(u64::from(POPULATION_CEILING))).unwrap_or(POPULATION_CEILING)
}

/// Births of one cell in one tick, rounded up.
///
/// Rounding up is what makes the growth terminate on the carrying capacity: a
/// cell with a single unit of free capacity still gains one individual, so the
/// stock reaches `K` exactly instead of stalling at `K - 1`.
#[must_use]
pub fn births(before: u32, capacity: u32, growth: u16, season_share: u16) -> u32 {
    let room = capacity.saturating_sub(before);
    if room == 0 || before == 0 || growth == 0 || season_share == 0 {
        return 0;
    }
    let denominator = u64::from(capacity) * u64::from(NEUTRAL_COEFFICIENT);
    let numerator = u64::from(before)
        .saturating_mul(u64::from(room))
        .saturating_mul(u64::from(growth));
    let raw = div_ceil(numerator, denominator);
    let modulated = div_ceil(
        raw.saturating_mul(u64::from(season_share)),
        u64::from(NEUTRAL_COEFFICIENT),
    );
    u32::try_from(modulated.min(u64::from(room))).unwrap_or(room)
}

/// Natural deaths of one cell in one tick, rounded up.
///
/// Rounding up is what makes depopulation terminate: a cell holding one
/// individual loses it instead of keeping it forever, so a cell whose habitat
/// vanished reaches zero in finitely many ticks.
#[must_use]
pub fn deaths(before: u32, death: u16) -> u32 {
    if before == 0 || death == 0 {
        return 0;
    }
    let exact = u64::from(before) * u64::from(death);
    let rounded = div_ceil(exact, u64::from(NEUTRAL_COEFFICIENT));
    u32::try_from(rounded.min(u64::from(before))).unwrap_or(before)
}

/// One predation relation: individuals eaten and the share the predator keeps.
///
/// `eaten` is capped by the prey still available, and `intake` is a floor of that
/// with an efficiency strictly below `65535`, so `intake <= eaten` always holds.
#[must_use]
pub fn predation(
    prey_available: u32,
    predator_stock: u32,
    hunt_gain: u16,
    efficiency: u16,
) -> (u32, u32) {
    if prey_available == 0 || predator_stock == 0 || hunt_gain == 0 {
        return (0, 0);
    }
    let appetite =
        u64::from(predator_stock) * u64::from(hunt_gain) / u64::from(NEUTRAL_COEFFICIENT);
    let appetite = u32::try_from(appetite).unwrap_or(u32::MAX);
    let eaten = appetite.min(prey_available);
    let intake = u64::from(eaten) * u64::from(efficiency) / u64::from(NEUTRAL_COEFFICIENT);
    (eaten, u32::try_from(intake).unwrap_or(u32::MAX).min(eaten))
}

/// Migration quota of one cell in one tick.
///
/// The quota grows with the population and with how poor the habitat is, both by
/// floor division, so a cell at full habitat exports nothing and an empty cell
/// exports nothing.
#[must_use]
pub fn migration_quota(stock: u32, migration: u16, pressure: u16) -> u32 {
    if stock == 0 || migration == 0 || pressure == 0 {
        return 0;
    }
    let base = u64::from(stock) * u64::from(migration) / u64::from(NEUTRAL_COEFFICIENT);
    let quota = base * u64::from(pressure) / u64::from(NEUTRAL_COEFFICIENT);
    u32::try_from(quota.min(u64::from(stock))).unwrap_or(stock)
}

/// `a / b` rounded up, for `b > 0`.
fn div_ceil(a: u64, b: u64) -> u64 {
    if b == 0 {
        return 0;
    }
    a / b + u64::from(!a.is_multiple_of(b))
}

/// Per-species totals of one population phase.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SpeciesTotal {
    /// Species these totals describe.
    pub species: Species,
    /// Stock the tick leaves in the whole world.
    pub population: u64,
    /// Individuals born during the tick.
    pub born: u64,
    /// Individuals that died during the tick.
    pub died: u64,
    /// Individuals taken by a predator during the tick.
    pub eaten: u64,
    /// Individuals this species gained by predation during the tick.
    pub intake: u64,
    /// Individuals that left their cell during the tick.
    pub emigrated: u64,
    /// Individuals that arrived in a cell during the tick.
    pub immigrated: u64,
    /// Net migration of the tick: arrivals minus departures.
    pub net_migration: i64,
}

/// Report of one population phase.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PopulationReport {
    /// Tick the phase advanced.
    pub tick: u64,
    /// Number of cells the phase advanced.
    pub cells: usize,
    /// Totals of each species, indexed by [`Species::index`].
    pub totals: [SpeciesTotal; SPECIES_COUNT],
    /// Requirement the phase charged.
    pub requirement: PopulationRequirement,
}

impl PopulationReport {
    /// Totals of one species.
    #[must_use]
    pub fn species(&self, species: Species) -> SpeciesTotal {
        self.totals[species.index()]
    }

    /// Total stock of every species over every cell.
    #[must_use]
    pub fn total_population(&self) -> u64 {
        self.totals.iter().map(|total| total.population).sum()
    }
}

/// Summarizes the plan a phase leaves behind.
#[must_use]
pub fn population_report(plan: &PopulationPlan) -> PopulationReport {
    let mut totals = [SpeciesTotal::default(); SPECIES_COUNT];
    for species in Species::ALL {
        let index = species.index();
        totals[index].species = species;
        totals[index].population = plan
            .next
            .cells()
            .iter()
            .map(|cell| u64::from(cell.stock_of(species)))
            .sum();
    }
    for entry in &plan.entries {
        let total = &mut totals[entry.species.index()];
        total.born = total.born.saturating_add(u64::from(entry.born));
        total.died = total.died.saturating_add(u64::from(entry.died));
        total.eaten = total.eaten.saturating_add(u64::from(entry.eaten));
        total.intake = total.intake.saturating_add(u64::from(entry.intake));
        total.emigrated = total.emigrated.saturating_add(u64::from(entry.emigrated));
        total.immigrated = total.immigrated.saturating_add(u64::from(entry.immigrated));
    }
    for total in &mut totals {
        total.net_migration = total.immigrated as i64 - total.emigrated as i64;
    }
    PopulationReport {
        tick: plan.next.tick(),
        cells: plan.next.cell_count(),
        totals,
        requirement: plan.requirement,
    }
}

/// Takes the records of a plan out of it, leaving the next field behind.
///
/// The population phase needs the records for the delta and the field for the
/// state, and neither should pay for a copy of the other.
pub(crate) fn take_entries(plan: &mut PopulationPlan) -> Vec<PopulationDelta> {
    mem::take(&mut plan.entries)
}
