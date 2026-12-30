//! Deterministic vegetation cover field.
//!
//! A [`VegetationField`] is a pure fold over the sampled [`ClimateField`]: for
//! every climate cell it derives a [`crate::Biome`], an integer cover share in
//! `0..=65_535` and a growth gate the ecology phase may multiply its growth
//! with. Nothing in the field reads a clock, a random source or a hash map, and
//! the domain is the sorted climate domain, so two runs over the same inputs
//! produce bit-identical fields.
//!
//! # Cover formula
//!
//! For a cell `c` with biome `b = classify(sample(c))`, ecology vigour `v`,
//! climate suitability `s` and slope share `t`, the cover is
//!
//! ```text
//! base      = apply_coefficient(b.base_cover(), config.base_gain)
//! ecology   = apply_coefficient(v,               config.ecology_gain)
//! content   = min(base + ecology, 65_535)
//! slope     = blend_coefficient(config.slope_gain, t)
//! cover     = apply_coefficient(content, slope)  scaled by s
//! gate      = blend_coefficient(config.growth_gain, cover)
//! ```
//!
//! Every step is clamped to `0..=65_535` and monotone non-decreasing in its
//! value argument, which is the structural reason the cover cannot leave the
//! range and cannot fall when precipitation or vigour rises. The ramp from
//! mature to bare terrain is carried by the slope share `t`, which is
//! non-increasing in slope, so a steeper cell never carries more cover than a
//! flatter one at the same atmosphere.
//!
//! # Disabled vegetation
//!
//! `config.growth_gain == 0` makes [`blend_coefficient`] return
//! [`NEUTRAL_COEFFICIENT`] exactly, and `apply_coefficient(x, 65_535) == x`, so
//! a simulation without a vegetation configuration feeds the ecology phase a
//! neutral gate and therefore reproduces the pre-vegetation baseline bit for
//! bit. That equality is asserted as executable evidence.

use alloc::vec::Vec;

use crate::biome::{classify, Biome, BiomeSample};
use crate::climate::{apply_coefficient, blend_coefficient, ClimateField, NEUTRAL_COEFFICIENT};
use crate::ecology::EcologyField;
use crate::hydrology::HydrologyField;
use crate::types::CellCoord;

/// Work units one sampled vegetation cell charges.
pub const VEGETATION_WORK_PER_CELL: u64 = 6;

/// Bytes one encoded vegetation entry occupies.
///
/// An entry is a coordinate (three `i32` values, 12 bytes), the biome index
/// (one byte), the cover and the growth gate (two `u16` values each, 4 bytes).
pub const VEGETATION_ENTRY_BYTES: u64 = 17;

/// Slope at which terrain counts as fully steep, in milli-units.
///
/// `2_000` is a rise of two cells per cell of run, roughly 63 degrees. Steeper
/// terrain saturates instead of scaling further, which keeps the slope share
/// inside `0..=65_535` for any elevation difference.
pub const SLOPE_CEILING_MILLI: u32 = 2_000;

/// Rise credited per metre of elevation difference, in milli-units.
pub const SLOPE_MILLI_PER_METRE: u32 = 1_000;

/// Deterministic vegetation tuning.
///
/// Each gain blends one input with the neutral coefficient through
/// [`blend_coefficient`]: a gain of `0` ignores the input, a gain of `65_535`
/// takes it in full. The all-zero configuration is [`VegetationConfig::default`]
/// and disables vegetation entirely.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VegetationConfig {
    /// Share of the biome base cover admitted.
    pub base_gain: u16,
    /// Share of the ecology vigour admitted.
    pub ecology_gain: u16,
    /// Share of the slope shading admitted.
    pub slope_gain: u16,
    /// Share of the cover admitted as an ecology growth gate.
    pub growth_gain: u16,
}

impl VegetationConfig {
    /// Creates an explicit configuration.
    #[must_use]
    pub const fn new(base_gain: u16, ecology_gain: u16, slope_gain: u16, growth_gain: u16) -> Self {
        Self {
            base_gain,
            ecology_gain,
            slope_gain,
            growth_gain,
        }
    }

    /// Configuration that disables every vegetation influence.
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new(0, 0, 0, 0)
    }

    /// Whether the configuration leaves both cover and growth gate neutral.
    #[must_use]
    pub const fn is_disabled(&self) -> bool {
        self.base_gain == 0
            && self.ecology_gain == 0
            && self.slope_gain == 0
            && self.growth_gain == 0
    }
}

/// Terrain slope in milli-units around one coordinate.
///
/// The slope is the largest absolute elevation difference to the four
/// horizontal neighbors, in metres per cell of run, expressed in milli-units
/// and capped at [`SLOPE_CEILING_MILLI`]. A coordinate without a hydrology cell
/// or without sampled neighbors is flat.
#[must_use]
pub fn slope_milli(hydrology: &HydrologyField, coord: CellCoord) -> u32 {
    let Some(center) = hydrology.get(coord) else {
        return 0;
    };
    let mut steepest = 0;
    for neighbor in coord.horizontal_neighbors() {
        if let Some(cell) = hydrology.get(neighbor) {
            let rise = center
                .elevation
                .abs_diff(cell.elevation)
                .saturating_mul(SLOPE_MILLI_PER_METRE);
            steepest = steepest.max(rise.min(SLOPE_CEILING_MILLI));
        }
    }
    steepest
}

/// Cover share of a slope: flat terrain keeps all of it, a cliff keeps none.
///
/// The share is non-increasing in `slope_milli` and saturates at
/// [`SLOPE_CEILING_MILLI`].
#[must_use]
pub fn slope_share(slope_milli: u32) -> u16 {
    let settled = u64::from(slope_milli.min(SLOPE_CEILING_MILLI));
    let loss = settled * u64::from(NEUTRAL_COEFFICIENT) / u64::from(SLOPE_CEILING_MILLI);
    u16::try_from(u64::from(NEUTRAL_COEFFICIENT) - loss).unwrap_or(0)
}

/// Ecology vigour of one coordinate: biomass relative to capacity, shaped by
/// fertility.
///
/// The vigour is zero outside the ecology domain, so a vegetation field never
/// invents biomass the ecology phase has not produced.
#[must_use]
pub fn vigor_at(ecology: &EcologyField, coord: CellCoord) -> u16 {
    let Some(cell) = ecology.get(coord) else {
        return 0;
    };
    if cell.capacity == 0 {
        return 0;
    }
    let share = u64::from(cell.biomass) * u64::from(NEUTRAL_COEFFICIENT) / u64::from(cell.capacity);
    let share = u16::try_from(share.min(u64::from(NEUTRAL_COEFFICIENT))).unwrap_or(0);
    u16::try_from(apply_coefficient(u32::from(share), cell.fertility)).unwrap_or(0)
}

/// Cover a sample derives at one atmosphere.
///
/// Returns the biome and the cover share; the cover is always inside
/// `0..=65_535`. See the module documentation for the formula. The vigour and
/// the suitability are separate arguments because the caller reads both from
/// the previous tick's end state, which is what keeps the feedback loop from
/// closing inside a single tick.
#[must_use]
pub fn cover_of(
    sample: BiomeSample,
    vigor: u16,
    suitability: u16,
    config: VegetationConfig,
) -> (Biome, u16) {
    let biome = classify(sample);
    let base = apply_coefficient(u32::from(biome.base_cover()), config.base_gain);
    let ecological = apply_coefficient(u32::from(vigor), config.ecology_gain);
    let content = base
        .saturating_add(ecological)
        .min(u32::from(NEUTRAL_COEFFICIENT));
    let shading = blend_coefficient(config.slope_gain, slope_share(sample.slope_milli));
    let shaded = apply_coefficient(content, shading);
    (
        biome,
        u16::try_from(apply_coefficient(shaded, suitability)).unwrap_or(0),
    )
}

/// Growth gate the ecology phase multiplies its potential with.
///
/// `config.growth_gain == 0` returns [`NEUTRAL_COEFFICIENT`] exactly, which
/// makes the gate a structural no-op.
#[must_use]
pub fn growth_gate(cover: u16, config: VegetationConfig) -> u16 {
    blend_coefficient(config.growth_gain, cover)
}

/// One sampled vegetation cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VegetationCell {
    /// Coordinate this cell describes.
    pub coord: CellCoord,
    /// Biome the cell classifies into.
    pub biome: Biome,
    /// Cover share in `0..=65_535`.
    pub cover: u16,
    /// Gate the ecology phase admits for this cell.
    pub growth_gate: u16,
}

/// Fixed-point requirement of one vegetation phase, before any write.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VegetationRequirement {
    /// Number of vegetation cells that must be derived.
    pub cells: u64,
    /// Work units the derivation charges.
    pub work: u64,
    /// Report entries the phase emits.
    pub entries: u64,
    /// Bytes the encoded field occupies.
    pub output_bytes: u64,
}

impl VegetationRequirement {
    /// Requirement of a phase that samples nothing and charges nothing.
    pub const ZERO: Self = Self {
        cells: 0,
        work: 0,
        entries: 0,
        output_bytes: 0,
    };

    /// Requirement of deriving `cells` cells.
    ///
    /// One cell charges [`VEGETATION_WORK_PER_CELL`] work units, emits one
    /// report entry and occupies [`VEGETATION_ENTRY_BYTES`] encoded bytes.
    #[must_use]
    pub const fn of_cells(cells: u64) -> Self {
        Self {
            cells,
            work: cells.saturating_mul(VEGETATION_WORK_PER_CELL),
            entries: cells,
            output_bytes: cells.saturating_mul(VEGETATION_ENTRY_BYTES),
        }
    }
}

/// Dimension of a vegetation budget that a phase overran.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum VegetationBudgetDimension {
    /// Distinct vegetation cells.
    Cells,
    /// Vegetation work units.
    Work,
    /// Vegetation report entries.
    Entries,
    /// Encoded output bytes.
    OutputBytes,
}

/// A vegetation phase that does not fit its budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VegetationBudgetExceeded {
    /// Dimension that overflowed.
    pub dimension: VegetationBudgetDimension,
    /// Units the phase would have needed.
    pub required: u64,
    /// Units the budget allows.
    pub limit: u64,
}

/// Fail-closed limits for one vegetation phase.
///
/// All four dimensions are checked, in the order cells, work, entries and
/// output bytes, and the first overrun aborts the phase before a single cell is
/// derived. The limits are independent on purpose: a domain can stay under the
/// cell limit while its encoded size is already unbounded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VegetationBudget {
    /// Largest number of derived cells.
    pub max_cells: u64,
    /// Largest number of vegetation work units.
    pub max_work: u64,
    /// Largest number of report entries.
    pub max_entries: u64,
    /// Largest number of encoded output bytes.
    pub max_output_bytes: u64,
}

impl VegetationBudget {
    /// Creates explicit limits.
    #[must_use]
    pub const fn new(
        max_cells: u64,
        max_work: u64,
        max_entries: u64,
        max_output_bytes: u64,
    ) -> Self {
        Self {
            max_cells,
            max_work,
            max_entries,
            max_output_bytes,
        }
    }

    /// Derives limits from the generic tick budget.
    ///
    /// The cell limit is the smaller of the work and output allowances, because
    /// one derived cell costs both at least one work unit and one report entry;
    /// the work limit follows the per-cell charge and the byte limit the encoded
    /// entry size. A [`crate::TickBudget`] therefore never admits a vegetation
    /// field that would outgrow its own work or output allowance.
    #[must_use]
    pub const fn from_work_units(work_units: u32, output_records: u32) -> Self {
        let cells = if work_units < output_records {
            work_units as u64
        } else {
            output_records as u64
        };
        Self {
            max_cells: cells,
            max_work: (work_units as u64).saturating_mul(VEGETATION_WORK_PER_CELL),
            max_entries: output_records as u64,
            max_output_bytes: (output_records as u64).saturating_mul(VEGETATION_ENTRY_BYTES),
        }
    }

    /// Admits a requirement, or reports the first dimension that overruns.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationBudgetExceeded`] when any of the four dimensions is
    /// strictly larger than its limit.
    pub const fn admit(
        &self,
        required: VegetationRequirement,
    ) -> Result<(), VegetationBudgetExceeded> {
        if required.cells > self.max_cells {
            return Err(VegetationBudgetExceeded {
                dimension: VegetationBudgetDimension::Cells,
                required: required.cells,
                limit: self.max_cells,
            });
        }
        if required.work > self.max_work {
            return Err(VegetationBudgetExceeded {
                dimension: VegetationBudgetDimension::Work,
                required: required.work,
                limit: self.max_work,
            });
        }
        if required.entries > self.max_entries {
            return Err(VegetationBudgetExceeded {
                dimension: VegetationBudgetDimension::Entries,
                required: required.entries,
                limit: self.max_entries,
            });
        }
        if required.output_bytes > self.max_output_bytes {
            return Err(VegetationBudgetExceeded {
                dimension: VegetationBudgetDimension::OutputBytes,
                required: required.output_bytes,
                limit: self.max_output_bytes,
            });
        }
        Ok(())
    }
}

/// Sample of the vegetation of one tick.
///
/// The cells follow the climate domain, which is sorted by coordinate and free
/// of duplicates, so the field depends only on the set of sampled coordinates
/// and never on the order they were offered in.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VegetationField {
    config: VegetationConfig,
    cells: Vec<VegetationCell>,
}

impl VegetationField {
    /// Derives the vegetation of every cell of `climate`.
    ///
    /// `ecology` is read from the previous tick's end state and `hydrology`
    /// supplies the terrain around each cell; neither is written here, so the
    /// derivation cannot close a feedback loop inside one tick.
    #[must_use]
    pub fn build(
        config: VegetationConfig,
        climate: &ClimateField,
        ecology: &EcologyField,
        hydrology: &HydrologyField,
    ) -> Self {
        let mut cells = Vec::with_capacity(climate.cell_count());
        for climate_cell in climate.cells() {
            let sample = BiomeSample::new(
                climate_cell.temperature_mdeg_c,
                climate_cell.precipitation_mm,
                climate_cell.altitude_m,
                slope_milli(hydrology, climate_cell.coord),
            );
            let (biome, cover) = cover_of(
                sample,
                vigor_at(ecology, climate_cell.coord),
                climate_cell.coefficients.suitability,
                config,
            );
            cells.push(VegetationCell {
                coord: climate_cell.coord,
                biome,
                cover,
                growth_gate: growth_gate(cover, config),
            });
        }
        Self { config, cells }
    }

    /// Derives the vegetation only if the budget admits the domain.
    ///
    /// Admission is decided from the climate cell count before a single cell is
    /// derived, so a rejected phase performs no work and writes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`VegetationBudgetExceeded`] when the domain overruns any of the
    /// four dimensions.
    pub fn try_build(
        config: VegetationConfig,
        climate: &ClimateField,
        ecology: &EcologyField,
        hydrology: &HydrologyField,
        budget: VegetationBudget,
    ) -> Result<Self, VegetationBudgetExceeded> {
        budget.admit(VegetationRequirement::of_cells(climate.cell_count() as u64))?;
        Ok(Self::build(config, climate, ecology, hydrology))
    }

    /// Configuration the field was derived with.
    #[must_use]
    pub const fn config(&self) -> VegetationConfig {
        self.config
    }

    /// Derivation cells, sorted by coordinate.
    #[must_use]
    pub fn cells(&self) -> &[VegetationCell] {
        &self.cells
    }

    /// Number of derived cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Cell of one coordinate, if the domain contained it.
    #[must_use]
    pub fn get(&self, coord: CellCoord) -> Option<VegetationCell> {
        self.cells
            .binary_search_by(|cell| cell.coord.cmp(&coord))
            .ok()
            .map(|index| self.cells[index])
    }

    /// Cover share at one coordinate, zero outside the derived domain.
    #[must_use]
    pub fn cover_at(&self, coord: CellCoord) -> u16 {
        self.get(coord).map_or(0, |cell| cell.cover)
    }

    /// Growth gate at one coordinate, neutral outside the derived domain.
    #[must_use]
    pub fn growth_gate_at(&self, coord: CellCoord) -> u16 {
        self.get(coord)
            .map_or(NEUTRAL_COEFFICIENT, |cell| cell.growth_gate)
    }

    /// Requirement the derived cells satisfy.
    #[must_use]
    pub fn requirement(&self) -> VegetationRequirement {
        VegetationRequirement::of_cells(self.cells.len() as u64)
    }

    /// Encodes the field as one fixed-size little-endian entry per cell.
    ///
    /// The encoding length is exactly [`VegetationRequirement::output_bytes`],
    /// which is what the budget checks before the field is built.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.cells.len() * VEGETATION_ENTRY_BYTES as usize);
        for cell in &self.cells {
            bytes.extend_from_slice(&cell.coord.x.to_le_bytes());
            bytes.extend_from_slice(&cell.coord.y.to_le_bytes());
            bytes.extend_from_slice(&cell.coord.z.to_le_bytes());
            bytes.push(cell.biome.index());
            bytes.extend_from_slice(&cell.cover.to_le_bytes());
            bytes.extend_from_slice(&cell.growth_gate.to_le_bytes());
        }
        bytes
    }
}
