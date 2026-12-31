use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::climate::{apply_coefficient, ClimateField};
use crate::cryosphere::{ice_suitability_at, IceConfig, SnowField};
use crate::disturbance::DisturbanceField;
use crate::hydrology::{HydrologyField, NutrientDelta};
use crate::sim::BudgetLedger;
use crate::types::{CellCoord, DirtyRegions, Region};
use crate::vegetation::VegetationField;

/// Integer ecological state stored at one simulation cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EcologyCell {
    /// Current biomass in arbitrary integer units.
    pub biomass: u32,
    /// Local fertility in the range 0..=65535.
    pub fertility: u16,
    /// Maximum biomass capacity.
    pub capacity: u32,
}

impl EcologyCell {
    /// Creates an ecological cell.
    pub const fn new(biomass: u32, fertility: u16, capacity: u32) -> Option<Self> {
        if capacity == 0 || biomass > capacity {
            None
        } else {
            Some(Self {
                biomass,
                fertility,
                capacity,
            })
        }
    }
}

/// Fixed-point parameters for deterministic ecological updates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EcologyConfig {
    /// Moisture at which growth is preferred, in 0..=65535.
    pub preferred_moisture: u16,
    /// Divisor applied to potential growth.
    pub growth_divisor: u16,
    /// Divisor applied to moisture stress.
    pub stress_divisor: u16,
}

impl EcologyConfig {
    /// Creates parameters, rejecting zero divisors.
    pub const fn new(
        preferred_moisture: u16,
        growth_divisor: u16,
        stress_divisor: u16,
    ) -> Option<Self> {
        if growth_divisor == 0 || stress_divisor == 0 {
            None
        } else {
            Some(Self {
                preferred_moisture,
                growth_divisor,
                stress_divisor,
            })
        }
    }
}

impl Default for EcologyConfig {
    fn default() -> Self {
        Self {
            preferred_moisture: 32_768,
            growth_divisor: 16,
            stress_divisor: 1_024,
        }
    }
}

/// A persistent biomass transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EcologyDelta {
    /// Changed coordinate.
    pub coord: CellCoord,
    /// Biomass before the update.
    pub before_biomass: u32,
    /// Biomass after the update.
    pub after_biomass: u32,
    /// Moisture used by the update.
    pub moisture: u16,
    /// Moisture stress used by the update.
    pub stress: u16,
}

/// Sparse ecological state.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EcologyField {
    cells: BTreeMap<CellCoord, EcologyCell>,
}

/// Borrowed per-tick inputs the ecology phase reads.
///
/// The hydrology state is the previous tick's end state, which is what makes
/// the moisture chain explicitly delayed by one tick. The climate sample is the
/// one built for the tick being simulated; it is a pure function of the tick
/// and the coordinate, so it never depends on the state it steers.
///
/// The vegetation sample is also read from the previous tick's end state: it is
/// derived from the ecology and hydrology fields as they stood before this
/// update began. The vegetation therefore gates growth with a value that cannot
/// depend on the growth it gates, which is the second half of the one-tick
/// delay that keeps the ecology feedback loop open.
pub(crate) struct EcologyInputs<'a> {
    /// Hydrology state the moisture of each cell is read from.
    pub hydrology: &'a HydrologyField,
    /// Climate sample applied as a vegetation-suitability coefficient.
    pub climate: Option<&'a ClimateField>,
    /// Vegetation sample applied as a growth-gate coefficient.
    pub vegetation: Option<&'a VegetationField>,
    /// Snow pack applied as a growth-reduction coefficient.
    ///
    /// The pack is the one the tick started with, so the reduction cannot
    /// depend on the growth it reduces. An empty pack reports the identity
    /// coefficient, which leaves the potential untouched.
    pub snow: Option<&'a SnowField>,
    /// Water-phase parameters applied as a growth-reduction coefficient.
    ///
    /// The ice side of a cell is not touched by routing, so reading it here
    /// reads the volume the tick started with. A cell without ice yields the
    /// identity coefficient.
    pub ice: Option<IceConfig>,
    /// Disturbance sample applied as two growth-reduction coefficients.
    ///
    /// A burn scar scales the climate suitability and the vegetation growth gate
    /// of the cell down, so a disturbed cell grows back only as fast as its
    /// surviving fertility and its scar allow. Both coefficients are the exact
    /// identity on a cell that no event touches, which keeps the layer a
    /// structural no-op when it is not configured.
    pub disturbance: Option<&'a DisturbanceField>,
}

impl EcologyField {
    /// Creates an empty ecological field.
    pub const fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
        }
    }

    /// Inserts or replaces an ecological cell.
    pub fn set(&mut self, coord: CellCoord, cell: EcologyCell) {
        self.cells.insert(coord, cell);
    }

    /// Returns an ecological cell by coordinate.
    pub fn get(&self, coord: CellCoord) -> Option<EcologyCell> {
        self.cells.get(&coord).copied()
    }

    /// Returns coordinates in stable map order, optionally clipped to a region.
    pub fn coordinates(&self, region: Option<Region>) -> Vec<CellCoord> {
        self.cells
            .keys()
            .copied()
            .filter(|coord| region.is_none_or(|bounds| bounds.contains(*coord)))
            .collect()
    }

    /// Returns the vegetation cover of a cell as a `0..=65535` fraction.
    ///
    /// Cover is derived from stored biomass and capacity, so it is a pure
    /// function of the ecological state rather than an extra field. A missing
    /// cell, or a cell whose capacity is zero, reports zero cover.
    pub fn cover_at(&self, coord: CellCoord) -> u16 {
        match self.cells.get(&coord) {
            Some(cell) if cell.capacity > 0 => {
                (u64::from(cell.biomass) * 65_535 / u64::from(cell.capacity)).min(65_535) as u16
            }
            _ => 0,
        }
    }

    /// Applies erosion and deposition fertility adjustments to stored cells.
    ///
    /// Cells without ecology are skipped, matching the moisture rule used by
    /// [`EcologyField::update`]: only existing ecological state reacts to the
    /// water-borne material of the tick.
    pub(crate) fn apply_nutrients(&mut self, deltas: &[NutrientDelta]) {
        for delta in deltas {
            let Some(cell) = self.cells.get_mut(&delta.coord) else {
                continue;
            };
            cell.fertility = nutrient_after(cell.fertility, delta.removed, delta.added);
        }
    }

    pub(crate) fn update(
        &mut self,
        config: EcologyConfig,
        inputs: EcologyInputs<'_>,
        region: Option<Region>,
        budget: &mut BudgetLedger,
        dirty: &mut DirtyRegions,
        output: &mut Vec<EcologyDelta>,
    ) {
        let coordinates = self.coordinates(region);
        let snapshot = self.cells.clone();
        for coord in coordinates {
            let Some(cell) = snapshot.get(&coord).copied() else {
                continue;
            };
            let moisture = inputs
                .hydrology
                .get(coord)
                .map(|water| {
                    if water.capacity == 0 {
                        0
                    } else {
                        ((u64::from(water.water) * 65_535) / u64::from(water.capacity)).min(65_535)
                            as u16
                    }
                })
                .unwrap_or(0);
            let stress = moisture.abs_diff(config.preferred_moisture);
            let neighbor_sum: u64 = coord
                .horizontal_neighbors()
                .into_iter()
                .filter_map(|neighbor| {
                    snapshot
                        .get(&neighbor)
                        .map(|value| u64::from(value.biomass))
                })
                .sum();
            let neighbor_average = (neighbor_sum / 4).min(u64::from(cell.capacity)) as u32;
            let potential = (u64::from(cell.fertility) * u64::from(moisture) / 65_535) as u32
                / u32::from(config.growth_divisor);
            let potential = match inputs.climate {
                Some(field) => apply_coefficient(potential, field.coefficients(coord).suitability),
                None => potential,
            };
            // A disturbance scar scales the climate suitability down before the
            // vegetation gate is applied: the scar is a property of the ground,
            // not of the stand, so it belongs on the same edge as the climate.
            let potential = match inputs.disturbance {
                Some(field) => apply_coefficient(potential, field.suitability_at(coord)),
                None => potential,
            };
            let potential = match inputs.vegetation {
                Some(field) => apply_coefficient(potential, field.growth_gate_at(coord)),
                None => potential,
            };
            let potential = match inputs.disturbance {
                Some(field) => apply_coefficient(potential, field.growth_gate_at(coord)),
                None => potential,
            };
            // A snow pack covers the ground and a frozen surface locks it, so
            // both reduce the growth potential by an integer coefficient. Each
            // is the exact identity for an empty pack or an ice-free cell.
            let potential = match inputs.snow {
                Some(field) => apply_coefficient(potential, field.suitability_at(coord)),
                None => potential,
            };
            let potential = match (inputs.ice, inputs.hydrology.get(coord)) {
                (Some(config), Some(cell)) => apply_coefficient(
                    potential,
                    ice_suitability_at(cell.water, cell.ice, config.suitability_gain),
                ),
                _ => potential,
            };
            let crowding_loss = neighbor_average.saturating_sub(cell.biomass) / 32;
            let stress_loss = u32::from(stress) / u32::from(config.stress_divisor);
            let growth = potential.min(cell.capacity.saturating_sub(cell.biomass));
            let after = cell
                .biomass
                .saturating_add(growth)
                .saturating_sub(crowding_loss.saturating_add(stress_loss));
            if after == cell.biomass {
                if budget.can_take(1, 0) {
                    budget.take(1, 0);
                }
                continue;
            }
            if !budget.can_take(1, 1) || !dirty.try_insert(Region::cell(coord)) {
                continue;
            }
            budget.take(1, 1);
            if let Some(current) = self.cells.get_mut(&coord) {
                current.biomass = after;
            }
            output.push(EcologyDelta {
                coord,
                before_biomass: cell.biomass,
                after_biomass: after,
                moisture,
                stress,
            });
        }
    }
}

/// Applies one erosion and deposition adjustment to a fertility value.
///
/// The adjustment is exact integer arithmetic clamped to the documented
/// `0..=65535` fertility window:
///
/// ```text
/// after = clamp(before - removed + added, 0, 65535)
/// ```
///
/// Sand and organic matter move mass exactly; fertility is a bounded index, so
/// a saturated cell loses the excess instead of leaving the window.
pub(crate) fn nutrient_after(before: u16, removed: u32, added: u32) -> u16 {
    let value = i64::from(before) - i64::from(removed) + i64::from(added);
    value.clamp(0, 65_535) as u16
}

/// Recovers the fertility a cell held before one transport adjustment.
///
/// Returns `None` when no in-window value reproduces `after`, which means the
/// forward tick saturated the fertility clamp and the pre-tick value is no
/// longer recoverable. Reverse and replay refuse that case instead of silently
/// restoring a wrong nutrient level.
pub(crate) fn nutrient_before(after: u16, removed: u32, added: u32) -> Option<u16> {
    let value = i64::from(after) + i64::from(removed) - i64::from(added);
    let candidate = u16::try_from(value).ok()?;
    (nutrient_after(candidate, removed, added) == after).then_some(candidate)
}
