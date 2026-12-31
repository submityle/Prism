use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::climate::{
    apply_coefficient, ClimateBudget, ClimateBudgetExceeded, ClimateConfig, ClimateField,
    ClimateRequirement, ANNUAL_PHASE_MDEG, NEUTRAL_COEFFICIENT,
};
use crate::cryosphere::{
    apply_ice, drain_coefficient, ice_coverage, ice_report, ice_suitability_at, plan_ice,
    plan_snow, snow_protection, snow_report, snow_suitability, CryosphereBudget,
    CryosphereBudgetExceeded, CryosphereRequirement, IceConfig, IceDelta, IceReport, SnowCell,
    SnowConfig, SnowDelta, SnowField, SnowReport, SNOW_DENSITY_Q16,
};
use crate::disturbance::{
    planned_transitions, transition, transitions, DisturbanceBudget, DisturbanceBudgetExceeded,
    DisturbanceConfig, DisturbanceDelta, DisturbanceField, DisturbanceKind, DisturbanceRequirement,
};
use crate::ecology::{
    nutrient_after, nutrient_before, EcologyConfig, EcologyDelta, EcologyField, EcologyInputs,
};
use crate::hydrology::{
    plan_transport_with_covers, retained_water, ChannelSettle, FlowDelta, HydrologyCell,
    HydrologyField, IceSettle, RouteCoupling, SedimentConfig, SedimentTransport,
};
use crate::lake::{
    apply_ponding, LakeBudget, LakeBudgetExceeded, LakeConfig, LakeDelta, LakeError, LakeReport,
    LakeRequirement, LakeSet,
};
use crate::population::{
    population_report, take_entries, PopulationBudget, PopulationBudgetExceeded, PopulationConfig,
    PopulationDelta, PopulationField, PopulationInputs, PopulationReport, PopulationRequirement,
    Species, POPULATION_CEILING, SPECIES_COUNT,
};
use crate::river_network::{
    RiverConfig, RiverNetwork, RiverNetworkError, WatershedBudget, WatershedBudgetDimension,
    WatershedBudgetExceeded, WatershedRequirement,
};
use crate::types::{CellCoord, DirtyRegion, DirtyRegions, Region};
use crate::vegetation::{
    VegetationBudget, VegetationBudgetExceeded, VegetationConfig, VegetationField,
    VegetationRequirement,
};
use crate::voxel::{
    stable_fragment_key, FragmentDelta, FragmentField, VoxelCell, VoxelDelta, VoxelField,
};
use crate::weather::{WeatherConfig, WeatherField};

/// Per-tick admission limits shared by all simulation phases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TickBudget {
    /// Maximum number of candidate cells/nodes processed.
    pub work_units: u32,
    /// Maximum number of emitted delta records.
    pub output_records: u32,
    /// Maximum number of disjoint dirty regions returned.
    pub dirty_regions: u32,
    /// Maximum admission units for the water-borne transport phase.
    ///
    /// The phase is admitted as a whole or rejected as a whole: when the
    /// deterministic plan needs more units than remain, [`WorldSim::step`]
    /// fails and restores the pre-tick state instead of publishing a partially
    /// transported world. [`TickBudget::new`] derives this dimension from
    /// `work_units`, while [`TickBudget::with_sediment_units`] admits the phase
    /// explicitly.
    pub sediment_units: u32,
    /// Admission limits for the climate phase of one tick.
    ///
    /// The climate is sampled once per tick over the coordinate domain of the
    /// tick, and the sample is admitted as a whole before any field is written.
    /// [`TickBudget::new`] derives the three limits from `work_units` and
    /// `output_records`, so a budget can never admit a climate that outgrows its
    /// own work or output allowance; [`TickBudget::with_climate_budget`]
    /// overrides them explicitly.
    pub climate: ClimateBudget,
    /// Admission limits for the vegetation phase of one tick.
    ///
    /// The vegetation is derived once per tick over the sampled climate
    /// domain, and the derivation is admitted as a whole before any field is
    /// written. [`TickBudget::new`] derives the four limits from `work_units`
    /// and `output_records`, so a budget can never admit a vegetation field
    /// that outgrows its own work or output allowance;
    /// [`TickBudget::with_vegetation_budget`] overrides them explicitly.
    pub vegetation: VegetationBudget,
    /// Admission limits for the weather-event and river-network phase.
    ///
    /// The watershed phase is sampled once per tick and admitted as a whole
    /// before any field is written: the active event count, the extracted reach
    /// count, the extracted confluence count, and the accumulation work each
    /// have their own limit. [`TickBudget::new`] derives the four limits from
    /// `work_units` and `output_records`, so a budget can never admit a
    /// watershed phase that outgrows the tick that owns it;
    /// [`TickBudget::with_watershed_budget`] overrides them explicitly.
    pub watershed: WatershedBudget,
    /// Admission limits for the snow phase of one tick.
    ///
    /// The snow pack is sampled once per tick over the coordinate domain of the
    /// tick, and the sample is admitted as a whole before the pack or the water
    /// field is written. [`TickBudget::new`] derives the three limits from
    /// `work_units` and `output_records`, so a budget can never admit a pack
    /// that outgrows the tick that owns it; [`TickBudget::with_snow_budget`]
    /// overrides them explicitly.
    pub snow: CryosphereBudget,
    /// Admission limits for the water-phase (ice) stage of one tick.
    ///
    /// Freezing and thawing are sampled once per tick after every consumer has
    /// run, and the sample is admitted as a whole before the water field is
    /// written. [`TickBudget::new`] derives the three limits from `work_units`
    /// and `output_records`; [`TickBudget::with_ice_budget`] overrides them
    /// explicitly.
    pub ice: CryosphereBudget,
    /// Admission limits for the population phase of one tick.
    ///
    /// The stocks of the tick are planned once over the coordinate domain of the
    /// tick, and the plan is admitted as a whole before any field is written.
    /// [`TickBudget::new`] derives the four limits from `work_units` and
    /// `output_records`, so a budget can never admit a population plan that
    /// outgrows the tick that owns it;
    /// [`TickBudget::with_population_budget`] overrides them explicitly.
    pub population: PopulationBudget,
    /// Admission limits for the disturbance phase of one tick.
    ///
    /// The layer is sampled once per tick over the ecological coordinate domain,
    /// and the sample is admitted as a whole before any field is written: the
    /// sampled cell count, the sampling work and the number of transitions the
    /// sample can emit each have their own limit. [`TickBudget::new`] derives
    /// the three limits from `work_units` and `output_records`, so a budget can
    /// never admit a disturbance sample that outgrows the tick that owns it;
    /// [`TickBudget::with_disturbance_budget`] overrides them explicitly.
    pub disturbance: DisturbanceBudget,
    /// Admission limits for the lake phase of one tick.
    ///
    /// The ponded basins are extracted once per tick from the state at the start
    /// of the tick, and both the extraction and the ledger are admitted as a
    /// whole before any field is written: the extracted lake count, the walked
    /// cell count and the priority-flood work each have their own limit.
    /// [`TickBudget::new`] derives the three limits from `work_units` and
    /// `output_records`, so a budget can never admit a lake phase that outgrows
    /// the tick that owns it; [`TickBudget::with_lake_budget`] overrides them
    /// explicitly.
    pub lake: LakeBudget,
}

impl TickBudget {
    /// Creates a tick budget whose transport admission matches `work_units`.
    pub const fn new(work_units: u32, output_records: u32, dirty_regions: u32) -> Self {
        Self {
            work_units,
            output_records,
            dirty_regions,
            sediment_units: work_units,
            climate: ClimateBudget::from_work_units(work_units, output_records),
            vegetation: VegetationBudget::from_work_units(work_units, output_records),
            watershed: WatershedBudget::from_work_units(work_units, output_records),
            snow: CryosphereBudget::from_work_units(work_units, output_records),
            ice: CryosphereBudget::from_work_units(work_units, output_records),
            population: PopulationBudget::from_work_units(work_units, output_records),
            disturbance: DisturbanceBudget::from_work_units(work_units, output_records),
            lake: LakeBudget::from_work_units(work_units, output_records),
        }
    }

    /// Creates a tick budget with an explicit transport admission limit.
    pub const fn with_sediment_units(
        work_units: u32,
        output_records: u32,
        dirty_regions: u32,
        sediment_units: u32,
    ) -> Self {
        Self {
            work_units,
            output_records,
            dirty_regions,
            sediment_units,
            climate: ClimateBudget::from_work_units(work_units, output_records),
            vegetation: VegetationBudget::from_work_units(work_units, output_records),
            watershed: WatershedBudget::from_work_units(work_units, output_records),
            snow: CryosphereBudget::from_work_units(work_units, output_records),
            ice: CryosphereBudget::from_work_units(work_units, output_records),
            population: PopulationBudget::from_work_units(work_units, output_records),
            disturbance: DisturbanceBudget::from_work_units(work_units, output_records),
            lake: LakeBudget::from_work_units(work_units, output_records),
        }
    }

    /// Creates a tick budget with an explicit climate admission limit.
    pub const fn with_climate_budget(mut self, climate: ClimateBudget) -> Self {
        self.climate = climate;
        self
    }

    /// Creates a tick budget with an explicit vegetation admission limit.
    pub const fn with_vegetation_budget(mut self, vegetation: VegetationBudget) -> Self {
        self.vegetation = vegetation;
        self
    }

    /// Creates a tick budget with explicit watershed admission limits.
    pub const fn with_watershed_budget(mut self, watershed: WatershedBudget) -> Self {
        self.watershed = watershed;
        self
    }

    /// Creates a tick budget with explicit snow admission limits.
    pub const fn with_snow_budget(mut self, snow: CryosphereBudget) -> Self {
        self.snow = snow;
        self
    }

    /// Creates a tick budget with explicit water-phase admission limits.
    pub const fn with_ice_budget(mut self, ice: CryosphereBudget) -> Self {
        self.ice = ice;
        self
    }

    /// Creates a tick budget with explicit population admission limits.
    pub const fn with_population_budget(mut self, population: PopulationBudget) -> Self {
        self.population = population;
        self
    }

    /// Creates a tick budget with explicit disturbance admission limits.
    pub const fn with_disturbance_budget(mut self, disturbance: DisturbanceBudget) -> Self {
        self.disturbance = disturbance;
        self
    }

    /// Creates a tick budget with explicit lake-phase admission limits.
    pub const fn with_lake_budget(mut self, lake: LakeBudget) -> Self {
        self.lake = lake;
        self
    }
}

/// Work and output actually consumed by one tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetUsage {
    /// Candidate cells/nodes processed.
    pub work_units: u32,
    /// Delta records emitted.
    pub output_records: u32,
    /// Admission units consumed by the water-borne transport phase.
    pub sediment_units: u32,
    /// Climate units consumed by the seasonal phase.
    pub climate: ClimateRequirement,
    /// Vegetation units consumed by the cover phase.
    pub vegetation: VegetationRequirement,
    /// Watershed units consumed by the event and river phases.
    pub watershed: WatershedRequirement,
    /// Snow units consumed by the accumulation and melt stage.
    pub snow: CryosphereRequirement,
    /// Water-phase units consumed by the freeze and thaw stage.
    pub ice: CryosphereRequirement,
    /// Population units consumed by the stock and migration phase.
    pub population: PopulationRequirement,
    /// Disturbance units consumed by the event and secondary-succession phase.
    pub disturbance: DisturbanceRequirement,
    /// Lake units consumed by the ponding and spill phase.
    pub lake: LakeRequirement,
}

pub(crate) struct BudgetLedger {
    limit: TickBudget,
    usage: BudgetUsage,
}

/// The per-tick rate fields that shape erosion at one cell.
#[derive(Clone, Copy)]
pub(crate) struct ErosionRates<'a> {
    /// Seasonal erodibility field sampled at the tick.
    pub(crate) climate: Option<&'a ClimateField>,
    /// Event erosion multiplier of the tick; an empty layer is the identity.
    pub(crate) weather: Option<&'a WeatherField>,
    /// Per-cell erosion-protection coefficient of the snow pack.
    ///
    /// The pack is the one the tick accumulated and melted, i.e. the pack that
    /// covers the ground while erosion runs, so the protection can never depend
    /// on the mass it protects. A coordinate absent from the map reports the
    /// identity coefficient, which is exactly the uncoupled erosion rate.
    pub(crate) snow: Option<&'a BTreeMap<CellCoord, u16>>,
}

impl BudgetLedger {
    pub(crate) const fn new(limit: TickBudget) -> Self {
        Self {
            limit,
            usage: BudgetUsage {
                work_units: 0,
                output_records: 0,
                sediment_units: 0,
                climate: ClimateRequirement::ZERO,
                vegetation: VegetationRequirement::ZERO,
                watershed: WatershedRequirement::ZERO,
                snow: CryosphereRequirement::ZERO,
                ice: CryosphereRequirement::ZERO,
                population: PopulationRequirement::ZERO,
                disturbance: DisturbanceRequirement::ZERO,
                lake: LakeRequirement::ZERO,
            },
        }
    }

    pub(crate) const fn can_take(&self, work_units: u32, output_records: u32) -> bool {
        self.usage.work_units.saturating_add(work_units) <= self.limit.work_units
            && self.usage.output_records.saturating_add(output_records) <= self.limit.output_records
    }

    pub(crate) fn take(&mut self, work_units: u32, output_records: u32) {
        self.usage.work_units += work_units;
        self.usage.output_records += output_records;
    }

    pub(crate) const fn usage(&self) -> BudgetUsage {
        self.usage
    }

    /// Returns the transport admission units still available in this tick.
    pub(crate) const fn sediment_remaining(&self) -> u32 {
        self.limit
            .sediment_units
            .saturating_sub(self.usage.sediment_units)
    }

    /// Records transport admission units for the current tick.
    pub(crate) fn take_sediment(&mut self, units: u32) {
        self.usage.sediment_units = self.usage.sediment_units.saturating_add(units);
    }
}

/// Persistent simulation changes emitted by a tick.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SimulationDelta {
    /// Tick that produced the delta.
    pub tick: u64,
    /// Destructive voxel changes.
    pub voxel_deltas: Vec<VoxelDelta>,
    /// Spawned fragments.
    pub fragment_deltas: Vec<FragmentDelta>,
    /// Water transfers.
    pub flow_deltas: Vec<FlowDelta>,
    /// Biomass changes.
    pub ecology_deltas: Vec<EcologyDelta>,
    /// Snow pack changes.
    ///
    /// The pack is stateful, so its transition is carried by the delta instead
    /// of being derived again: replay validates each `before_depth_mm` against
    /// the stored pack, applies `after_depth_mm`, and credits `melt_water` back
    /// to the liquid side. Reversal validates `after_depth_mm` and restores
    /// `before_depth_mm`. An empty list is exactly the pre-snow delta.
    pub snow_deltas: Vec<SnowDelta>,
    /// Water-phase changes.
    ///
    /// Freezing and thawing are stateful, so both directions are carried by the
    /// delta. Replay validates `before_water`/`before_ice` against the stored
    /// cell and applies `after_water`/`after_ice`; reversal validates the after
    /// pair and restores the before pair. The identity `liquid + ice` is
    /// invariant across both directions. An empty list is exactly the
    /// pre-phase delta.
    pub ice_deltas: Vec<IceDelta>,
    /// Population changes.
    ///
    /// The stocks are stateful, so both directions are carried by the delta.
    /// Replay validates `before` against the stored stock and applies `after`;
    /// reversal validates `after` and restores `before`. The transition counts
    /// (`born`, `died`, `eaten`, `intake`, `emigrated`, `immigrated`) travel with
    /// the record because they are the evidence of the accounting identity
    /// `after + died + eaten + emigrated == before + born + intake + immigrated`,
    /// which both directions re-check. An empty list is exactly the
    /// pre-population delta.
    pub population_deltas: Vec<PopulationDelta>,
    /// Disturbance changes and the secondary succession they leave behind.
    ///
    /// A disturbance is stateful, so both directions are carried by the delta.
    /// Replay validates `before_biomass`/`before_fertility` against the cell the
    /// phase would have started from, then applies the after pair; reversal
    /// validates the after pair and restores the before pair. The record also
    /// names the dominant kind, which replay re-derives from the sampled layer
    /// and refuses when the two disagree. An empty list is exactly the
    /// pre-disturbance delta.
    pub disturbance_deltas: Vec<DisturbanceDelta>,
    /// Lake water changes.
    ///
    /// The standing water of a basin is the water of its cells, so the lake
    /// ledger travels as net per-cell water transitions: replay validates
    /// `before_water` against the cell the phase would have started from, then
    /// applies `after_water`; reversal validates `after_water` and restores
    /// `before_water`. Precipitating, evaporating and spilling touch the same
    /// cells, so a cell appears once with its net transition and the record order
    /// is the canonical ascending coordinate order. An empty list is exactly the
    /// pre-lake delta.
    pub lake_deltas: Vec<LakeDelta>,
}

/// Result of one deterministic simulation tick.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TickReport {
    /// Persistent changes produced by this tick.
    pub delta: SimulationDelta,
    /// Dirty regions needing host-side refresh.
    pub dirty_regions: Vec<DirtyRegion>,
    /// Actual shared budget usage.
    pub budget: BudgetUsage,
    /// Water-borne transport result, or `None` when coupling is not configured.
    ///
    /// Erosion mass released by this tick, the mass that settled or left the
    /// modeled surface, and every per-cell fertility adjustment are observable
    /// here. The record is not part of [`SimulationDelta`], so replay derives it
    /// again from the flow and voxel records instead of trusting a second copy.
    pub coupling: Option<SedimentTransport>,
    /// Climate sample that steered this tick, or `None` without a climate.
    ///
    /// The sample carries the mean temperature, the total precipitation and the
    /// season index of the tick, plus one entry per sampled coordinate, so a
    /// caller can assert on the atmosphere that produced the delta. It is not
    /// part of [`SimulationDelta`] either: replay samples the same tick again
    /// from the same pure function.
    pub climate: Option<ClimateField>,
    /// Vegetation sample derived from this tick's climate, or `None`.
    ///
    /// The sample carries one entry per sampled coordinate: the biome, the
    /// cover share and the growth gate the ecology phase read. It is not part
    /// of [`SimulationDelta`] either: replay derives the same field again from
    /// the same previous-tick state and pure function.
    pub vegetation: Option<VegetationField>,
    /// Weather sample that steered this tick, or `None` without a schedule.
    ///
    /// The sample carries every active event with its resolved start and end
    /// tick plus one multiplier set per sampled coordinate, so a caller can
    /// assert on the atmosphere that produced the delta. It is not part of
    /// [`SimulationDelta`] either: replay samples the same tick again from the
    /// same pure function.
    pub weather: Option<WeatherField>,
    /// River network extracted for this tick, or `None` without a river config.
    ///
    /// The network carries the reaches, the confluences, and the channel
    /// membership the transport coupling used. It is derived from the water
    /// field as it stood at the end of the previous tick and is not part of
    /// [`SimulationDelta`]: replay extracts the same network from the same
    /// previous-tick state.
    pub river: Option<RiverNetwork>,
    /// Snow pack after this tick's accumulation and melt, or `None`.
    ///
    /// The record reports the accumulated depth, the melted depth, the melt
    /// water that entered the liquid side, and the closing pack totals. It is
    /// not part of [`SimulationDelta`]: the transition that produced it is, and
    /// the totals are recomputed from that transition.
    pub snow: Option<SnowReport>,
    /// Water phases after this tick's freeze and thaw, or `None`.
    ///
    /// The record reports the frozen and thawed volumes and the closing liquid
    /// and ice totals, so a caller can assert `liquid + ice` was preserved. It
    /// is not part of [`SimulationDelta`]: the transition that produced it is.
    pub ice: Option<IceReport>,
    /// Population stocks after this tick's growth, predation and migration, or
    /// `None`.
    ///
    /// The record reports the closing stock of every species plus the births,
    /// deaths, predation losses, predation gains and net migration of the tick,
    /// so a caller can assert that the food web closed. It is not part of
    /// [`SimulationDelta`]: the transitions that produced it are, and the totals
    /// are recomputed from them.
    pub population: Option<PopulationReport>,
    /// Disturbance layer sampled for this tick, or `None` without a config.
    ///
    /// The sample carries every active occurrence with its resolved window plus
    /// one entry per sampled coordinate: the kind mask, the decayed scar, the
    /// scar age and the three coefficients the other layers read. It is not part
    /// of [`SimulationDelta`]: replay samples the same tick again from the same
    /// pure function.
    pub disturbance: Option<DisturbanceField>,
    /// Lakes extracted for this tick and the ledger they closed, or `None`.
    ///
    /// The record reports, per basin, the id, the basin geometry, the level and
    /// storage before and after the phase, and the three flows of the ledger
    /// (`precipitation`, `evaporation`, `spill_out`), so a caller can assert
    /// `before + inflow == after + outflow + spill_out` on real numbers. It is
    /// not part of [`SimulationDelta`]: the transitions that produced it are, and
    /// the totals are recomputed from the water field.
    pub lake: Option<LakeReport>,
}

/// Configuration for the simulation owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldSimConfig {
    /// Optional local simulation bounds. `None` means all stored cells.
    pub active_region: Option<Region>,
    /// Water required per unit of removed voxel mass.
    pub water_cost_per_mass: u32,
    /// Maximum mass removed from one voxel in one visit.
    pub max_erosion_mass: u32,
    /// Ecological fixed-point parameters.
    pub ecology: EcologyConfig,
    /// Optional erosion, transport, and runoff coupling parameters.
    ///
    /// `None` disables the coupling, which keeps hydrology, erosion, and
    /// ecology exactly as they were before the coupling existed.
    pub coupling: Option<SedimentConfig>,
    /// Optional deterministic climate fed into runoff, erosion and growth.
    ///
    /// `None` disables the climate entirely. A configured climate with zero
    /// gains still samples and reports the atmosphere but scales every rate by
    /// [`crate::NEUTRAL_COEFFICIENT`], which is the identity.
    pub climate: Option<ClimateConfig>,
    /// Optional deterministic vegetation cover fed into ecology growth.
    ///
    /// `None` disables the vegetation entirely, and the ecology phase then
    /// grows exactly as it did before the vegetation existed. A configured
    /// vegetation without a climate is inert, because the biome classification
    /// needs the sampled temperature and precipitation; the growth gate then
    /// stays neutral.
    pub vegetation: Option<VegetationConfig>,
    /// Optional deterministic weather-event schedule.
    ///
    /// `None` disables the event layer entirely. A configured schedule whose
    /// tick holds no active event produces identity multipliers and every rate
    /// stays bit-identical to the world without the layer. A schedule without a
    /// climate is inert, because the events scale sampled climate rates.
    pub weather: Option<WeatherConfig>,
    /// Optional deterministic river-network extraction and channel coupling.
    ///
    /// `None` disables the extraction, and transport then settles with the
    /// open-surface ratio everywhere, exactly as it did before the network
    /// existed.
    pub river: Option<RiverConfig>,
    /// Optional deterministic snow pack fed into erosion, runoff and growth.
    ///
    /// `None` disables the pack entirely, and accumulation, erosion
    /// protection, snowmelt supply and the growth reduction then all collapse
    /// to the identity: the tick is bit-identical to the world without the
    /// pack. [`SnowConfig::frozen`] keeps the pack stored and reported while
    /// making every depth zero, which is the same identity by construction.
    pub snow: Option<SnowConfig>,
    /// Optional deterministic water phases fed into routing and transport.
    ///
    /// `None` disables freezing and thawing entirely. A configured phase with
    /// zero ratios freezes and thaws nothing, so the ice volume of every cell
    /// stays zero and the drainage and settle coefficients stay identities.
    pub ice: Option<IceConfig>,
    /// Optional deterministic population dynamics fed by the vegetation cover.
    ///
    /// `None` disables the food web entirely, and the tick is bit-identical to
    /// the world without it. A configured layer without a vegetation field is
    /// inert, because the habitat share of a cell is read from that cover; the
    /// stocks then keep the value they had instead of feeding on a cover that
    /// does not exist.
    pub population: Option<PopulationConfig>,
    /// Optional deterministic disturbance events and secondary succession.
    ///
    /// `None` disables the layer entirely, and the tick is bit-identical to the
    /// world without it: routing reads no runoff multiplier, the ecology growth
    /// chain applies no scar coefficient, and the delta carries no disturbance
    /// record. An empty [`DisturbanceConfig`] is the same identity by
    /// construction, because a sample without an occurrence reports
    /// [`crate::DisturbanceCoefficients::NEUTRAL`] everywhere.
    pub disturbance: Option<DisturbanceConfig>,
    /// Optional deterministic ponded lakes fed into runoff and the water field.
    ///
    /// `None` disables the layer entirely: routing applies no discharge
    /// coefficient, the delta carries no lake record, and the tick is
    /// bit-identical to the world without the layer. Because a lake can only
    /// exist inside a depression, a world whose terrain drains everywhere also
    /// stays bit-identical when the layer is configured, and
    /// [`LakeConfig::NEUTRAL`] additionally forwards the routed water unchanged
    /// and evaporates nothing, so only the credited precipitation and the
    /// basin's own spill remain visible.
    pub lake: Option<LakeConfig>,
}

impl WorldSimConfig {
    /// Creates a valid simulation configuration.
    pub const fn new(
        active_region: Option<Region>,
        water_cost_per_mass: u32,
        max_erosion_mass: u32,
        ecology: EcologyConfig,
    ) -> Option<Self> {
        if water_cost_per_mass == 0 || max_erosion_mass == 0 {
            None
        } else {
            Some(Self {
                active_region,
                water_cost_per_mass,
                max_erosion_mass,
                ecology,
                coupling: None,
                climate: None,
                vegetation: None,
                weather: None,
                river: None,
                snow: None,
                ice: None,
                population: None,
                disturbance: None,
                lake: None,
            })
        }
    }

    /// Enables the erosion, transport, and runoff coupling.
    pub const fn with_coupling(mut self, coupling: SedimentConfig) -> Self {
        self.coupling = Some(coupling);
        self
    }

    /// Enables the deterministic climate field.
    pub const fn with_climate(mut self, climate: ClimateConfig) -> Self {
        self.climate = Some(climate);
        self
    }

    /// Enables the deterministic vegetation cover field.
    pub const fn with_vegetation(mut self, vegetation: VegetationConfig) -> Self {
        self.vegetation = Some(vegetation);
        self
    }

    /// Enables the deterministic weather-event layer.
    pub const fn with_weather(mut self, weather: WeatherConfig) -> Self {
        self.weather = Some(weather);
        self
    }

    /// Enables the deterministic river-network extraction.
    pub const fn with_river(mut self, river: RiverConfig) -> Self {
        self.river = Some(river);
        self
    }

    /// Enables the deterministic snow pack.
    pub const fn with_snow(mut self, snow: SnowConfig) -> Self {
        self.snow = Some(snow);
        self
    }

    /// Enables the deterministic water phases.
    pub const fn with_ice(mut self, ice: IceConfig) -> Self {
        self.ice = Some(ice);
        self
    }

    /// Enables the deterministic population dynamics.
    pub const fn with_population(mut self, population: PopulationConfig) -> Self {
        self.population = Some(population);
        self
    }

    /// Enables the deterministic disturbance events.
    pub const fn with_disturbance(mut self, disturbance: DisturbanceConfig) -> Self {
        self.disturbance = Some(disturbance);
        self
    }

    /// Enables the deterministic ponded lakes.
    pub const fn with_lake(mut self, lake: LakeConfig) -> Self {
        self.lake = Some(lake);
        self
    }
}

impl Default for WorldSimConfig {
    fn default() -> Self {
        Self {
            active_region: None,
            water_cost_per_mass: 8,
            max_erosion_mass: 8,
            ecology: EcologyConfig::default(),
            coupling: None,
            climate: None,
            vegetation: None,
            weather: None,
            river: None,
            snow: None,
            ice: None,
            population: None,
            disturbance: None,
            lake: None,
        }
    }
}

/// Failure returned when a simulation configuration cannot be constructed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationError {
    /// The erosion water cost was zero.
    ZeroWaterCost,
    /// The per-cell erosion limit was zero.
    ZeroErosionLimit,
    /// The ecology configuration contained a zero divisor.
    InvalidEcologyConfig,
    /// The coupling configuration contained a zero settle fraction or hop limit.
    InvalidCouplingConfig,
    /// The climate configuration advanced the phase by more than one year.
    InvalidClimateConfig,
    /// The simulation tick would wrap past the largest representable value.
    TickOverflow,
    /// The transport phase needed more admission units than the tick allows.
    ///
    /// The tick is rejected before any field changes, so a caller that retries
    /// with a larger [`TickBudget::sediment_units`] observes the same state.
    SedimentBudgetExceeded {
        /// Admission units the deterministic transport plan requires.
        required: u32,
        /// Admission units the tick budget provides.
        limit: u32,
    },
    /// The climate phase needed more than the tick budget admits.
    ///
    /// The tick is rejected before any field changes, so a caller that retries
    /// with a larger [`ClimateBudget`] observes the same state.
    ClimateBudgetExceeded {
        /// Budget dimension the climate sample overran.
        dimension: crate::climate::ClimateBudgetDimension,
        /// Units the sample requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The vegetation phase needed more than the tick budget admits.
    ///
    /// The tick is rejected before any field changes, so a caller that retries
    /// with a larger [`VegetationBudget`] observes the same state.
    VegetationBudgetExceeded {
        /// Budget dimension the vegetation derivation overran.
        dimension: crate::vegetation::VegetationBudgetDimension,
        /// Units the derivation requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The watershed phase needed more than the tick budget admits.
    ///
    /// The phase is rejected before any field changes, so a caller that retries
    /// with a larger [`WatershedBudget`] observes the same state. The four
    /// dimensions are the active event count, the extracted reach count, the
    /// extracted confluence count, and the accumulation work.
    WatershedBudgetExceeded {
        /// Budget dimension the watershed phase overran.
        dimension: WatershedBudgetDimension,
        /// Units the phase requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The river network could not be extracted from the water field.
    ///
    /// The underlying D8 analysis failed, for example because an accumulation
    /// did not fit the integer domain. The tick is rejected before any field
    /// changes.
    RiverNetworkRejected,
    /// The snow phase needed more than the tick budget admits.
    ///
    /// The phase is rejected before any field changes, so a caller that retries
    /// with a larger [`CryosphereBudget`] observes the same state.
    SnowBudgetExceeded {
        /// Budget dimension the snow sample overran.
        dimension: crate::cryosphere::CryosphereBudgetDimension,
        /// Units the sample requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The water-phase stage needed more than the tick budget admits.
    ///
    /// The stage is rejected before any field changes, so a caller that retries
    /// with a larger [`CryosphereBudget`] observes the same state.
    IceBudgetExceeded {
        /// Budget dimension the phase sample overran.
        dimension: crate::cryosphere::CryosphereBudgetDimension,
        /// Units the sample requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The population phase needed more than the tick budget admits.
    ///
    /// The phase is rejected before any field changes, so a caller that retries
    /// with a larger [`PopulationBudget`] observes the same state. The four
    /// dimensions are the species count per cell, the advanced cell count, the
    /// charged work units and the emitted entries.
    PopulationBudgetExceeded {
        /// Budget dimension the population plan overran.
        dimension: crate::population::PopulationBudgetDimension,
        /// Units the plan requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The disturbance phase needed more than the tick budget admits.
    ///
    /// The phase is rejected before any field changes, so a caller that retries
    /// with a larger [`DisturbanceBudget`] observes the same state. The three
    /// dimensions are the sampled cell count, the sampling work units and the
    /// number of transitions the sample can emit.
    DisturbanceBudgetExceeded {
        /// Budget dimension the disturbance sample overran.
        dimension: crate::disturbance::DisturbanceBudgetDimension,
        /// Units the sample requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The lake phase needed more than the tick budget admits.
    ///
    /// The phase is rejected before any field changes, so a caller that retries
    /// with a larger [`LakeBudget`] observes the same state. The three dimensions
    /// are the extracted lake count, the walked cell count and the flood work.
    LakeBudgetExceeded {
        /// Budget dimension the lake phase overran.
        dimension: crate::lake::LakeBudgetDimension,
        /// Units the phase requires.
        required: u64,
        /// Units the budget admits.
        limit: u64,
    },
    /// The lake layer failed for a reason other than its budget.
    ///
    /// The basin had no outlet, a level fell outside `bed ..= spill`, a domain
    /// coordinate had no water cell, or a total did not fit the integer domain.
    /// The tick is rejected before any field changes.
    LakeRejected,
}

impl From<PopulationBudgetExceeded> for SimulationError {
    fn from(error: PopulationBudgetExceeded) -> Self {
        Self::PopulationBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<DisturbanceBudgetExceeded> for SimulationError {
    fn from(error: DisturbanceBudgetExceeded) -> Self {
        Self::DisturbanceBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<ClimateBudgetExceeded> for SimulationError {
    fn from(error: ClimateBudgetExceeded) -> Self {
        Self::ClimateBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<VegetationBudgetExceeded> for SimulationError {
    fn from(error: VegetationBudgetExceeded) -> Self {
        Self::VegetationBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<WatershedBudgetExceeded> for SimulationError {
    fn from(error: WatershedBudgetExceeded) -> Self {
        Self::WatershedBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<LakeBudgetExceeded> for SimulationError {
    fn from(error: LakeBudgetExceeded) -> Self {
        Self::LakeBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

impl From<LakeError> for SimulationError {
    fn from(error: LakeError) -> Self {
        match error {
            LakeError::Budget(exceeded) => exceeded.into(),
            LakeError::LevelOutOfRange { .. }
            | LakeError::MissingCell { .. }
            | LakeError::NoOutlet { .. }
            | LakeError::CountOverflow => Self::LakeRejected,
        }
    }
}

impl From<RiverNetworkError> for SimulationError {
    fn from(error: RiverNetworkError) -> Self {
        match error {
            RiverNetworkError::Budget(exceeded) => exceeded.into(),
            RiverNetworkError::Analysis(_) | RiverNetworkError::CountOverflow => {
                Self::RiverNetworkRejected
            }
        }
    }
}

impl From<CryosphereBudgetExceeded> for SimulationError {
    fn from(error: CryosphereBudgetExceeded) -> Self {
        Self::SnowBudgetExceeded {
            dimension: error.dimension,
            required: error.required,
            limit: error.limit,
        }
    }
}

/// Failure while applying one persisted simulation delta.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationApplyError {
    /// The current tick cannot advance to the delta's tick.
    TickOverflow,
    /// The delta is not the next tick and cannot be applied exactly once.
    UnexpectedTick {
        /// Tick required by the receiver.
        expected: u64,
        /// Tick carried by the delta.
        actual: u64,
    },
    /// A flow record has no positive amount or routes to itself.
    InvalidFlow,
    /// A flow references a cell absent from the receiver's hydrology field.
    MissingHydrologyCell(CellCoord),
    /// A flow would remove more water than is currently available.
    WaterUnderflow {
        /// Cell whose water would become negative.
        coord: CellCoord,
        /// Water available after prior records in this delta.
        available: u32,
        /// Water requested by this record.
        required: u32,
    },
    /// A flow would exceed the destination capacity or integer range.
    WaterCapacityExceeded {
        /// Destination cell.
        coord: CellCoord,
        /// Water present before this incoming amount.
        current: u32,
        /// Incoming amount.
        incoming: u32,
        /// Destination capacity.
        capacity: u32,
    },
    /// More than one flow record originates at the same cell.
    DuplicateFlowSource(CellCoord),
    /// Flow records are not in the stable source-coordinate order emitted by the simulator.
    NonCanonicalFlowOrder {
        /// Previous source coordinate.
        previous: CellCoord,
        /// Current source coordinate.
        current: CellCoord,
    },
    /// A flow record does not match the deterministic routing equation.
    FlowTransitionMismatch {
        /// Source coordinate.
        from: CellCoord,
        /// Destination coordinate.
        to: CellCoord,
        /// Amount carried by the delta.
        actual: u32,
        /// Amount required by replay.
        expected: u32,
    },
    /// More than one voxel record targets the same coordinate.
    DuplicateVoxelCoordinate(CellCoord),
    /// A voxel record references a cell absent from the receiver.
    MissingVoxelCell(CellCoord),
    /// A voxel record names a different material than the receiver.
    VoxelMaterialMismatch {
        /// Voxel coordinate.
        coord: CellCoord,
        /// Material in the receiver.
        actual: u16,
        /// Material carried by the delta.
        expected: u16,
    },
    /// A voxel record's mass differs from the receiver.
    VoxelMassMismatch {
        /// Voxel coordinate.
        coord: CellCoord,
        /// Mass in the receiver.
        actual: u32,
        /// Before mass carried by the delta.
        expected: u32,
    },
    /// A voxel record's hardness differs from the receiver.
    VoxelHardnessMismatch {
        /// Voxel coordinate.
        coord: CellCoord,
        /// Hardness in the receiver.
        actual: u16,
        /// Hardness carried by the delta.
        expected: u16,
    },
    /// A voxel record does not satisfy before-after-removed arithmetic.
    InvalidVoxelTransition,
    /// A voxel record does not match the deterministic erosion equation.
    VoxelRemovalMismatch {
        /// Voxel coordinate.
        coord: CellCoord,
        /// Removed mass carried by the delta.
        actual: u32,
        /// Removed mass required by replay.
        expected: u32,
    },
    /// Erosion claims more water than is available after routing.
    ErosionWaterUnderflow {
        /// Voxel coordinate.
        coord: CellCoord,
        /// Water available after prior adjustments.
        available: u32,
        /// Water required for the claimed removal.
        required: u32,
    },
    /// More than one ecology record targets the same coordinate.
    DuplicateEcologyCoordinate(CellCoord),
    /// An ecology record references a cell absent from the receiver.
    MissingEcologyCell(CellCoord),
    /// An ecology record's before biomass differs from the receiver.
    EcologyBiomassMismatch {
        /// Ecology coordinate.
        coord: CellCoord,
        /// Biomass in the receiver.
        actual: u32,
        /// Before biomass carried by the delta.
        expected: u32,
    },
    /// An ecology record would exceed its cell capacity.
    EcologyCapacityExceeded {
        /// Ecology coordinate.
        coord: CellCoord,
        /// Biomass carried by the delta.
        biomass: u32,
        /// Cell capacity.
        capacity: u32,
    },
    /// An ecology record reports moisture different from replay hydrology.
    EcologyMoistureMismatch {
        /// Ecology coordinate.
        coord: CellCoord,
        /// Moisture carried by the delta.
        actual: u16,
        /// Moisture computed during replay.
        expected: u16,
    },
    /// An ecology record reports stress different from the replay equation.
    EcologyStressMismatch {
        /// Ecology coordinate.
        coord: CellCoord,
        /// Stress carried by the delta.
        actual: u16,
        /// Stress computed during replay.
        expected: u16,
    },
    /// An ecology record does not match the deterministic transition equation.
    EcologyTransitionMismatch {
        /// Ecology coordinate.
        coord: CellCoord,
        /// Biomass carried by the delta.
        actual: u32,
        /// Biomass required by replay.
        expected: u32,
    },
    /// A fragment record has no positive mass.
    InvalidFragment,
    /// More than one fragment record uses the same stable key.
    DuplicateFragmentKey(u64),
    /// A reverse operation expected a fragment that is not present.
    MissingFragmentKey(u64),
    /// A reverse operation found a different fragment for the same key.
    FragmentMismatch(u64),
    /// A reverse operation was requested for a delta other than the current tick.
    ReverseTickMismatch {
        /// Current simulation tick.
        expected: u64,
        /// Tick carried by the delta.
        actual: u64,
    },
    /// Internal checked arithmetic could not represent a replay adjustment.
    ArithmeticOverflow,
    /// A reversed transport adjustment saturated the fertility clamp.
    ///
    /// Fertility is a bounded `0..=65535` index, so a tick whose erosion or
    /// deposition saturated that window no longer determines the pre-tick
    /// value. Reverse refuses instead of restoring a wrong nutrient level.
    NutrientReversalSaturated {
        /// Ecology coordinate whose fertility cannot be restored.
        coord: CellCoord,
    },
    /// The river network of the replayed tick could not be reconstructed.
    ///
    /// Replay extracts the network from the receiver's own pre-tick water field.
    /// A failure there means the receiver diverged from the sender before the
    /// delta was applied, so the delta is refused.
    RiverNetworkRejected,
    /// A snow record does not describe the stored pack.
    ///
    /// Either the stored depth differs from `before_depth_mm`, or the record's
    /// own accumulation and melt do not add up to `after_depth_mm`.
    SnowTransitionMismatch {
        /// Cell whose pack cannot be reproduced.
        coord: CellCoord,
        /// Depth the record requires.
        expected: u32,
        /// Depth actually stored.
        actual: u32,
    },
    /// Two snow records address the same cell.
    DuplicateSnowCoordinate(CellCoord),
    /// A water-phase record does not describe the stored cell.
    ///
    /// The record must name the liquid and ice volumes the tick started from,
    /// and freezing or thawing must move exactly the recorded volume between
    /// the two phases.
    IceTransitionMismatch {
        /// Cell whose phases cannot be reproduced.
        coord: CellCoord,
        /// Liquid volume the record requires.
        expected_water: u32,
        /// Liquid volume actually stored.
        actual_water: u32,
    },
    /// A pair of water-phase records addresses the same cell more than once.
    DuplicateIceCoordinate(CellCoord),
    /// A population record names a cell the receiver does not hold.
    ///
    /// The stock of a species is stored per cell, so a record for an absent cell
    /// cannot be anchored to the state it claims to transition from.
    MissingPopulationCell(CellCoord),
    /// A population record does not start from the stored stock.
    ///
    /// The forward direction requires `before` and the inverse direction
    /// requires `after`; either way the record must name the value the receiver
    /// actually stores, which is how a divergent replay is rejected.
    PopulationTransitionMismatch {
        /// Cell whose stock cannot be reproduced.
        coord: CellCoord,
        /// Species whose stock cannot be reproduced.
        species: Species,
        /// Stock the record requires.
        expected: u32,
        /// Stock actually stored.
        actual: u32,
    },
    /// Two population records address the same stock of the same cell.
    DuplicatePopulationRecord {
        /// Cell addressed twice.
        coord: CellCoord,
        /// Species addressed twice.
        species: Species,
    },
    /// A population record does not close its own accounting identity.
    ///
    /// `after + died + eaten + emigrated == before + born + intake + immigrated`
    /// must hold and `after` must fit the stock ceiling; a record that fails
    /// either test cannot be the result of any conserved transition.
    InvalidPopulationRecord {
        /// Cell the record describes.
        coord: CellCoord,
        /// Species the record describes.
        species: Species,
    },
    /// The migration carried by a delta does not balance for one species.
    ///
    /// Every individual that leaves a cell must arrive in another one, so the
    /// summed emigration of a species has to equal its summed immigration.
    PopulationMigrationUnbalanced {
        /// Species whose migration does not balance.
        species: Species,
        /// Individuals the delta moves out.
        emigrated: u64,
        /// Individuals the delta moves in.
        immigrated: u64,
    },
    /// Two disturbance records address the same cell.
    DuplicateDisturbanceCoordinate(CellCoord),
    /// A disturbance record addresses a cell the sampled layer does not cover.
    ///
    /// The layer is sampled over the ecological domain of the tick, so a record
    /// outside that domain cannot have been produced by the phase it claims to
    /// belong to.
    MissingDisturbanceSample(CellCoord),
    /// A disturbance record reports a change the sampled layer cannot produce.
    InvalidDisturbanceRecord(CellCoord),
    /// A disturbance record names a kind the sampled transition does not.
    DisturbanceKindMismatch {
        /// Cell whose transition cannot be reproduced.
        coord: CellCoord,
        /// Kind the record requires.
        expected: DisturbanceKind,
        /// Kind the sampled layer derives.
        actual: DisturbanceKind,
    },
    /// A disturbance record does not end at the biomass the scar leaves behind.
    DisturbanceTransitionMismatch {
        /// Cell whose biomass cannot be reproduced.
        coord: CellCoord,
        /// Biomass the record requires.
        expected: u32,
        /// Biomass the sampled transition derives.
        actual: u32,
    },
    /// A disturbance record does not end at the fertility the scar leaves behind.
    DisturbanceFertilityMismatch {
        /// Cell whose fertility cannot be reproduced.
        coord: CellCoord,
        /// Fertility the record requires.
        expected: u16,
        /// Fertility the sampled transition derives.
        actual: u16,
    },
    /// The delta carries a different number of disturbance records than the tick produced.
    ///
    /// Every cell the sampled layer transitions must travel in the delta and
    /// every record must be justified by one, so a count mismatch means the
    /// replay would either skip a burned cell or invent one.
    DisturbanceRecordCountMismatch {
        /// Records the delta carries.
        actual: u32,
        /// Records the sampled tick produces.
        expected: u32,
    },
    /// A lake record describes no transition.
    ///
    /// The ledger only emits a record for a cell whose water actually changed,
    /// so a record with equal before and after values cannot be the result of
    /// the phase it claims to belong to.
    InvalidLakeRecord(CellCoord),
    /// Two lake records address the same cell.
    DuplicateLakeCoordinate(CellCoord),
    /// Lake records are not in the canonical ascending coordinate order.
    NonCanonicalLakeOrder {
        /// Previous record coordinate.
        previous: CellCoord,
        /// Current record coordinate.
        current: CellCoord,
    },
    /// A lake record references a cell absent from the receiver's hydrology field.
    MissingLakeCell(CellCoord),
    /// A lake record does not start (forward) or end (inverse) at the stored water.
    ///
    /// The forward direction requires `before_water` and the inverse direction
    /// requires `after_water`; either way the record must name the water the
    /// receiver actually stores, which is how a divergent replay is refused.
    LakeTransitionMismatch {
        /// Cell whose water cannot be reproduced.
        coord: CellCoord,
        /// Water the record requires.
        expected: u32,
        /// Water actually stored.
        actual: u32,
    },
    /// The lake layer of the replayed tick could not be reconstructed.
    ///
    /// Replay extracts the basins from the receiver's own pre-tick water field.
    /// A failure there means the receiver diverged from the sender before the
    /// delta was applied, so the delta is refused.
    LakeRejected,
}

/// Deterministic engine-neutral world simulation owner.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorldSim {
    /// Sparse destructive voxel state.
    pub voxels: VoxelField,
    /// Sparse hydrology state.
    pub hydrology: HydrologyField,
    /// Sparse ecological state.
    pub ecology: EcologyField,
    /// Sparse snow pack state.
    ///
    /// The pack is frozen while [`WorldSimConfig::snow`] is `None`, which keeps
    /// every depth at zero and makes the whole layer the exact identity.
    pub snow: SnowField,
    /// Sparse fragments emitted by destructive simulation.
    pub fragments: FragmentField,
    /// Population stock of every species in every cell.
    ///
    /// The field is empty and inert while [`WorldSimConfig::population`] is
    /// `None`, which keeps the tick bit-identical to the world without a food
    /// web.
    pub population: PopulationField,
    config: WorldSimConfig,
    tick: u64,
}

impl WorldSim {
    /// Creates a simulation owner with validated configuration.
    pub fn new(config: WorldSimConfig) -> Result<Self, SimulationError> {
        if config.water_cost_per_mass == 0 {
            return Err(SimulationError::ZeroWaterCost);
        }
        if config.max_erosion_mass == 0 {
            return Err(SimulationError::ZeroErosionLimit);
        }
        if config.ecology.growth_divisor == 0 || config.ecology.stress_divisor == 0 {
            return Err(SimulationError::InvalidEcologyConfig);
        }
        if let Some(coupling) = config.coupling
            && (coupling.settle_ratio == 0 || coupling.max_hops == 0)
        {
            return Err(SimulationError::InvalidCouplingConfig);
        }
        if let Some(climate) = config.climate
            && climate.phase_step_mdeg > ANNUAL_PHASE_MDEG
        {
            return Err(SimulationError::InvalidClimateConfig);
        }
        // A world without a configured pack stores a frozen one, so the pack
        // can never accumulate and every depth stays zero.
        let snow = SnowField::new(config.snow.unwrap_or_else(SnowConfig::frozen));
        Ok(Self {
            voxels: VoxelField::new(),
            hydrology: HydrologyField::new(),
            ecology: EcologyField::new(),
            snow,
            fragments: FragmentField::new(),
            population: PopulationField::new(),
            config,
            tick: 0,
        })
    }

    /// Returns the next tick number that will be emitted.
    pub const fn next_tick(&self) -> Result<u64, SimulationError> {
        match self.tick.checked_add(1) {
            Some(tick) => Ok(tick),
            None => Err(SimulationError::TickOverflow),
        }
    }

    /// Returns the last successfully advanced simulation tick.
    pub const fn current_tick(&self) -> u64 {
        self.tick
    }

    /// Runs hydrology, local erosion, transport, and ecology in stable order.
    ///
    /// The coupling is resolved in the documented causal order. Routing reads
    /// the vegetation cover stored at the end of the previous tick, erosion
    /// releases voxel mass, transport settles part of that mass downstream and
    /// adjusts fertility, and the ecology phase then grows against the updated
    /// fertility. Routing therefore never reads a cover produced in the same
    /// tick, so `water -> erosion -> nutrients -> cover -> runoff` closes over
    /// one tick and cannot oscillate within a tick.
    ///
    /// The vegetation phase extends the same chain with `climate -> biome ->
    /// cover -> growth`. It is derived after the climate of the tick is sampled
    /// and before any field is written, so it reads the previous tick's ecology
    /// and hydrology; the ecology phase then multiplies its potential growth by
    /// the resulting gate. Cover therefore never depends on the growth it
    /// gates, and growth never depends on the cover derived from it, which
    /// keeps the vegetation feedback loop explicitly one tick wide.
    ///
    /// The weather layer extends the same chain once more. The events of the
    /// tick are selected by the tick phase alone, scales the sampled climate
    /// rates by integer multipliers, and is admitted before any field write, so
    /// it reads neither the water nor the mass it steers. The river network is
    /// extracted from the water field as it stood at the end of the previous
    /// tick, which makes the channel a tick deposits into a pure function of the
    /// previous tick's end state instead of the current one.
    ///
    /// The population layer closes the chain with `cover -> population ->
    /// migration`. It is planned from the stocks at the end of the previous
    /// tick, this tick's cover and this tick's climate, and it is admitted before
    /// any field write; the stocks are then written after the ecology phase, so
    /// the grazing pressure of a tick never changes the cover that same tick
    /// grew.
    ///
    /// A transport plan that does not fit [`TickBudget::sediment_units`] rejects
    /// the whole tick: the pre-tick state is restored before the error returns.
    pub fn step(&mut self, budget: TickBudget) -> Result<TickReport, SimulationError> {
        let rollback = if self.config.coupling.is_some()
            || self.config.climate.is_some()
            || self.config.vegetation.is_some()
            || self.config.weather.is_some()
            || self.config.river.is_some()
            || self.config.snow.is_some()
            || self.config.ice.is_some()
            || self.config.population.is_some()
            || self.config.disturbance.is_some()
            || self.config.lake.is_some()
        {
            Some(self.clone())
        } else {
            None
        };
        match self.run_tick(budget) {
            Ok(report) => Ok(report),
            Err(error) => {
                if let Some(snapshot) = rollback {
                    *self = snapshot;
                }
                Err(error)
            }
        }
    }

    /// Returns whether the population phase runs on this receiver.
    ///
    /// The phase needs both a configured food web and a cover to graze, and the
    /// cover itself is only derived when a climate is configured. Replay derives
    /// the same predicate from the configuration alone, which keeps `apply_delta`
    /// and `reverse_delta` symmetric with `run_tick` without the delta having to
    /// carry the decision.
    const fn population_phase_runs(&self) -> bool {
        self.config.population.is_some()
            && self.config.vegetation.is_some()
            && self.config.climate.is_some()
    }

    /// Coordinates the climate must sample: every cell the tick can touch.
    ///
    /// The domain is the union of the three sparse fields inside the active
    /// region. It is a pure function of the stored state and the configuration,
    /// so a replay that starts from the same state samples the same cells.
    fn climate_domain(&self) -> Vec<CellCoord> {
        let region = self.config.active_region;
        let mut coordinates = self.hydrology.coordinates(region);
        coordinates.extend(self.voxels.coordinates(region));
        coordinates.extend(self.ecology.coordinates(region));
        coordinates
    }

    fn run_tick(&mut self, budget: TickBudget) -> Result<TickReport, SimulationError> {
        let tick = self.next_tick()?;
        // The climate is a pure function of the tick and the stored domain, so it
        // is admitted before the tick is published and before any field write.
        let climate = match self.config.climate {
            Some(config) => {
                let coordinates = self.climate_domain();
                Some(ClimateField::try_build(
                    config,
                    tick,
                    &coordinates,
                    budget.climate,
                )?)
            }
            None => None,
        };
        // The vegetation is derived from this tick's climate and from the
        // previous tick's ecology and hydrology, and it is admitted before the
        // tick is published and before any field write.
        let vegetation = match (climate.as_ref(), self.config.vegetation) {
            (Some(field), Some(config)) => Some(VegetationField::try_build(
                config,
                field,
                &self.ecology,
                &self.hydrology,
                budget.vegetation,
            )?),
            _ => None,
        };
        // The food web is a pure function of the stocks at the end of the
        // previous tick, this tick's cover and this tick's climate, so it is
        // planned and admitted here, before the tick is published and before any
        // field write. It is applied after the ecology phase, which keeps the
        // documented order `... -> ecology -> population` while still letting
        // the plan read the cover the tick itself derived.
        let population_plan = match (self.config.population, vegetation.as_ref()) {
            (Some(config), Some(field)) => {
                let domain: Vec<CellCoord> = field.cells().iter().map(|cell| cell.coord).collect();
                Some(self.population.plan(
                    config,
                    tick,
                    &domain,
                    PopulationInputs {
                        climate: climate.as_ref(),
                        vegetation: Some(field),
                    },
                    budget.population,
                )?)
            }
            _ => None,
        };
        // The weather events of the tick are selected by the tick phase and
        // scale the sampled climate rates by integer multipliers. The sample is
        // admitted before the tick is published and before any field write, and
        // an event-free sample is the exact identity multiplier.
        let weather = match (climate.as_ref(), self.config.weather) {
            (Some(field), Some(config)) => Some(WeatherField::try_build(
                config,
                tick,
                field,
                budget.watershed,
            )?),
            _ => None,
        };
        // The river network is extracted from the water field as it stood at the
        // end of the previous tick, i.e. before routing moves any water of this
        // tick, and its three dimensions are admitted before any field write.
        let river = match self.config.river {
            Some(config) => Some(RiverNetwork::try_extract(
                &self.hydrology,
                self.config.active_region,
                config,
                budget.watershed,
            )?),
            None => None,
        };
        // The lakes of the tick are extracted from the same previous-tick water
        // field the river network reads, and the extraction is admitted before
        // the tick is published and before any field write. Routing scales its
        // lake cells by the published set and the ledger phase balances the same
        // basins afterwards, so both phases read exactly one extraction.
        let lakes = match self.config.lake {
            Some(config) => Some(LakeSet::try_extract(
                &self.hydrology,
                self.config.active_region,
                config,
                budget.lake,
            )?),
            None => None,
        };
        // The snow pack of the tick is derived from this tick's climate and from
        // the pack and water field at the end of the previous tick, and it is
        // admitted before the tick is published and before any field write. The
        // pack feeds forward from the climate alone, so it can never depend on
        // the erosion it protects or on the water its melt joins.
        let snow_plan = match (self.config.snow, climate.as_ref()) {
            (Some(config), Some(field)) => Some(plan_snow(
                config,
                field,
                &self.snow,
                &self.hydrology,
                self.config.active_region,
            )),
            _ => None,
        };
        if let Some(plan) = &snow_plan {
            budget.snow.admit(plan.requirement)?;
        }
        // The disturbance layer is sampled from the tick phase alone and its
        // three dimensions are admitted before the tick is published and before
        // any field write. The sample reads the tick and the ecological domain,
        // never the state this tick is about to write, so the scar it reports is
        // exactly the scar the growth phase reads and the clearing it reports is
        // exactly the clearing the routing phase read as runoff.
        let disturbance = match self.config.disturbance {
            Some(config) => {
                let coordinates = self.ecology.coordinates(self.config.active_region);
                Some(DisturbanceField::try_build(
                    config,
                    tick,
                    &coordinates,
                    budget.disturbance,
                )?)
            }
            None => None,
        };
        self.tick = tick;
        let mut ledger = BudgetLedger::new(budget);
        let mut dirty = DirtyRegions::new(budget.dirty_regions);
        let mut delta = SimulationDelta {
            tick: self.tick,
            ..SimulationDelta::default()
        };
        let snow = match snow_plan {
            Some(plan) => {
                // Melt water is credited to the liquid side of its cell before
                // routing, so the melt is routable in the tick that produced it
                // and the water identity stays exact. The credit is clamped by
                // the cell capacity, which the plan already respected, so the
                // clamp only guards against rounding.
                let mut touched: Option<Region> = None;
                for entry in &plan.entries {
                    touch(&mut touched, entry.coord);
                    if entry.melt_water == 0 {
                        continue;
                    }
                    if let Some(cell) = self.hydrology.get(entry.coord) {
                        self.hydrology.set(
                            entry.coord,
                            HydrologyCell {
                                water: cell
                                    .water
                                    .saturating_add(entry.melt_water)
                                    .min(cell.capacity),
                                ..cell
                            },
                        );
                    }
                }
                self.snow.apply(&plan);
                // The report describes the pack the tick leaves behind, so it is
                // sampled after the transition is written.
                let report = snow_report(&self.snow, &plan);
                delta.snow_deltas = plan.entries;
                if let Some(region) = touched {
                    let _ = dirty.try_insert(region.expand(1));
                }
                Some(report)
            }
            None => None,
        };
        let lake_coefficients = lakes.as_ref().map(LakeSet::route_coefficients);
        let mut retained_water = 0u64;
        self.hydrology.route(
            RouteCoupling {
                ecology: &self.ecology,
                config: self.config.coupling,
                climate: climate.as_ref(),
                weather: weather.as_ref(),
                disturbance: disturbance.as_ref(),
                ice: self.config.ice,
                lake: lake_coefficients.as_ref(),
                retained_water: &mut retained_water,
            },
            self.config.active_region,
            &mut ledger,
            &mut dirty,
            &mut delta.flow_deltas,
        );
        // The lake ledger balances the water standing in the basins of this tick
        // against the water routing just produced: it credits precipitation,
        // removes evaporation, and releases the storage above the spill
        // elevation through the outlet of each basin. The phase admits its whole
        // write set before it touches a cell, so a rejected tick leaves the water
        // field bit-identical. `downflow` is reported for attribution only: the
        // route above already credited it, so it is part of `storage_before`.
        let lake = match lakes.as_ref() {
            Some(set) => {
                let (records, report) = apply_ponding(
                    set,
                    &mut self.hydrology,
                    climate.as_ref(),
                    &delta.flow_deltas,
                    budget.lake,
                )?;
                for record in &records {
                    let _ = dirty.try_insert(Region::covering(record.coord, record.coord));
                }
                delta.lake_deltas = records;
                Some(report)
            }
            None => None,
        };
        // The protection of each covered cell is read once, before erosion
        // mutates any field, so the coefficient cannot depend on the mass it
        // protects and the borrow of the pack stays disjoint from the write.
        let snow_protection_map = self.config.snow.map(|_| {
            self.snow
                .coordinates(None)
                .into_iter()
                .map(|coord| (coord, self.snow.protection_at(coord)))
                .collect::<BTreeMap<CellCoord, u16>>()
        });
        self.erode(
            self.config.active_region,
            &mut ledger,
            &mut dirty,
            &mut delta.voxel_deltas,
            &mut delta.fragment_deltas,
            ErosionRates {
                climate: climate.as_ref(),
                weather: weather.as_ref(),
                snow: snow_protection_map.as_ref(),
            },
        );
        let coupling = match self.config.coupling {
            Some(config) => {
                let channel = match (river.as_ref(), self.config.river) {
                    (Some(network), Some(river_config)) => Some(ChannelSettle {
                        cells: network.cells(),
                        settle_ratio: river_config.channel_settle_ratio,
                    }),
                    _ => None,
                };
                // Ice locks the bed of a receiving cell, so the settling
                // fraction of that cell grows by an integer share of its ice
                // coverage. The coverage is sampled once, from the water the
                // tick routed with and the ice the cell held at the start of
                // the tick, because the freeze stage runs after transport; an
                // ice-free world substitutes nothing.
                let ice_coverage_map = self.config.ice.map(|_| {
                    self.hydrology
                        .coordinates(None)
                        .into_iter()
                        .filter_map(|coord| {
                            let cell = self.hydrology.get(coord)?;
                            let share = ice_coverage(cell.water, cell.ice);
                            (share > 0).then_some((coord, share))
                        })
                        .collect::<BTreeMap<CellCoord, u16>>()
                });
                let ice = match (self.config.ice, ice_coverage_map.as_ref()) {
                    (Some(config), Some(coverage)) => Some(IceSettle {
                        coverage,
                        gain: config.settle_gain,
                    }),
                    _ => None,
                };
                let mut transport = plan_transport_with_covers(
                    &delta.flow_deltas,
                    &delta.voxel_deltas,
                    config,
                    channel,
                    ice,
                );
                transport.retained_water = retained_water;
                if transport.required_units > ledger.sediment_remaining() {
                    return Err(SimulationError::SedimentBudgetExceeded {
                        required: transport.required_units,
                        limit: budget.sediment_units,
                    });
                }
                ledger.take_sediment(transport.required_units);
                self.apply_coupling(&transport, &mut dirty);
                Some(transport)
            }
            None => None,
        };
        self.ecology.update(
            self.config.ecology,
            EcologyInputs {
                hydrology: &self.hydrology,
                climate: climate.as_ref(),
                vegetation: vegetation.as_ref(),
                snow: self.config.snow.map(|_| &self.snow),
                ice: self.config.ice,
                disturbance: disturbance.as_ref(),
            },
            self.config.active_region,
            &mut ledger,
            &mut dirty,
            &mut delta.ecology_deltas,
        );
        // Secondary succession: the sampled layer clears biomass only after the
        // growth phase has read its coefficients, so a cell burned at this tick
        // already grows at the scar-reduced rate in the same tick and the burn
        // never feeds back into the growth that precedes it. The transition is
        // computed from the state the growth phase closed with, which is exactly
        // the state a replay rebuilds before validating the record.
        if let Some(field) = disturbance.as_ref() {
            let records = transitions(field, &self.ecology);
            let required = u32::try_from(records.len()).unwrap_or(u32::MAX);
            // The phase is admitted as a whole: a tick that cannot carry every
            // record it produced is rejected and rolled back instead of
            // publishing a partially burned world.
            if !ledger.can_take(required, required) {
                return Err(SimulationError::DisturbanceBudgetExceeded {
                    dimension: crate::disturbance::DisturbanceBudgetDimension::Entries,
                    required: u64::from(required),
                    limit: u64::from(budget.output_records),
                });
            }
            for record in &records {
                if !ledger.can_take(1, 1) || !dirty.try_insert(Region::cell(record.coord)) {
                    continue;
                }
                ledger.take(1, 1);
                if let Some(mut cell) = self.ecology.get(record.coord) {
                    cell.biomass = record.after_biomass;
                    cell.fertility = record.after_fertility;
                    self.ecology.set(record.coord, cell);
                }
                delta.disturbance_deltas.push(*record);
            }
        }
        // The food web is applied after every consumer has read the cover it
        // feeds on, so the grazing pressure of this tick cannot change the cover
        // it grazes. The plan was admitted before the first field write, so the
        // apply itself cannot be refused and the delta describes exactly the
        // transition that happened.
        let population = match population_plan {
            Some(mut plan) => {
                let report = population_report(&plan);
                let entries = take_entries(&mut plan);
                let mut touched: Option<Region> = None;
                for entry in &entries {
                    touch(&mut touched, entry.coord);
                }
                if let Some(region) = touched {
                    let _ = dirty.try_insert(region.expand(1));
                }
                self.population.apply(plan);
                delta.population_deltas = entries;
                Some(report)
            }
            None => None,
        };
        // Freezing and thawing run last, after every consumer has read the
        // liquid water and the start-of-tick ice, so the phase feedback closes
        // over exactly one tick. The plan is admitted as a whole before the
        // water field is written; a rejected plan restores the pre-tick state
        // through the rollback snapshot.
        let ice = match (self.config.ice, climate.as_ref()) {
            (Some(config), Some(field)) => {
                let plan = plan_ice(config, field, &self.hydrology, self.config.active_region);
                budget.ice.admit(plan.requirement).map_err(|error| {
                    SimulationError::IceBudgetExceeded {
                        dimension: error.dimension,
                        required: error.required,
                        limit: error.limit,
                    }
                })?;
                apply_ice(&plan, &mut self.hydrology);
                // The report describes the phases the tick leaves behind.
                let report = ice_report(&self.hydrology, &plan);
                let mut touched: Option<Region> = None;
                for entry in &plan.entries {
                    touch(&mut touched, entry.coord);
                }
                if let Some(region) = touched {
                    let _ = dirty.try_insert(region.expand(1));
                }
                delta.ice_deltas = plan.entries;
                Some(report)
            }
            _ => None,
        };
        let mut usage = ledger.usage();
        if let Some(field) = &climate {
            usage.climate = field.requirement();
        }
        if let Some(field) = &vegetation {
            usage.vegetation = field.requirement();
        }
        usage.watershed = weather
            .as_ref()
            .map_or(WatershedRequirement::ZERO, WeatherField::requirement)
            .saturating_add(
                river
                    .as_ref()
                    .map_or(WatershedRequirement::ZERO, RiverNetwork::requirement),
            );
        usage.snow = snow
            .as_ref()
            .map_or(CryosphereRequirement::ZERO, |report| report.requirement);
        usage.ice = ice
            .as_ref()
            .map_or(CryosphereRequirement::ZERO, |report| report.requirement);
        usage.population = population
            .as_ref()
            .map_or(PopulationRequirement::ZERO, |report| report.requirement);
        usage.disturbance = match &disturbance {
            Some(field) => {
                let mut requirement = field.requirement();
                requirement.entries = delta.disturbance_deltas.len() as u64;
                requirement
            }
            None => DisturbanceRequirement::ZERO,
        };
        usage.lake = lake
            .as_ref()
            .map_or(LakeRequirement::ZERO, |report| report.requirement);
        Ok(TickReport {
            delta,
            dirty_regions: dirty.into_vec(),
            budget: usage,
            coupling,
            climate,
            vegetation,
            weather,
            river,
            snow,
            ice,
            population,
            disturbance,
            lake,
        })
    }

    /// Applies planned deposition and wash-out fertility to the ecology field.
    fn apply_coupling(&mut self, transport: &SedimentTransport, dirty: &mut DirtyRegions) {
        let mut touched: Option<Region> = None;
        for deposit in &transport.deposits {
            touch(&mut touched, deposit.coord);
        }
        for export in &transport.exports {
            touch(&mut touched, export.coord);
        }
        for nutrient in &transport.nutrients {
            touch(&mut touched, nutrient.coord);
        }
        if let Some(region) = touched {
            let _ = dirty.try_insert(region.expand(1));
        }
        self.ecology.apply_nutrients(&transport.nutrients);
    }

    /// Applies one previously emitted delta without re-running simulation.
    ///
    /// Validation is completed against the current state before any field is
    /// mutated. Flow adjustments are accumulated only for coordinates touched
    /// by the delta; voxel and ecology coordinates are required to be unique.
    /// This keeps replay linear in the delta size instead of cloning the full
    /// sparse world, while rejecting divergence before publication.
    pub fn apply_delta(&mut self, delta: &SimulationDelta) -> Result<(), SimulationApplyError> {
        let expected = self
            .next_tick()
            .map_err(|_| SimulationApplyError::TickOverflow)?;
        if delta.tick != expected {
            return Err(SimulationApplyError::UnexpectedTick {
                expected,
                actual: delta.tick,
            });
        }

        // The climate of the replayed tick is sampled from the receiver's own
        // pre-tick state through the same pure function the sender used, so the
        // replay reconstructs the coefficients instead of trusting a copy.
        let climate = self.config.climate.map(|config| {
            let coordinates = self.climate_domain();
            ClimateField::build(config, delta.tick, &coordinates)
        });

        // The vegetation of the replayed tick is derived from the receiver's own
        // pre-tick ecology and hydrology through the same pure function the
        // sender used, so replay reconstructs the growth gate instead of
        // trusting a copy of it.
        let vegetation = match (climate.as_ref(), self.config.vegetation) {
            (Some(field), Some(config)) => Some(VegetationField::build(
                config,
                field,
                &self.ecology,
                &self.hydrology,
            )),
            _ => None,
        };

        // The weather of the replayed tick is sampled from the receiver's own
        // climate and schedule through the same pure function the sender used, so
        // replay reconstructs the multipliers instead of trusting a copy.
        let weather = match (climate.as_ref(), self.config.weather) {
            (Some(field), Some(config)) => Some(WeatherField::build(config, delta.tick, field)),
            _ => None,
        };

        // The disturbance layer of the replayed tick is sampled from the
        // receiver's own tick and ecological domain through the same pure
        // function the sender used, so replay reconstructs the scar
        // coefficients and the runoff multiplier instead of trusting a copy.
        let disturbance = match self.config.disturbance {
            Some(config) => {
                let coordinates = self.ecology.coordinates(self.config.active_region);
                Some(DisturbanceField::build(config, delta.tick, &coordinates))
            }
            None => None,
        };

        // The river network of the replayed tick is extracted from the receiver's
        // own pre-tick water field, which is the same end state the sender read,
        // so replay reconstructs the channel membership instead of trusting a
        // copy of it.
        let river = match self.config.river {
            Some(config) => Some(
                RiverNetwork::build(&self.hydrology, self.config.active_region, config)
                    .map_err(|_| SimulationApplyError::RiverNetworkRejected)?,
            ),
            None => None,
        };

        // Snow is stateful, so its transition is validated against the stored
        // pack and its melt water is reconstructed from the record instead of
        // from a second copy of the field. A record whose stored depth or whose
        // own accumulation and melt do not close the transition is refused.
        let mut snow_coordinates = BTreeSet::new();
        let mut snow_after = BTreeMap::<CellCoord, u32>::new();
        let mut melt_supply = BTreeMap::<CellCoord, u32>::new();
        for entry in &delta.snow_deltas {
            if !snow_coordinates.insert(entry.coord) {
                return Err(SimulationApplyError::DuplicateSnowCoordinate(entry.coord));
            }
            let stored = self.snow.depth_at(entry.coord);
            if stored != entry.before_depth_mm {
                return Err(SimulationApplyError::SnowTransitionMismatch {
                    coord: entry.coord,
                    expected: entry.before_depth_mm,
                    actual: stored,
                });
            }
            let closed = entry
                .before_depth_mm
                .saturating_add(entry.accumulated_mm)
                .saturating_sub(entry.melted_mm);
            if closed != entry.after_depth_mm {
                return Err(SimulationApplyError::SnowTransitionMismatch {
                    coord: entry.coord,
                    expected: entry.after_depth_mm,
                    actual: closed,
                });
            }
            snow_after.insert(entry.coord, entry.after_depth_mm);
            if entry.melt_water > 0 {
                let cell = self
                    .hydrology
                    .get(entry.coord)
                    .ok_or(SimulationApplyError::MissingHydrologyCell(entry.coord))?;
                // The sender credited the melt before routing and could not
                // exceed the cell capacity, so the replay rebuilds the same
                // effective supply from the same headroom.
                let supplied = entry
                    .melt_water
                    .min(cell.capacity.saturating_sub(cell.water));
                if supplied > 0 {
                    melt_supply.insert(entry.coord, supplied);
                }
            }
        }

        let mut flow_adjustments = BTreeMap::<CellCoord, i64>::new();
        let mut flow_sources = BTreeSet::new();
        // The lakes of the replayed tick are extracted from the receiver's own
        // pre-tick water field, exactly like the climate, vegetation, weather and
        // disturbance samples above: the layer is a pure function of that state,
        // so replay reaches the same basins and therefore the same routing
        // coefficients the sender used.
        let lake_coefficients = match self.config.lake {
            Some(config) => Some(
                LakeSet::try_extract(
                    &self.hydrology,
                    self.config.active_region,
                    config,
                    LakeBudget::unbounded(),
                )
                .map_err(|_| SimulationApplyError::LakeRejected)?
                .route_coefficients(),
            ),
            None => None,
        };
        let mut outgoing = BTreeMap::<CellCoord, u32>::new();
        let mut incoming = BTreeMap::<CellCoord, u32>::new();
        let mut previous_source = None;
        for flow in &delta.flow_deltas {
            if flow.amount == 0 || flow.from == flow.to {
                return Err(SimulationApplyError::InvalidFlow);
            }
            if let Some(previous) = previous_source
                && previous >= flow.from
            {
                return Err(SimulationApplyError::NonCanonicalFlowOrder {
                    previous,
                    current: flow.from,
                });
            }
            previous_source = Some(flow.from);
            if !flow_sources.insert(flow.from) {
                return Err(SimulationApplyError::DuplicateFlowSource(flow.from));
            }
            let source = self
                .hydrology
                .get(flow.from)
                .ok_or(SimulationApplyError::MissingHydrologyCell(flow.from))?;
            self.hydrology
                .get(flow.to)
                .ok_or(SimulationApplyError::MissingHydrologyCell(flow.to))?;
            let melted_in = melt_supply.get(&flow.from).copied().unwrap_or(0);
            let source_water = i64::from(source.water)
                .checked_add(i64::from(melted_in))
                .and_then(|value| {
                    value.checked_sub(i64::from(outgoing.get(&flow.from).copied().unwrap_or(0)))
                })
                .ok_or(SimulationApplyError::ArithmeticOverflow)?;
            if source_water < i64::from(flow.amount) {
                return Err(SimulationApplyError::WaterUnderflow {
                    coord: flow.from,
                    available: source_water as u32,
                    required: flow.amount,
                });
            }
            let expected_destination = flow
                .from
                .horizontal_neighbors()
                .into_iter()
                .filter_map(|candidate| self.hydrology.get(candidate).map(|cell| (candidate, cell)))
                .filter(|(_, cell)| cell.elevation < source.elevation)
                .min_by_key(|(candidate, cell)| (cell.elevation, *candidate));
            let Some((expected_to, expected_destination_cell)) = expected_destination else {
                return Err(SimulationApplyError::FlowTransitionMismatch {
                    from: flow.from,
                    to: flow.to,
                    actual: flow.amount,
                    expected: 0,
                });
            };
            if expected_to != flow.to {
                return Err(SimulationApplyError::FlowTransitionMismatch {
                    from: flow.from,
                    to: flow.to,
                    actual: flow.amount,
                    expected: 0,
                });
            }
            let available = u32::try_from(source_water)
                .map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
            let retained = match self.config.coupling {
                Some(config) => retained_water(
                    available,
                    self.ecology.cover_at(flow.from),
                    config.retention_ratio,
                ),
                None => 0,
            };
            let available = available.saturating_sub(retained);
            let available = match climate.as_ref() {
                Some(field) => apply_coefficient(available, field.coefficients(flow.from).runoff),
                None => available,
            };
            let available = match weather.as_ref() {
                Some(field) => field.runoff_at(flow.from).apply(available),
                None => available,
            };
            // A scarred cell sheds the rain it no longer intercepts, so the
            // sampled layer scales the routed volume exactly where the tick
            // scaled it: after the weather event, before the downhill split.
            let available = match disturbance.as_ref() {
                Some(field) => field.runoff_at(flow.from).apply(available),
                None => available,
            };
            // A ponded cell releases only the configured discharge share of its
            // available water, so replay applies the same coefficient the sender
            // applied, sampled from the same basins.
            let available = match lake_coefficients
                .as_ref()
                .and_then(|map| map.get(&flow.from).copied())
            {
                Some(coefficient) => apply_coefficient(available, coefficient),
                None => available,
            };
            let downhill = u32::try_from(
                i64::from(source.elevation) - i64::from(expected_destination_cell.elevation),
            )
            .unwrap_or(u32::MAX);
            let quarter = available.saturating_add(3) / 4;
            let slope_limit = downhill
                .saturating_add(1)
                .saturating_add(u32::from(source.permeability) / 16);
            let melted_to = melt_supply.get(&flow.to).copied().unwrap_or(0);
            let free_space = expected_destination_cell
                .capacity
                .saturating_sub(expected_destination_cell.water)
                .saturating_sub(melted_to)
                .saturating_sub(incoming.get(&flow.to).copied().unwrap_or(0));
            let expected_amount = available.min(quarter).min(slope_limit).min(free_space);
            let expected_amount = match self.config.ice {
                Some(config) => apply_coefficient(
                    expected_amount,
                    drain_coefficient(
                        source.water.saturating_add(melted_in),
                        source.ice,
                        config.lock_gain,
                    ),
                ),
                None => expected_amount,
            };
            if flow.amount != expected_amount {
                return Err(SimulationApplyError::FlowTransitionMismatch {
                    from: flow.from,
                    to: flow.to,
                    actual: flow.amount,
                    expected: expected_amount,
                });
            }
            let incoming_amount = flow.amount;
            outgoing
                .entry(flow.from)
                .and_modify(|value| *value = value.saturating_add(flow.amount))
                .or_insert(flow.amount);
            incoming
                .entry(flow.to)
                .and_modify(|value| *value = value.saturating_add(incoming_amount))
                .or_insert(incoming_amount);
            let incoming = i64::from(flow.amount);
            adjust_water(&mut flow_adjustments, flow.from, -incoming)?;
            adjust_water(&mut flow_adjustments, flow.to, incoming)?;
        }
        // The melt water the sender credited before routing is part of the same
        // water arithmetic, so it joins the accumulating adjustment and every
        // later stage reads the water the tick actually routed with.
        for (coord, water) in &melt_supply {
            adjust_water(&mut flow_adjustments, *coord, i64::from(*water))?;
        }
        // The lake ledger of the tick is validated against the water the routing
        // above produced: every record must be unique, in canonical ascending
        // order, and must name the water its cell held when the ledger started.
        // The net transition then joins the same adjustment map, so the ledger is
        // replayed exactly once and in the order the phase emitted it.
        let mut lake_coordinates = BTreeSet::new();
        let mut previous_lake = None;
        for lake in &delta.lake_deltas {
            if lake.before_water == lake.after_water {
                return Err(SimulationApplyError::InvalidLakeRecord(lake.coord));
            }
            if let Some(previous) = previous_lake
                && previous >= lake.coord
            {
                return Err(SimulationApplyError::NonCanonicalLakeOrder {
                    previous,
                    current: lake.coord,
                });
            }
            previous_lake = Some(lake.coord);
            if !lake_coordinates.insert(lake.coord) {
                return Err(SimulationApplyError::DuplicateLakeCoordinate(lake.coord));
            }
            let cell = self
                .hydrology
                .get(lake.coord)
                .ok_or(SimulationApplyError::MissingLakeCell(lake.coord))?;
            let water = adjusted_water(
                cell.water,
                flow_adjustments.get(&lake.coord).copied().unwrap_or(0),
            )?;
            let water =
                u32::try_from(water).map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
            if water != lake.before_water {
                return Err(SimulationApplyError::LakeTransitionMismatch {
                    coord: lake.coord,
                    expected: lake.before_water,
                    actual: water,
                });
            }
            adjust_water(
                &mut flow_adjustments,
                lake.coord,
                i64::from(lake.after_water) - i64::from(lake.before_water),
            )?;
        }

        let mut voxel_coordinates = BTreeSet::new();
        for voxel in &delta.voxel_deltas {
            if voxel.before_mass < voxel.after_mass
                || voxel.before_mass - voxel.after_mass != voxel.removed_mass
            {
                return Err(SimulationApplyError::InvalidVoxelTransition);
            }
            if !voxel_coordinates.insert(voxel.coord) {
                return Err(SimulationApplyError::DuplicateVoxelCoordinate(voxel.coord));
            }
            let current = self
                .voxels
                .get(voxel.coord)
                .ok_or(SimulationApplyError::MissingVoxelCell(voxel.coord))?;
            if current.material != voxel.material {
                return Err(SimulationApplyError::VoxelMaterialMismatch {
                    coord: voxel.coord,
                    actual: current.material,
                    expected: voxel.material,
                });
            }
            if current.hardness != voxel.hardness {
                return Err(SimulationApplyError::VoxelHardnessMismatch {
                    coord: voxel.coord,
                    actual: current.hardness,
                    expected: voxel.hardness,
                });
            }
            if current.mass != voxel.before_mass {
                return Err(SimulationApplyError::VoxelMassMismatch {
                    coord: voxel.coord,
                    actual: current.mass,
                    expected: voxel.before_mass,
                });
            }
            if voxel.removed_mass != 0 {
                let water = self
                    .hydrology
                    .get(voxel.coord)
                    .ok_or(SimulationApplyError::MissingHydrologyCell(voxel.coord))?;
                let available = adjusted_water(
                    water.water,
                    flow_adjustments.get(&voxel.coord).copied().unwrap_or(0),
                )?;
                let water_cost = voxel
                    .removed_mass
                    .checked_mul(self.config.water_cost_per_mass)
                    .ok_or(SimulationApplyError::ArithmeticOverflow)?;
                let erodibility = climate.as_ref().map_or(NEUTRAL_COEFFICIENT, |field| {
                    field.coefficients(voxel.coord).erodibility
                });
                let payable = u32::try_from(available)
                    .map_err(|_| SimulationApplyError::ArithmeticOverflow)?
                    / self.config.water_cost_per_mass;
                let removable = apply_coefficient(payable, erodibility);
                let removable = match weather.as_ref() {
                    Some(field) => field.erosion_at(voxel.coord).apply(removable).min(payable),
                    None => removable,
                };
                // The pack that covered the ground during the tick is the one the
                // records carry, so the protection is rebuilt from the planned
                // depth and falls back to the stored depth for an uncovered cell.
                let removable = match self.config.snow {
                    Some(config) => apply_coefficient(
                        removable,
                        snow_protection(
                            snow_after
                                .get(&voxel.coord)
                                .copied()
                                .unwrap_or_else(|| self.snow.depth_at(voxel.coord)),
                            config.protection_gain,
                        ),
                    ),
                    None => removable,
                };
                let expected_removed = current
                    .mass
                    .min(removable)
                    .min(self.config.max_erosion_mass)
                    .min(u32::from(current.hardness).saturating_add(1));
                if voxel.removed_mass != expected_removed {
                    return Err(SimulationApplyError::VoxelRemovalMismatch {
                        coord: voxel.coord,
                        actual: voxel.removed_mass,
                        expected: expected_removed,
                    });
                }
                if i64::from(water_cost) > available {
                    return Err(SimulationApplyError::ErosionWaterUnderflow {
                        coord: voxel.coord,
                        available: u32::try_from(available)
                            .map_err(|_| SimulationApplyError::ArithmeticOverflow)?,
                        required: water_cost,
                    });
                }
                adjust_water(&mut flow_adjustments, voxel.coord, -i64::from(water_cost))?;
            }
        }

        let mut fragment_keys = BTreeSet::new();
        for fragment in &delta.fragment_deltas {
            if fragment.mass == 0 {
                return Err(SimulationApplyError::InvalidFragment);
            }
            if !fragment_keys.insert(fragment.stable_key)
                || self.fragments.get(fragment.stable_key).is_some()
            {
                return Err(SimulationApplyError::DuplicateFragmentKey(
                    fragment.stable_key,
                ));
            }
        }

        // Transport is a pure function of the records validated above, so replay
        // reproduces the fertility adjustments without a second copy in the
        // delta. The ecology phase of the sender grew against these values.
        let mut nutrient_after_values = BTreeMap::<CellCoord, u16>::new();
        if let Some(config) = self.config.coupling {
            let channel = match (river.as_ref(), self.config.river) {
                (Some(network), Some(river_config)) => Some(ChannelSettle {
                    cells: network.cells(),
                    settle_ratio: river_config.channel_settle_ratio,
                }),
                _ => None,
            };
            // The coverage of a receiving cell is rebuilt from the water the
            // replay reconstructed and the ice the cell held at the start of the
            // tick, which is exactly what the sender's transport read.
            let ice_coverage_map = self.config.ice.map(|_| {
                self.hydrology
                    .coordinates(None)
                    .into_iter()
                    .filter_map(|coord| {
                        let cell = self.hydrology.get(coord)?;
                        let water = adjusted_water(
                            cell.water,
                            flow_adjustments.get(&coord).copied().unwrap_or(0),
                        )
                        .ok()?;
                        let share = ice_coverage(u32::try_from(water).ok()?, cell.ice);
                        (share > 0).then_some((coord, share))
                    })
                    .collect::<BTreeMap<CellCoord, u16>>()
            });
            let ice = match (self.config.ice, ice_coverage_map.as_ref()) {
                (Some(config), Some(coverage)) => Some(IceSettle {
                    coverage,
                    gain: config.settle_gain,
                }),
                _ => None,
            };
            let transport = plan_transport_with_covers(
                &delta.flow_deltas,
                &delta.voxel_deltas,
                config,
                channel,
                ice,
            );
            for nutrient in &transport.nutrients {
                if let Some(cell) = self.ecology.get(nutrient.coord) {
                    nutrient_after_values.insert(
                        nutrient.coord,
                        nutrient_after(cell.fertility, nutrient.removed, nutrient.added),
                    );
                }
            }
        }

        // The state the growth phase closed with, keyed by cell: the biomass it
        // grew to and the fertility the surviving nutrients left. The
        // disturbance records are validated against exactly this pair, because
        // it is the pair the sender's clearing phase read.
        let mut post_ecology = BTreeMap::<CellCoord, u32>::new();
        let mut ecology_coordinates = BTreeSet::new();
        for ecology in &delta.ecology_deltas {
            if !ecology_coordinates.insert(ecology.coord) {
                return Err(SimulationApplyError::DuplicateEcologyCoordinate(
                    ecology.coord,
                ));
            }
            let current = self
                .ecology
                .get(ecology.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(ecology.coord))?;
            if current.biomass != ecology.before_biomass {
                return Err(SimulationApplyError::EcologyBiomassMismatch {
                    coord: ecology.coord,
                    actual: current.biomass,
                    expected: ecology.before_biomass,
                });
            }
            if ecology.after_biomass > current.capacity {
                return Err(SimulationApplyError::EcologyCapacityExceeded {
                    coord: ecology.coord,
                    biomass: ecology.after_biomass,
                    capacity: current.capacity,
                });
            }
            let moisture = match self.hydrology.get(ecology.coord) {
                Some(hydrology) => {
                    let water = adjusted_water(
                        hydrology.water,
                        flow_adjustments.get(&ecology.coord).copied().unwrap_or(0),
                    )?;
                    if hydrology.capacity == 0 {
                        0
                    } else {
                        ((u64::try_from(water)
                            .map_err(|_| SimulationApplyError::ArithmeticOverflow)?
                            * 65_535)
                            / u64::from(hydrology.capacity))
                        .min(65_535) as u16
                    }
                }
                None => 0,
            };
            if ecology.moisture != moisture {
                return Err(SimulationApplyError::EcologyMoistureMismatch {
                    coord: ecology.coord,
                    actual: ecology.moisture,
                    expected: moisture,
                });
            }
            let stress = moisture.abs_diff(self.config.ecology.preferred_moisture);
            if ecology.stress != stress {
                return Err(SimulationApplyError::EcologyStressMismatch {
                    coord: ecology.coord,
                    actual: ecology.stress,
                    expected: stress,
                });
            }
            let neighbor_sum: u64 = ecology
                .coord
                .horizontal_neighbors()
                .into_iter()
                .filter_map(|neighbor| {
                    self.ecology
                        .get(neighbor)
                        .map(|value| u64::from(value.biomass))
                })
                .sum();
            let neighbor_average = (neighbor_sum / 4).min(u64::from(current.capacity)) as u32;
            let fertility = nutrient_after_values
                .get(&ecology.coord)
                .copied()
                .unwrap_or(current.fertility);
            let potential = (u64::from(fertility) * u64::from(moisture) / 65_535) as u32
                / u32::from(self.config.ecology.growth_divisor);
            let potential = match climate.as_ref() {
                Some(field) => {
                    apply_coefficient(potential, field.coefficients(ecology.coord).suitability)
                }
                None => potential,
            };
            let potential = match disturbance.as_ref() {
                Some(field) => apply_coefficient(potential, field.suitability_at(ecology.coord)),
                None => potential,
            };
            let potential = match vegetation.as_ref() {
                Some(field) => apply_coefficient(potential, field.growth_gate_at(ecology.coord)),
                None => potential,
            };
            let potential = match disturbance.as_ref() {
                Some(field) => apply_coefficient(potential, field.growth_gate_at(ecology.coord)),
                None => potential,
            };
            // The pack the sender grew against is the one the records carry, and
            // the ice side is the volume the cell held at the start of the tick.
            let potential = match self.config.snow {
                Some(config) => apply_coefficient(
                    potential,
                    snow_suitability(
                        snow_after
                            .get(&ecology.coord)
                            .copied()
                            .unwrap_or_else(|| self.snow.depth_at(ecology.coord)),
                        config.suitability_gain,
                    ),
                ),
                None => potential,
            };
            let potential = match (self.config.ice, self.hydrology.get(ecology.coord)) {
                (Some(config), Some(cell)) => {
                    let water = adjusted_water(
                        cell.water,
                        flow_adjustments.get(&ecology.coord).copied().unwrap_or(0),
                    )?;
                    let water = u32::try_from(water)
                        .map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
                    apply_coefficient(
                        potential,
                        ice_suitability_at(water, cell.ice, config.suitability_gain),
                    )
                }
                _ => potential,
            };
            let crowding_loss = neighbor_average.saturating_sub(current.biomass) / 32;
            let stress_loss = u32::from(stress) / u32::from(self.config.ecology.stress_divisor);
            let growth = potential.min(current.capacity.saturating_sub(current.biomass));
            let expected_after = current
                .biomass
                .saturating_add(growth)
                .saturating_sub(crowding_loss.saturating_add(stress_loss));
            if ecology.after_biomass != expected_after {
                return Err(SimulationApplyError::EcologyTransitionMismatch {
                    coord: ecology.coord,
                    actual: ecology.after_biomass,
                    expected: expected_after,
                });
            }
            post_ecology.insert(ecology.coord, ecology.after_biomass);
        }

        // The disturbance records are validated against the state the growth
        // phase closed with, which is the state the sender's clearing phase
        // read. Every cell the sampled layer transitions must travel in the
        // delta, and every record must be justified by one, so the count is
        // re-derived from the sample instead of being trusted.
        if let Some(field) = disturbance.as_ref() {
            let mut disturbance_coordinates = BTreeSet::new();
            for entry in &delta.disturbance_deltas {
                if !disturbance_coordinates.insert(entry.coord) {
                    return Err(SimulationApplyError::DuplicateDisturbanceCoordinate(
                        entry.coord,
                    ));
                }
                let sample = field
                    .get(entry.coord)
                    .ok_or(SimulationApplyError::MissingDisturbanceSample(entry.coord))?;
                let baseline = disturbed_ecology(
                    self.ecology.get(entry.coord),
                    post_ecology.get(&entry.coord).copied(),
                    nutrient_after_values.get(&entry.coord).copied(),
                )
                .ok_or(SimulationApplyError::MissingEcologyCell(entry.coord))?;
                if entry.before_biomass != baseline.biomass
                    || entry.before_fertility != baseline.fertility
                {
                    return Err(SimulationApplyError::InvalidDisturbanceRecord(entry.coord));
                }
                let expected = transition(sample, baseline)
                    .ok_or(SimulationApplyError::InvalidDisturbanceRecord(entry.coord))?;
                if expected.kind != entry.kind {
                    return Err(SimulationApplyError::DisturbanceKindMismatch {
                        coord: entry.coord,
                        expected: entry.kind,
                        actual: expected.kind,
                    });
                }
                if expected.after_biomass != entry.after_biomass {
                    return Err(SimulationApplyError::DisturbanceTransitionMismatch {
                        coord: entry.coord,
                        expected: entry.after_biomass,
                        actual: expected.after_biomass,
                    });
                }
                if expected.after_fertility != entry.after_fertility {
                    return Err(SimulationApplyError::DisturbanceFertilityMismatch {
                        coord: entry.coord,
                        expected: entry.after_fertility,
                        actual: expected.after_fertility,
                    });
                }
            }
            let expected = planned_transitions(field, |coord| {
                disturbed_ecology(
                    self.ecology.get(coord),
                    post_ecology.get(&coord).copied(),
                    nutrient_after_values.get(&coord).copied(),
                )
            });
            let expected = u32::try_from(expected.len()).unwrap_or(u32::MAX);
            let actual = u32::try_from(delta.disturbance_deltas.len()).unwrap_or(u32::MAX);
            if expected != actual {
                return Err(SimulationApplyError::DisturbanceRecordCountMismatch {
                    actual,
                    expected,
                });
            }
        }

        // The water phase is validated last because it reads the liquid volume
        // the tick ended routing with, which is only known once every water
        // adjustment is accumulated. Freezing and thawing move exactly the
        // recorded volume between the phases, so `liquid + ice` is invariant.
        let mut ice_coordinates = BTreeSet::new();
        for entry in &delta.ice_deltas {
            if !ice_coordinates.insert(entry.coord) {
                return Err(SimulationApplyError::DuplicateIceCoordinate(entry.coord));
            }
            let cell = self
                .hydrology
                .get(entry.coord)
                .ok_or(SimulationApplyError::MissingHydrologyCell(entry.coord))?;
            let liquid = adjusted_water(
                cell.water,
                flow_adjustments.get(&entry.coord).copied().unwrap_or(0),
            )?;
            let liquid =
                u32::try_from(liquid).map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
            if liquid != entry.before_water || cell.ice != entry.before_ice {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.before_water,
                    actual_water: liquid,
                });
            }
            if (entry.frozen == 0) == (entry.thawed == 0) {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.before_water,
                    actual_water: liquid,
                });
            }
            let closed_water = entry
                .before_water
                .saturating_add(entry.thawed)
                .saturating_sub(entry.frozen);
            let closed_ice = entry
                .before_ice
                .saturating_add(entry.frozen)
                .saturating_sub(entry.thawed);
            if closed_water != entry.after_water || closed_ice != entry.after_ice {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.after_water,
                    actual_water: closed_water,
                });
            }
        }

        // The food web is validated against the stocks the receiver stores before
        // any field is written, so a divergent replay is rejected instead of
        // published. Every stock is addressed at most once, starts from the value
        // the receiver holds, closes its own accounting identity, and leaves the
        // summed emigration of each species equal to its summed immigration.
        validate_population_delta(&self.population, &delta.population_deltas, false)?;

        for (coord, adjustment) in flow_adjustments {
            let cell = self
                .hydrology
                .cells_mut()
                .get_mut(&coord)
                .ok_or(SimulationApplyError::MissingHydrologyCell(coord))?;
            let water = adjusted_water(cell.water, adjustment)?;
            cell.water =
                u32::try_from(water).map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
        }
        for entry in &delta.ice_deltas {
            if let Some(cell) = self.hydrology.cells_mut().get_mut(&entry.coord) {
                cell.water = entry.after_water;
                cell.ice = entry.after_ice;
            }
        }
        for entry in &delta.snow_deltas {
            self.snow.set(SnowCell::new(
                entry.coord,
                entry.after_depth_mm,
                SNOW_DENSITY_Q16,
            ));
        }
        for voxel in &delta.voxel_deltas {
            let current = self
                .voxels
                .get(voxel.coord)
                .ok_or(SimulationApplyError::MissingVoxelCell(voxel.coord))?;
            if voxel.after_mass == 0 {
                self.voxels.remove(voxel.coord);
            } else {
                self.voxels.set(
                    voxel.coord,
                    VoxelCell {
                        mass: voxel.after_mass,
                        ..current
                    },
                );
            }
        }
        for ecology in &delta.ecology_deltas {
            let current = self
                .ecology
                .get(ecology.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(ecology.coord))?;
            self.ecology.set(
                ecology.coord,
                crate::ecology::EcologyCell {
                    biomass: ecology.after_biomass,
                    ..current
                },
            );
        }
        for (coord, fertility) in nutrient_after_values {
            let current = self
                .ecology
                .get(coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(coord))?;
            self.ecology.set(
                coord,
                crate::ecology::EcologyCell {
                    fertility,
                    ..current
                },
            );
        }
        // The clearing lands on top of the state the growth phase and the
        // nutrient restore left, which is exactly the state it was validated
        // against, so both the cleared biomass and the burnt fertility are
        // written after them.
        for entry in &delta.disturbance_deltas {
            let current = self
                .ecology
                .get(entry.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(entry.coord))?;
            self.ecology.set(
                entry.coord,
                crate::ecology::EcologyCell {
                    biomass: entry.after_biomass,
                    fertility: entry.after_fertility,
                    capacity: current.capacity,
                },
            );
        }
        for fragment in &delta.fragment_deltas {
            self.fragments.set(*fragment);
        }
        for entry in &delta.population_deltas {
            self.population
                .set_stock(entry.coord, entry.species, entry.after);
        }
        // The phase replaces the whole field, so the tick its stocks describe only
        // advances on a side where the phase actually ran.
        if self.population_phase_runs() {
            self.population.set_tick(delta.tick);
        }
        self.tick = delta.tick;
        Ok(())
    }

    /// Reverses one previously applied simulation delta without rerunning the
    /// simulation.
    ///
    /// The receiver must currently be at `delta.tick`. Validation completes
    /// against the post-delta state before any field is mutated, so a failed
    /// rollback leaves the simulation unchanged. Voxel hardness and fragment
    /// payloads are part of the delta because restoring only mass would lose
    /// the state needed by a later deterministic tick.
    pub fn reverse_delta(&mut self, delta: &SimulationDelta) -> Result<(), SimulationApplyError> {
        if self.tick != delta.tick {
            return Err(SimulationApplyError::ReverseTickMismatch {
                expected: self.tick,
                actual: delta.tick,
            });
        }
        let previous_tick = delta
            .tick
            .checked_sub(1)
            .ok_or(SimulationApplyError::ArithmeticOverflow)?;

        // The layer is sampled again so the reversal can refuse a record that
        // the tick could not have produced, exactly like the forward direction.
        let disturbance = match self.config.disturbance {
            Some(config) => {
                let coordinates = self.ecology.coordinates(self.config.active_region);
                Some(DisturbanceField::build(config, delta.tick, &coordinates))
            }
            None => None,
        };

        let mut water_adjustments = BTreeMap::<CellCoord, i64>::new();
        let mut flow_sources = BTreeSet::new();
        let mut previous_source = None;
        for flow in &delta.flow_deltas {
            if flow.amount == 0 || flow.from == flow.to {
                return Err(SimulationApplyError::InvalidFlow);
            }
            if let Some(previous) = previous_source
                && previous >= flow.from
            {
                return Err(SimulationApplyError::NonCanonicalFlowOrder {
                    previous,
                    current: flow.from,
                });
            }
            previous_source = Some(flow.from);
            if !flow_sources.insert(flow.from) {
                return Err(SimulationApplyError::DuplicateFlowSource(flow.from));
            }
            self.hydrology
                .get(flow.from)
                .ok_or(SimulationApplyError::MissingHydrologyCell(flow.from))?;
            let destination = self
                .hydrology
                .get(flow.to)
                .ok_or(SimulationApplyError::MissingHydrologyCell(flow.to))?;
            if destination.water < flow.amount {
                return Err(SimulationApplyError::WaterUnderflow {
                    coord: flow.to,
                    available: destination.water,
                    required: flow.amount,
                });
            }
            adjust_water(&mut water_adjustments, flow.from, i64::from(flow.amount))?;
            adjust_water(&mut water_adjustments, flow.to, -i64::from(flow.amount))?;
        }
        // The lake ledger is reversed with the same net transition it carries:
        // every record must end at the water the receiver stores, and the
        // restoration subtracts exactly what the phase added. Records share the
        // water adjustment map, so the reversal is one pass like the forward
        // direction.
        let mut lake_coordinates = BTreeSet::new();
        let mut previous_lake = None;
        for lake in &delta.lake_deltas {
            if lake.before_water == lake.after_water {
                return Err(SimulationApplyError::InvalidLakeRecord(lake.coord));
            }
            if let Some(previous) = previous_lake
                && previous >= lake.coord
            {
                return Err(SimulationApplyError::NonCanonicalLakeOrder {
                    previous,
                    current: lake.coord,
                });
            }
            previous_lake = Some(lake.coord);
            if !lake_coordinates.insert(lake.coord) {
                return Err(SimulationApplyError::DuplicateLakeCoordinate(lake.coord));
            }
            let cell = self
                .hydrology
                .get(lake.coord)
                .ok_or(SimulationApplyError::MissingLakeCell(lake.coord))?;
            let water = adjusted_water(
                cell.water,
                water_adjustments.get(&lake.coord).copied().unwrap_or(0),
            )?;
            let water =
                u32::try_from(water).map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
            if water != lake.after_water {
                return Err(SimulationApplyError::LakeTransitionMismatch {
                    coord: lake.coord,
                    expected: lake.after_water,
                    actual: water,
                });
            }
            adjust_water(
                &mut water_adjustments,
                lake.coord,
                i64::from(lake.before_water) - i64::from(lake.after_water),
            )?;
        }

        let mut voxel_coordinates = BTreeSet::new();
        for voxel in &delta.voxel_deltas {
            if voxel.before_mass < voxel.after_mass
                || voxel.before_mass - voxel.after_mass != voxel.removed_mass
                || voxel.before_mass == 0
            {
                return Err(SimulationApplyError::InvalidVoxelTransition);
            }
            if !voxel_coordinates.insert(voxel.coord) {
                return Err(SimulationApplyError::DuplicateVoxelCoordinate(voxel.coord));
            }
            match self.voxels.get(voxel.coord) {
                Some(current) => {
                    if current.material != voxel.material {
                        return Err(SimulationApplyError::VoxelMaterialMismatch {
                            coord: voxel.coord,
                            actual: current.material,
                            expected: voxel.material,
                        });
                    }
                    if current.hardness != voxel.hardness {
                        return Err(SimulationApplyError::VoxelHardnessMismatch {
                            coord: voxel.coord,
                            actual: current.hardness,
                            expected: voxel.hardness,
                        });
                    }
                    if current.mass != voxel.after_mass {
                        return Err(SimulationApplyError::VoxelMassMismatch {
                            coord: voxel.coord,
                            actual: current.mass,
                            expected: voxel.after_mass,
                        });
                    }
                }
                None if voxel.after_mass == 0 => {}
                None => {
                    return Err(SimulationApplyError::MissingVoxelCell(voxel.coord));
                }
            }
            let water_cost = voxel
                .removed_mass
                .checked_mul(self.config.water_cost_per_mass)
                .ok_or(SimulationApplyError::ArithmeticOverflow)?;
            adjust_water(&mut water_adjustments, voxel.coord, i64::from(water_cost))?;
        }

        // The phase change and the melt the tick credited are part of the same
        // water arithmetic as the flows, so reversing them here restores the
        // liquid volume the tick started from in a single pass. `liquid + ice`
        // is invariant across a phase change, and the melt only ever moved a
        // volume the pack record carries, so neither can invent water.
        let mut ice_coordinates = BTreeSet::new();
        for entry in &delta.ice_deltas {
            if !ice_coordinates.insert(entry.coord) {
                return Err(SimulationApplyError::DuplicateIceCoordinate(entry.coord));
            }
            let cell = self
                .hydrology
                .get(entry.coord)
                .ok_or(SimulationApplyError::MissingHydrologyCell(entry.coord))?;
            if cell.water != entry.after_water || cell.ice != entry.after_ice {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.after_water,
                    actual_water: cell.water,
                });
            }
            if (entry.frozen == 0) == (entry.thawed == 0) {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.after_water,
                    actual_water: cell.water,
                });
            }
            let closed_water = entry
                .before_water
                .saturating_add(entry.thawed)
                .saturating_sub(entry.frozen);
            let closed_ice = entry
                .before_ice
                .saturating_add(entry.frozen)
                .saturating_sub(entry.thawed);
            if closed_water != entry.after_water || closed_ice != entry.after_ice {
                return Err(SimulationApplyError::IceTransitionMismatch {
                    coord: entry.coord,
                    expected_water: entry.after_water,
                    actual_water: closed_water,
                });
            }
            let shift = i64::from(entry.frozen) - i64::from(entry.thawed);
            adjust_water(&mut water_adjustments, entry.coord, shift)?;
        }
        let mut snow_coordinates = BTreeSet::new();
        for entry in &delta.snow_deltas {
            if !snow_coordinates.insert(entry.coord) {
                return Err(SimulationApplyError::DuplicateSnowCoordinate(entry.coord));
            }
            let stored = self.snow.depth_at(entry.coord);
            if stored != entry.after_depth_mm {
                return Err(SimulationApplyError::SnowTransitionMismatch {
                    coord: entry.coord,
                    expected: entry.after_depth_mm,
                    actual: stored,
                });
            }
            let closed = entry
                .after_depth_mm
                .saturating_sub(entry.accumulated_mm)
                .saturating_add(entry.melted_mm);
            if closed != entry.before_depth_mm {
                return Err(SimulationApplyError::SnowTransitionMismatch {
                    coord: entry.coord,
                    expected: entry.before_depth_mm,
                    actual: closed,
                });
            }
            if entry.melt_water != 0 {
                adjust_water(
                    &mut water_adjustments,
                    entry.coord,
                    -i64::from(entry.melt_water),
                )?;
            }
        }

        let mut fragment_keys = BTreeSet::new();
        for fragment in &delta.fragment_deltas {
            if fragment.mass == 0 {
                return Err(SimulationApplyError::InvalidFragment);
            }
            if !fragment_keys.insert(fragment.stable_key) {
                return Err(SimulationApplyError::DuplicateFragmentKey(
                    fragment.stable_key,
                ));
            }
            let current = self.fragments.get(fragment.stable_key).ok_or(
                SimulationApplyError::MissingFragmentKey(fragment.stable_key),
            )?;
            if current != *fragment {
                return Err(SimulationApplyError::FragmentMismatch(fragment.stable_key));
            }
        }

        // The clearing is the outermost transition of the ecological side, so
        // its records are validated before the growth records they sit on top
        // of: the stored cell still carries the cleared biomass and the burnt
        // fertility, and the growth record underneath is what the reversal
        // restores from there.
        let mut disturbance_coordinates = BTreeSet::new();
        for entry in &delta.disturbance_deltas {
            if !disturbance_coordinates.insert(entry.coord) {
                return Err(SimulationApplyError::DuplicateDisturbanceCoordinate(
                    entry.coord,
                ));
            }
            if entry.before_biomass < entry.after_biomass {
                return Err(SimulationApplyError::InvalidDisturbanceRecord(entry.coord));
            }
            let current = self
                .ecology
                .get(entry.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(entry.coord))?;
            if current.biomass != entry.after_biomass {
                return Err(SimulationApplyError::DisturbanceTransitionMismatch {
                    coord: entry.coord,
                    expected: entry.after_biomass,
                    actual: current.biomass,
                });
            }
            if current.fertility != entry.after_fertility {
                return Err(SimulationApplyError::DisturbanceFertilityMismatch {
                    coord: entry.coord,
                    expected: entry.after_fertility,
                    actual: current.fertility,
                });
            }
            // The record must also be the one the sampled layer produces from
            // the state it claims to start at, which is what ties the reversal to
            // the schedule instead of to the record alone.
            let sample = field_for(&disturbance, entry.coord);
            let claim = crate::ecology::EcologyCell {
                biomass: entry.before_biomass,
                fertility: entry.before_fertility,
                capacity: current.capacity,
            };
            let closed = sample.and_then(|sample| transition(sample, claim));
            let closed =
                closed.ok_or(SimulationApplyError::InvalidDisturbanceRecord(entry.coord))?;
            if closed.kind != entry.kind
                || closed.after_biomass != entry.after_biomass
                || closed.after_fertility != entry.after_fertility
            {
                return Err(SimulationApplyError::InvalidDisturbanceRecord(entry.coord));
            }
        }

        let mut ecology_coordinates = BTreeSet::new();
        for ecology in &delta.ecology_deltas {
            if !ecology_coordinates.insert(ecology.coord) {
                return Err(SimulationApplyError::DuplicateEcologyCoordinate(
                    ecology.coord,
                ));
            }
            let current = self
                .ecology
                .get(ecology.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(ecology.coord))?;
            if current.biomass != ecology.after_biomass {
                return Err(SimulationApplyError::EcologyBiomassMismatch {
                    coord: ecology.coord,
                    actual: current.biomass,
                    expected: ecology.after_biomass,
                });
            }
            if ecology.before_biomass > current.capacity {
                return Err(SimulationApplyError::EcologyCapacityExceeded {
                    coord: ecology.coord,
                    biomass: ecology.before_biomass,
                    capacity: current.capacity,
                });
            }
        }

        let mut nutrient_before_values = BTreeMap::<CellCoord, u16>::new();
        if let Some(config) = self.config.coupling {
            // The network depends only on the cell elevations, never on the
            // stored water, so the pre-tick network is reproduced here even
            // though the water adjustments of the reversal are applied later.
            let river = match self.config.river {
                Some(river_config) => Some(
                    RiverNetwork::build(&self.hydrology, self.config.active_region, river_config)
                        .map_err(|_| SimulationApplyError::RiverNetworkRejected)?,
                ),
                None => None,
            };
            let channel = match (river.as_ref(), self.config.river) {
                (Some(network), Some(river_config)) => Some(ChannelSettle {
                    cells: network.cells(),
                    settle_ratio: river_config.channel_settle_ratio,
                }),
                _ => None,
            };
            // The sender's transport read the ice each cell held at the start of
            // the tick, which the phase records carry; a cell without a record
            // never changed phase, so its stored ice is that same volume.
            let ice_by_coord = delta
                .ice_deltas
                .iter()
                .map(|entry| (entry.coord, (entry.before_water, entry.before_ice)))
                .collect::<BTreeMap<CellCoord, (u32, u32)>>();
            let ice_coverage_map = self.config.ice.map(|_| {
                self.hydrology
                    .coordinates(None)
                    .into_iter()
                    .filter_map(|coord| {
                        let (water, ice) = match ice_by_coord.get(&coord) {
                            Some(pair) => *pair,
                            None => {
                                let cell = self.hydrology.get(coord)?;
                                (cell.water, cell.ice)
                            }
                        };
                        let share = ice_coverage(water, ice);
                        (share > 0).then_some((coord, share))
                    })
                    .collect::<BTreeMap<CellCoord, u16>>()
            });
            let ice = match (self.config.ice, ice_coverage_map.as_ref()) {
                (Some(config), Some(coverage)) => Some(IceSettle {
                    coverage,
                    gain: config.settle_gain,
                }),
                _ => None,
            };
            let transport = plan_transport_with_covers(
                &delta.flow_deltas,
                &delta.voxel_deltas,
                config,
                channel,
                ice,
            );
            for nutrient in &transport.nutrients {
                let Some(cell) = self.ecology.get(nutrient.coord) else {
                    continue;
                };
                let before = nutrient_before(cell.fertility, nutrient.removed, nutrient.added)
                    .ok_or(SimulationApplyError::NutrientReversalSaturated {
                        coord: nutrient.coord,
                    })?;
                nutrient_before_values.insert(nutrient.coord, before);
            }
        }

        for (coord, adjustment) in &water_adjustments {
            let cell = self
                .hydrology
                .get(*coord)
                .ok_or(SimulationApplyError::MissingHydrologyCell(*coord))?;
            let water = adjusted_water(cell.water, *adjustment)?;
            if water > i64::from(cell.capacity) {
                return Err(SimulationApplyError::WaterCapacityExceeded {
                    coord: *coord,
                    current: cell.water,
                    incoming: u32::try_from(*adjustment).unwrap_or(u32::MAX),
                    capacity: cell.capacity,
                });
            }
        }

        // The food web is restored from the record once every other field has
        // been validated, so an inconsistent delta restores nothing.
        validate_population_delta(&self.population, &delta.population_deltas, true)?;

        for (coord, adjustment) in water_adjustments {
            let cell = self
                .hydrology
                .cells_mut()
                .get_mut(&coord)
                .ok_or(SimulationApplyError::MissingHydrologyCell(coord))?;
            cell.water = u32::try_from(adjusted_water(cell.water, adjustment)?)
                .map_err(|_| SimulationApplyError::ArithmeticOverflow)?;
        }
        // The ice side is restored from the record once every water adjustment
        // above has been folded in; the liquid side is already back at its
        // pre-tick value, because the phase shift was one of those adjustments
        // and `liquid + ice` never changed across the phase change itself.
        for entry in &delta.ice_deltas {
            if let Some(cell) = self.hydrology.cells_mut().get_mut(&entry.coord) {
                cell.ice = entry.before_ice;
            }
        }
        for entry in &delta.snow_deltas {
            self.snow.set(SnowCell::new(
                entry.coord,
                entry.before_depth_mm,
                SNOW_DENSITY_Q16,
            ));
        }
        for voxel in &delta.voxel_deltas {
            self.voxels.set(
                voxel.coord,
                VoxelCell {
                    material: voxel.material,
                    mass: voxel.before_mass,
                    hardness: voxel.hardness,
                },
            );
        }
        // The clearing is undone first, which puts the biomass back at the value
        // the growth phase closed with and the fertility back at the value the
        // surviving nutrients left. The growth restore below then takes the
        // biomass to its pre-tick value without touching that fertility, and the
        // nutrient restore takes the fertility back to its pre-tick value.
        for entry in &delta.disturbance_deltas {
            let current = self
                .ecology
                .get(entry.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(entry.coord))?;
            self.ecology.set(
                entry.coord,
                crate::ecology::EcologyCell {
                    biomass: entry.before_biomass,
                    fertility: entry.before_fertility,
                    capacity: current.capacity,
                },
            );
        }
        for ecology in &delta.ecology_deltas {
            let current = self
                .ecology
                .get(ecology.coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(ecology.coord))?;
            self.ecology.set(
                ecology.coord,
                crate::ecology::EcologyCell {
                    biomass: ecology.before_biomass,
                    ..current
                },
            );
        }
        for (coord, fertility) in nutrient_before_values {
            let current = self
                .ecology
                .get(coord)
                .ok_or(SimulationApplyError::MissingEcologyCell(coord))?;
            self.ecology.set(
                coord,
                crate::ecology::EcologyCell {
                    fertility,
                    ..current
                },
            );
        }
        for fragment in &delta.fragment_deltas {
            self.fragments.remove(fragment.stable_key);
        }
        for entry in &delta.population_deltas {
            self.population
                .set_stock(entry.coord, entry.species, entry.before);
        }
        if self.population_phase_runs() {
            self.population.set_tick(previous_tick);
        }
        self.tick = previous_tick;
        Ok(())
    }

    fn erode(
        &mut self,
        region: Option<Region>,
        budget: &mut BudgetLedger,
        dirty: &mut DirtyRegions,
        voxel_output: &mut Vec<VoxelDelta>,
        fragment_output: &mut Vec<FragmentDelta>,
        rates: ErosionRates<'_>,
    ) {
        let coordinates = self.voxels.coordinates(region);
        for coord in coordinates {
            let Some(before) = self.voxels.get(coord) else {
                continue;
            };
            let Some(water) = self.hydrology.get(coord) else {
                continue;
            };
            let erodibility = rates.climate.map_or(NEUTRAL_COEFFICIENT, |field| {
                field.coefficients(coord).erodibility
            });
            let payable = water.water / self.config.water_cost_per_mass;
            let removable = apply_coefficient(payable, erodibility);
            // The event layer scales the climate-driven erodibility; an
            // event-free sample is the identity multiplier. A detached mass can
            // never exceed what the remaining water pays for, otherwise the
            // emitted `VoxelDelta` would spend water the cell does not hold.
            let removable = match rates.weather {
                Some(field) => field.erosion_at(coord).apply(removable).min(payable),
                None => removable,
            };
            // A snow pack covers the surface and shields it from detachment, so
            // the erodible mass shrinks by the integer coefficient of the pack.
            // A coordinate without a pack reports the identity coefficient and
            // the previously computed mass is returned untouched, which keeps a
            // snow-free world bit-identical to the world without the layer.
            let removable = match rates.snow {
                Some(protection) => apply_coefficient(
                    removable,
                    protection
                        .get(&coord)
                        .copied()
                        .unwrap_or(NEUTRAL_COEFFICIENT),
                ),
                None => removable,
            };
            let removed = before
                .mass
                .min(removable)
                .min(self.config.max_erosion_mass)
                .min(u32::from(before.hardness).saturating_add(1));
            if removed == 0 {
                if budget.can_take(1, 0) {
                    budget.take(1, 0);
                }
                continue;
            }
            if !budget.can_take(1, 2) || !dirty.try_insert(Region::cell(coord).expand(1)) {
                continue;
            }
            budget.take(1, 2);
            let after_mass = before.mass - removed;
            if after_mass == 0 {
                self.voxels.remove(coord);
            } else if let Some(cell) = self.voxels.get(coord) {
                self.voxels.set(
                    coord,
                    VoxelCell {
                        mass: after_mass,
                        ..cell
                    },
                );
            }
            let water_cost = removed.saturating_mul(self.config.water_cost_per_mass);
            if let Some(cell) = self.hydrology.cells_mut().get_mut(&coord) {
                cell.water = cell.water.saturating_sub(water_cost);
            }
            voxel_output.push(VoxelDelta {
                coord,
                material: before.material,
                hardness: before.hardness,
                before_mass: before.mass,
                after_mass,
                removed_mass: removed,
            });
            let fragment = FragmentDelta {
                stable_key: stable_fragment_key(self.tick, coord, 0),
                origin: coord,
                mass: removed,
                material: before.material,
                velocity: [0, -1, 0],
            };
            fragment_output.push(fragment);
            self.fragments.set(fragment);
        }
    }
}

/// Validates one population transition list against the stocks a receiver holds.
///
/// `inverse` selects the direction: the forward direction requires each record to
/// start from the stored stock, and the inverse direction requires it to start
/// from the value the record left behind. Nothing is mutated, so a caller can
/// reject a delta before any part of it is published.
fn validate_population_delta(
    field: &PopulationField,
    entries: &[PopulationDelta],
    inverse: bool,
) -> Result<(), SimulationApplyError> {
    let mut slots = BTreeSet::new();
    let mut emigration = [0u64; SPECIES_COUNT];
    let mut immigration = [0u64; SPECIES_COUNT];
    for entry in entries {
        if !slots.insert((entry.coord, entry.species.index())) {
            return Err(SimulationApplyError::DuplicatePopulationRecord {
                coord: entry.coord,
                species: entry.species,
            });
        }
        if !entry.is_closed() || entry.after > POPULATION_CEILING {
            return Err(SimulationApplyError::InvalidPopulationRecord {
                coord: entry.coord,
                species: entry.species,
            });
        }
        let stored = field
            .get(entry.coord)
            .ok_or(SimulationApplyError::MissingPopulationCell(entry.coord))?
            .stock_of(entry.species);
        let expected = if inverse { entry.after } else { entry.before };
        if stored != expected {
            return Err(SimulationApplyError::PopulationTransitionMismatch {
                coord: entry.coord,
                species: entry.species,
                expected,
                actual: stored,
            });
        }
        let index = entry.species.index();
        emigration[index] = emigration[index].saturating_add(u64::from(entry.emigrated));
        immigration[index] = immigration[index].saturating_add(u64::from(entry.immigrated));
    }
    for species in Species::ALL {
        let index = species.index();
        if emigration[index] != immigration[index] {
            return Err(SimulationApplyError::PopulationMigrationUnbalanced {
                species,
                emigrated: emigration[index],
                immigrated: immigration[index],
            });
        }
    }
    Ok(())
}

fn adjusted_water(base: u32, adjustment: i64) -> Result<i64, SimulationApplyError> {
    i64::from(base)
        .checked_add(adjustment)
        .filter(|water| *water >= 0 && *water <= i64::from(u32::MAX))
        .ok_or(SimulationApplyError::ArithmeticOverflow)
}

/// Rebuilds the state one disturbance record must start from.
///
/// The clearing phase runs after the growth phase, so the record starts from the
/// biomass that phase closed with and from the fertility the surviving nutrients
/// left behind. A cell without a growth record keeps the stored biomass, because
/// an unchanged biomass emits no record.
/// Returns the sampled cell of one coordinate, or `None` without a layer.
fn field_for(
    disturbance: &Option<DisturbanceField>,
    coord: CellCoord,
) -> Option<crate::disturbance::DisturbanceCell> {
    disturbance.as_ref().and_then(|field| field.get(coord))
}

fn disturbed_ecology(
    current: Option<crate::ecology::EcologyCell>,
    post_biomass: Option<u32>,
    nutrient_after_value: Option<u16>,
) -> Option<crate::ecology::EcologyCell> {
    let current = current?;
    Some(crate::ecology::EcologyCell {
        biomass: post_biomass.unwrap_or(current.biomass),
        fertility: nutrient_after_value.unwrap_or(current.fertility),
        capacity: current.capacity,
    })
}

fn touch(touched: &mut Option<Region>, coord: CellCoord) {
    *touched = Some(match *touched {
        Some(region) => region.merge(Region::cell(coord)),
        None => Region::cell(coord),
    });
}

fn adjust_water(
    adjustments: &mut BTreeMap<CellCoord, i64>,
    coord: CellCoord,
    amount: i64,
) -> Result<(), SimulationApplyError> {
    let entry = adjustments.entry(coord).or_insert(0);
    *entry = entry
        .checked_add(amount)
        .ok_or(SimulationApplyError::ArithmeticOverflow)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_overflow_is_reported_without_mutating_state() {
        let mut sim = WorldSim::new(WorldSimConfig::default()).unwrap();
        sim.tick = u64::MAX;
        assert_eq!(sim.next_tick(), Err(SimulationError::TickOverflow));
        assert_eq!(
            sim.step(TickBudget::new(1, 1, 1)),
            Err(SimulationError::TickOverflow)
        );
        assert_eq!(sim.tick, u64::MAX);
    }
}
