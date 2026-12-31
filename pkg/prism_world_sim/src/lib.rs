//! Deterministic, budgeted, engine-neutral world simulation primitives.
//!
//! This crate owns bounded integer algorithms for local erosion, destructive
//! voxel deltas, fragment deltas, ecological state transitions, and discrete
//! hydrology. It does not model complete rigid-body, fluid, terrain, or
//! material physics. Every step is finite, deterministic, and returns the
//! changes and dirty regions needed by an external world owner.
//!
//! The three fields are coupled inside one tick in a fixed order: routing reads
//! the vegetation cover of the previous tick, erosion consumes water and voxel
//! mass, the transported mass settles along the flow field of that same tick,
//! the settled and washed mass moves nutrient into the ecological cells, and
//! the ecological transfer then closes the tick. The feedback from cover back
//! to runoff is therefore delayed by exactly one tick, which keeps the causal
//! graph of a tick acyclic and makes the coupling replayable and bounded.
//!
//! A deterministic integer climate samples every participating coordinate once
//! per tick from the coordinate, the explicit tick counter and a configuration;
//! it never reads a clock or a random source. The sampled precipitation,
//! temperature and vegetation suitability scale runoff, erosion and growth as
//! feed-forward coefficients, so the climate cannot observe the state of the
//! same tick and the one-tick cover delay stays the only feedback edge.
//!
//! A deterministic population layer closes the loop on top of the vegetation
//! cover: every cell carries one integer stock per fixed species, the cover and
//! the climate suitability set a carrying capacity, logistic growth and a fixed
//! predation table move the stocks, and a quota driven by habitat pressure
//! migrates individuals to the horizontal neighbours. Births, deaths, predation
//! and migration are all integer and every record closes its own balance
//! (`before + born + intake + immigrated == after + died + eaten + emigrated`).
//! The layer reads the cover of the tick it runs in and the stocks of the
//! previous tick, and nothing reads it back, so the feedback still spans exactly
//! one tick.
//!
//! A deterministic disturbance layer puts fire, wind throw and infestation on
//! top of the ecological state. Events are declared in a static spec table and
//! activate purely by phase, they remove biomass with a multiplicative
//! fixed-point coefficient instead of a constant subtraction, and the decaying
//! scar of an event feeds three integer multipliers back into the other layers:
//! the ecological suitability, the vegetation growth gate and the hydrologic
//! runoff. A disturbed cell therefore recovers only through the existing growth
//! channel, bounded by the fertility that survived and by the climate
//! suitability of the cell, which is exactly secondary succession. With no
//! configuration the layer is a structural no-op and the simulation stays
//! bit-identical to the pre-layer baseline.
//!
//! A deterministic lake layer ponders where the terrain cannot drain. An integer
//! priority flood assigns every cell the lowest level a water body covering it
//! must reach to escape to the domain rim, the wet cells that are connected
//! through the four horizontal neighbours form one lake with a stable identifier
//! derived from that level and the canonically ordered cell set, and the level
//! of the basin is a pure function of the water standing in its cells. The layer
//! only scales the water a lake cell releases downhill with a multiplicative
//! coefficient and moves the remaining water through an integer ledger that
//! closes every tick (`before + inflow == after + outflow + spill_out`); a lake
//! spills only once it stands at its spill elevation, and a storage above the
//! capacity of the basin is legal because the surplus simply stays ponded.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(test)]
#[path = "../text/unit/biome_vegetation.rs"]
mod biome_vegetation_evidence;
#[cfg(test)]
#[path = "../text/unit/climate.rs"]
mod climate_evidence;
#[cfg(test)]
#[path = "../text/unit/coupling.rs"]
mod coupling_evidence;
#[cfg(test)]
#[path = "../text/unit/cryosphere.rs"]
mod cryosphere_evidence;
#[cfg(test)]
#[path = "../text/unit/disturbance.rs"]
mod disturbance_evidence;
#[cfg(test)]
#[path = "../text/unit/lake.rs"]
mod lake_evidence;
#[cfg(test)]
#[path = "../text/unit/population.rs"]
mod population_evidence;
#[cfg(test)]
#[path = "../text/unit/weather_river.rs"]
mod weather_river_evidence;

mod biome;
mod climate;
mod codec;
mod cryosphere;
mod disturbance;
mod ecology;
mod hydrology;
mod lake;
#[cfg(feature = "persist")]
mod persist;
mod population;
mod river_network;
mod sim;
mod types;
mod vegetation;
mod voxel;
mod weather;

pub use biome::{
    classify, Biome, BiomeSample, ALPINE_ALTITUDE_M, ALPINE_SLOPE_MILLI, BIOME_COUNT,
    BOREAL_TEMPERATURE_MDEG_C, DESERT_PRECIPITATION_MM, FOREST_PRECIPITATION_MM,
    ICE_TEMPERATURE_MDEG_C, TROPICAL_TEMPERATURE_MDEG_C, TUNDRA_TEMPERATURE_MDEG_C,
    WETLAND_MAX_SLOPE_MILLI, WETLAND_PRECIPITATION_MM,
};
pub use climate::{
    annual_cosine, apply_coefficient, blend_coefficient, phase_for_tick, vegetation_suitability,
    ClimateBudget, ClimateBudgetDimension, ClimateBudgetExceeded, ClimateCell, ClimateCoefficients,
    ClimateConfig, ClimateField, ClimateRequirement, Season, ANNUAL_PHASE_MDEG,
    CLIMATE_SEASON_WORK, CLIMATE_WORK_PER_CELL, NEUTRAL_COEFFICIENT,
};
pub use codec::{
    decode_delta, decode_delta_with_limits, encode_delta, CodecError, DeltaDecodeLimits,
};
pub use cryosphere::{
    apply_ice, drain_coefficient, ice_coverage, ice_report, ice_suitability_at, plan_ice,
    plan_snow, settle_ratio_with_ice, snow_protection, snow_report, snow_suitability,
    CryosphereBudget, CryosphereBudgetDimension, CryosphereBudgetExceeded, CryosphereRequirement,
    IceConfig, IceDelta, IcePlan, IceReport, SnowCell, SnowConfig, SnowDelta, SnowField, SnowPlan,
    SnowReport, ICE_FREEZE_RATIO, ICE_LOCK_GAIN, ICE_SETTLE_GAIN, ICE_SUITABILITY_GAIN,
    ICE_THAW_RATIO, SNOW_DENSITY_Q16, SNOW_DEPTH_PER_PRECIPITATION, SNOW_MELT_ABOVE_MDEG_C,
    SNOW_MELT_PER_TICK, SNOW_MELT_SPAN_MDEG_C, SNOW_PROTECTION_DEPTH, SNOW_PROTECTION_GAIN,
    SNOW_SUITABILITY_DEPTH, SNOW_SUITABILITY_GAIN,
};
pub use disturbance::{
    DisturbanceBudget, DisturbanceBudgetDimension, DisturbanceBudgetExceeded, DisturbanceCell,
    DisturbanceCoefficients, DisturbanceConfig, DisturbanceDelta, DisturbanceEvent,
    DisturbanceField, DisturbanceKind, DisturbanceRequirement, DisturbanceSpec,
    DISTURBANCE_ENTRY_BYTES, DISTURBANCE_WORK_PER_CELL, DISTURBANCE_WORK_PER_OCCURRENCE,
};
pub use ecology::{EcologyCell, EcologyConfig, EcologyDelta, EcologyField};
pub use hydrology::{
    plan_transport, plan_transport_with_channel, plan_transport_with_covers, retained_water,
    ChannelSettle, FlowDelta, HydrologyAnalysis, HydrologyAnalysisBudget, HydrologyAnalysisCell,
    HydrologyAnalysisError, HydrologyCell, HydrologyDirection, HydrologyField,
    HydrologyRiverSegment, IceSettle, NutrientDelta, SedimentConfig, SedimentDeposit,
    SedimentExport, SedimentTransport,
};
pub use lake::{
    apply_ponding, lake_id, spill_elevations, spill_elevations_in_order, Lake, LakeBudget,
    LakeBudgetDimension, LakeBudgetExceeded, LakeConfig, LakeDelta, LakeError, LakeId, LakeReport,
    LakeRequirement, LakeSet, LakeSnapshot, SpillMap, SpillOrder, LAKE_ENTRY_BYTES,
    SPILL_WORK_PER_CELL,
};
#[cfg(feature = "persist")]
pub use persist::{
    simulation_delta_to_transaction, transaction_to_simulation_delta, SimulationPersistError,
    SIMULATION_DELTA_FIELD,
};
pub use population::{
    births, capacity_of, deaths, habitat_share, migration_quota, population_report, predation,
    PopulationBudget, PopulationBudgetDimension, PopulationBudgetExceeded, PopulationCell,
    PopulationConfig, PopulationDelta, PopulationField, PopulationInputs, PopulationPlan,
    PopulationReport, PopulationRequirement, Species, SpeciesTotal, GRAZER_CAPACITY_SHARE,
    HUNTER_EFFICIENCY, HUNTER_PREY_MIX, OMNIVORE_CAPACITY_SHARE, OMNIVORE_EFFICIENCY,
    POPULATION_CEILING, POPULATION_ENTRY_BYTES, POPULATION_WORK_PER_CELL, PREDATION,
    SEASON_BIRTH_SHARE, SPECIES_COUNT,
};
pub use river_network::{
    RiverConfig, RiverConfluence, RiverNetwork, RiverNetworkError, RiverReach, WatershedBudget,
    WatershedBudgetDimension, WatershedBudgetExceeded, WatershedRequirement,
    ACCUMULATION_WORK_PER_CELL,
};
pub use sim::{
    BudgetUsage, SimulationApplyError, SimulationDelta, SimulationError, TickBudget, TickReport,
    WorldSim, WorldSimConfig,
};
pub use types::{CellCoord, DirtyRegion, Region};
pub use vegetation::{
    cover_of, growth_gate, slope_milli, slope_share, vigor_at, VegetationBudget,
    VegetationBudgetDimension, VegetationBudgetExceeded, VegetationCell, VegetationConfig,
    VegetationField, VegetationRequirement, SLOPE_CEILING_MILLI, SLOPE_MILLI_PER_METRE,
    VEGETATION_ENTRY_BYTES, VEGETATION_WORK_PER_CELL,
};
pub use voxel::{
    stable_fragment_key, FragmentDelta, FragmentField, VoxelCell, VoxelDelta, VoxelField,
};
pub use weather::{
    WeatherCell, WeatherConfig, WeatherEvent, WeatherEventKind, WeatherEventSpec, WeatherField,
    WeatherRatio,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn populated_sim() -> WorldSim {
        let mut sim = WorldSim::new(WorldSimConfig::default()).unwrap();
        let source = CellCoord::new(0, 0, 0);
        let sink = CellCoord::new(1, 0, 0);
        sim.hydrology
            .set(source, HydrologyCell::new(2, 40, 100, u16::MAX));
        sim.hydrology
            .set(sink, HydrologyCell::new(0, 0, 100, u16::MAX));
        sim.voxels.set(source, VoxelCell::new(7, 5, 0).unwrap());
        sim.ecology
            .set(source, EcologyCell::new(4, 65_535, 100).unwrap());
        sim
    }

    #[test]
    fn one_tick_conserves_water_except_for_erosion_consumption() {
        let mut sim = populated_sim();
        let initial_water = sim.hydrology.water_at(CellCoord::new(0, 0, 0))
            + sim.hydrology.water_at(CellCoord::new(1, 0, 0));
        let report = sim.step(TickBudget::new(64, 64, 16)).unwrap();
        let final_water = sim.hydrology.water_at(CellCoord::new(0, 0, 0))
            + sim.hydrology.water_at(CellCoord::new(1, 0, 0));
        let consumed = report
            .delta
            .voxel_deltas
            .iter()
            .map(|delta| delta.removed_mass * 8)
            .sum::<u32>();
        let moved = report
            .delta
            .flow_deltas
            .iter()
            .map(|delta| delta.amount)
            .sum::<u32>();
        assert_eq!(moved, 10);
        assert_eq!(initial_water, final_water + consumed);
        assert_eq!(report.delta.voxel_deltas[0].removed_mass, 1);
    }

    #[test]
    fn identical_inputs_produce_identical_tick_reports() {
        let mut left = populated_sim();
        let mut right = populated_sim();
        let budget = TickBudget::new(64, 64, 16);
        assert_eq!(left.step(budget), right.step(budget));
        assert_eq!(left, right);
    }

    #[test]
    fn shared_budget_caps_work_and_output() {
        let mut sim = populated_sim();
        let report = sim.step(TickBudget::new(1, 1, 1)).unwrap();
        assert!(report.budget.work_units <= 1);
        assert!(report.budget.output_records <= 1);
        assert!(report.delta.voxel_deltas.is_empty());
        assert!(report.delta.fragment_deltas.is_empty());
    }

    #[test]
    fn dirty_regions_merge_adjacent_phase_outputs() {
        let mut sim = populated_sim();
        let report = sim.step(TickBudget::new(64, 64, 16)).unwrap();
        assert_eq!(report.dirty_regions.len(), 1);
        assert_eq!(
            report.dirty_regions[0].region,
            Region::new(CellCoord::new(-1, -1, -1), CellCoord::new(1, 1, 1)).unwrap()
        );
    }

    #[test]
    fn stable_fragment_keys_are_replayable_and_coordinate_sensitive() {
        let origin = CellCoord::new(-3, 2, 8);
        assert_eq!(
            stable_fragment_key(9, origin, 4),
            stable_fragment_key(9, origin, 4)
        );
        assert_ne!(
            stable_fragment_key(9, origin, 4),
            stable_fragment_key(10, origin, 4)
        );
        assert_ne!(
            stable_fragment_key(9, origin, 4),
            stable_fragment_key(9, CellCoord::new(-2, 2, 8), 4)
        );
    }

    #[test]
    fn extreme_elevation_difference_routes_without_signed_overflow() {
        let mut sim = WorldSim::new(WorldSimConfig::default()).unwrap();
        let source = CellCoord::new(0, 0, 0);
        let sink = CellCoord::new(1, 0, 0);
        sim.hydrology
            .set(source, HydrologyCell::new(i32::MAX, 40, 100, u16::MAX));
        sim.hydrology
            .set(sink, HydrologyCell::new(i32::MIN, 0, 100, u16::MAX));
        let report = sim.step(TickBudget::new(8, 8, 4)).unwrap();
        assert_eq!(report.delta.flow_deltas[0].amount, 10);
    }

    #[test]
    fn emitted_delta_replays_exactly_without_rerunning_simulation() {
        let mut source = populated_sim();
        let mut replay = source.clone();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();

        replay.apply_delta(&report.delta).unwrap();

        assert_eq!(replay, source);
        assert_eq!(replay.current_tick(), report.delta.tick);
    }

    #[test]
    fn emitted_delta_reverses_exactly_and_restores_deleted_voxel_state() {
        let mut source = populated_sim();
        source.voxels.set(
            CellCoord::new(0, 0, 0),
            VoxelCell::new(7, 1, 37).expect("positive mass"),
        );
        let before = source.clone();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();

        source.reverse_delta(&report.delta).unwrap();

        assert_eq!(source, before);
        assert_eq!(source.current_tick(), 0);
        assert_eq!(source.fragments.len(), 0);
    }

    #[test]
    fn reverse_rejects_tampered_post_state_without_mutation() {
        let mut source = populated_sim();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();
        let before = source.clone();
        let mut tampered = report.delta.clone();
        tampered.voxel_deltas[0].hardness = tampered.voxel_deltas[0].hardness.saturating_add(1);

        assert!(matches!(
            source.reverse_delta(&tampered),
            Err(SimulationApplyError::VoxelHardnessMismatch { .. })
        ));
        assert_eq!(source, before);
    }

    #[test]
    fn invalid_delta_is_rejected_before_any_state_mutation() {
        let mut sim = populated_sim();
        let before = sim.clone();
        let delta = SimulationDelta {
            tick: 1,
            flow_deltas: alloc::vec![FlowDelta {
                from: CellCoord::new(0, 0, 0),
                to: CellCoord::new(1, 0, 0),
                amount: 101,
            }],
            ..SimulationDelta::default()
        };

        assert!(matches!(
            sim.apply_delta(&delta),
            Err(SimulationApplyError::FlowTransitionMismatch { .. })
                | Err(SimulationApplyError::WaterCapacityExceeded { .. })
                | Err(SimulationApplyError::WaterUnderflow { .. })
        ));
        assert_eq!(sim, before);
    }

    #[test]
    fn replay_rejects_ecology_metadata_or_transition_tampering() {
        let mut source = populated_sim();
        let mut replay = source.clone();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();
        let mut delta = report.delta.clone();
        let original_stress = delta
            .ecology_deltas
            .first()
            .expect("fixture must emit an ecology delta")
            .stress;
        delta.ecology_deltas[0].stress = original_stress.wrapping_add(1);

        let before = replay.clone();
        assert!(matches!(
            replay.apply_delta(&delta),
            Err(SimulationApplyError::EcologyStressMismatch { .. })
        ));
        assert_eq!(replay, before);

        let ecology = &mut delta.ecology_deltas[0];
        ecology.stress = report.delta.ecology_deltas[0].stress;
        ecology.after_biomass = ecology.after_biomass.saturating_add(1);
        assert!(matches!(
            replay.apply_delta(&delta),
            Err(SimulationApplyError::EcologyTransitionMismatch { .. })
        ));
        assert_eq!(replay, before);
    }

    #[test]
    fn replay_rejects_flow_and_erosion_tampering_without_mutation() {
        let mut source = populated_sim();
        let mut replay = source.clone();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();

        let mut flow_tampered = report.delta.clone();
        flow_tampered.flow_deltas[0].amount -= 1;
        let before = replay.clone();
        assert!(matches!(
            replay.apply_delta(&flow_tampered),
            Err(SimulationApplyError::FlowTransitionMismatch { .. })
        ));
        assert_eq!(replay, before);

        let mut erosion_tampered = report.delta.clone();
        erosion_tampered.voxel_deltas[0].removed_mass += 1;
        erosion_tampered.voxel_deltas[0].after_mass -= 1;
        assert!(matches!(
            replay.apply_delta(&erosion_tampered),
            Err(SimulationApplyError::VoxelRemovalMismatch { .. })
        ));
        assert_eq!(replay, before);
    }

    #[test]
    fn replay_accepts_ecology_without_a_hydrology_cell() {
        let mut source = WorldSim::new(WorldSimConfig::default()).unwrap();
        let coord = CellCoord::new(0, 0, 0);
        source
            .ecology
            .set(coord, EcologyCell::new(4, 65_535, 100).unwrap());
        let mut replay = source.clone();
        let report = source.step(TickBudget::new(64, 64, 16)).unwrap();

        replay.apply_delta(&report.delta).unwrap();
        assert_eq!(replay, source);
    }
}
