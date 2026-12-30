//! Executable evidence for the snow pack and the water phase.
//!
//! The tests are mounted from `src/lib.rs` and only use the public crate
//! surface, so every number below is produced by the shipped equations rather
//! than by a test-only shortcut. Each fixture therefore states the temperature
//! its geometry produces, the coefficient the phase derives from it, and the
//! transition the tick actually wrote.

use super::*;

/// Water capacity of the fixture cells, large enough to stay unbound.
const CAPACITY: u32 = 60_000;

/// Budget that admits every phase of the fixtures.
const BUDGET: TickBudget = TickBudget::new(64, 64, 16);

/// Ecological parameters that hold biomass constant.
fn frozen_ecology() -> EcologyConfig {
    EcologyConfig::new(0, 65_535, 65_535).expect("documented ecology parameters")
}

/// Transport parameters with a readable settle fraction and one fertility point
/// per mass unit.
fn transport(settle_ratio: u16) -> SedimentConfig {
    SedimentConfig::new(0, settle_ratio, 4, 1).expect("documented transport parameters")
}

/// Returns a validated simulation configuration.
fn world_config() -> WorldSimConfig {
    WorldSimConfig::new(None, 8, 8, frozen_ecology()).expect("documented simulation parameters")
}

/// Runs one tick and returns its report, failing the test on rejection.
fn tick(sim: &mut WorldSim, budget: TickBudget) -> TickReport {
    sim.step(budget)
        .unwrap_or_else(|error| panic!("tick must be accepted, got {error:?}"))
}

/// Returns the snow section of a report.
fn snow_of(report: &TickReport) -> SnowReport {
    assert!(
        report.snow.is_some(),
        "a configured snow pack must be observable in the tick report"
    );
    report.snow.unwrap_or_default()
}

/// Returns the water-phase section of a report.
fn ice_of(report: &TickReport) -> IceReport {
    assert!(
        report.ice.is_some(),
        "a configured water phase must be observable in the tick report"
    );
    report.ice.unwrap_or_default()
}

/// Sums the water the tick routed.
fn routed_total(report: &TickReport) -> u64 {
    report
        .delta
        .flow_deltas
        .iter()
        .map(|flow| u64::from(flow.amount))
        .sum()
}

/// Precipitation the tick sampled at `coord`.
fn precipitation_of(report: &TickReport, coord: CellCoord) -> u32 {
    report
        .climate
        .as_ref()
        .and_then(|field| field.get(coord))
        .map_or(0, |cell| cell.precipitation_mm)
}

#[test]
fn snow_accumulates_for_twenty_cold_ticks() {
    // The cell sits at sea level on the equator and the season is frozen, so it
    // samples a constant 28_000 milli-degrees. Both thresholds sit above that
    // temperature, which makes every tick accumulate and no tick melt, and the
    // altitude drying term stays at zero so the precipitation is never clipped.
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let snow = SnowConfig::new(30_000, 30_000, 120_000).expect("documented snow parameters");
    let coord = CellCoord::new(0, 0, 0);
    let config = world_config().with_climate(climate).with_snow(snow);
    let mut sim = WorldSim::new(config).expect("the cold fixture must be accepted");
    sim.hydrology
        .set(coord, HydrologyCell::new(0, 0, CAPACITY, 0));

    let mut accumulated_total = 0u64;
    for _ in 0..20 {
        let report = tick(&mut sim, BUDGET);
        let section = snow_of(&report);
        // The temperature is constant, so the pack never melts and every tick
        // adds exactly its precipitation converted at the documented 10:1 depth
        // ratio.
        assert_eq!(
            section.melted_mm, 0,
            "a pack below the melt point holds still"
        );
        assert_eq!(section.melt_water, 0);
        let precipitation = precipitation_of(&report, coord);
        assert!(precipitation > 0, "the equator must precipitate every tick");
        assert_eq!(
            section.accumulated_mm,
            u64::from(precipitation) * u64::from(SNOW_DEPTH_PER_PRECIPITATION),
            "depth must be the precipitation times the documented ratio"
        );
        accumulated_total = accumulated_total.saturating_add(section.accumulated_mm);
        assert_eq!(
            section.depth_mm, accumulated_total,
            "depth is the running total"
        );
        let depth = u32::try_from(section.depth_mm).expect("the pack stays below u32::MAX");
        assert_eq!(
            section.water_equivalent,
            u64::from(apply_coefficient(depth, SNOW_DENSITY_Q16)),
            "the water equivalent is the density share of the depth"
        );
    }

    let stored = sim.snow.get(coord).expect("the pack must exist");
    // Measured over the twenty ticks: the equatorial base of 12_000 mm passes
    // the 0.75 summer factor as 9_000 mm, so every tick adds 90_000 mm of depth
    // and the pack closes at 1_800_000 mm of depth and 179_986 units of water
    // equivalent.
    assert_eq!(stored.depth_mm, 1_800_000);
    assert_eq!(stored.water_equivalent(), 179_986);
    assert_eq!(sim.snow.cell_count(), 1);
    assert_eq!(
        apply_coefficient(stored.depth_mm, SNOW_DENSITY_Q16),
        stored.water_equivalent()
    );
}

#[test]
fn snow_melt_increases_runoff_and_shrinks_the_pack() {
    // The source cell is at sea level, so it samples 28_000 milli-degrees, well
    // above the 20_000 melt point, and the pack releases a ramped share of the
    // per-tick melt budget.
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let snow = SnowConfig::new(0, 20_000, 120_000).expect("documented snow parameters");
    let source = CellCoord::new(0, 0, 0);
    let sink = CellCoord::new(1, 0, 0);
    let build = |pack: bool| {
        let config = world_config().with_climate(climate).with_snow(snow);
        let mut sim = WorldSim::new(config).expect("the melt fixture must be accepted");
        sim.hydrology
            .set(source, HydrologyCell::new(100_000, 1_000, CAPACITY, 0));
        sim.hydrology
            .set(sink, HydrologyCell::new(0, 0, CAPACITY, 0));
        if pack {
            sim.snow
                .set(SnowCell::new(source, 500_000, SNOW_DENSITY_Q16));
        }
        sim
    };

    let mut dry = build(false);
    let dry_report = tick(&mut dry, BUDGET);
    let dry_flow = routed_total(&dry_report);

    let mut packed = build(true);
    let report = tick(&mut packed, BUDGET);
    let flow = routed_total(&report);
    let section = snow_of(&report);

    // Measured: 24_000 mm of depth melts into 2_399 units of water, and the
    // routed share grows from 250 to 850 because the melt joins the routed
    // supply before the quarter rule truncates it.
    assert_eq!(section.melted_mm, 24_000);
    assert_eq!(section.melt_water, 2_399);
    assert_eq!(dry_flow, 250);
    assert_eq!(flow, 850);
    assert_eq!(
        packed.snow.depth_at(source),
        500_000 - 24_000,
        "the pack the tick leaves behind is the pre-tick depth minus the melt"
    );
    assert_eq!(
        packed
            .snow
            .get(source)
            .expect("the pack must exist")
            .water_equivalent(),
        apply_coefficient(476_000, SNOW_DENSITY_Q16)
    );
    // The cell capacity is far above the supply, so every melted unit reaches the
    // water field and the routed share is the only thing that moved.
    assert_eq!(
        u64::from(packed.hydrology.water_at(source)) + u64::from(packed.hydrology.water_at(sink)),
        u64::from(dry.hydrology.water_at(source)) + u64::from(dry.hydrology.water_at(sink)) + 2_399
    );
}

#[test]
fn snow_cover_reduces_erosion_multiplicatively() {
    // A 400-unit water column at 50 units of water per mass unit pays for eight
    // mass units of erosion, which is exactly the configured ceiling, so the
    // protection coefficient is the only term that can move the result.
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let source = CellCoord::new(0, 10, 0);
    let build = |snow: Option<(SnowConfig, u32)>| {
        let mut config = WorldSimConfig::new(None, 50, 8, frozen_ecology())
            .expect("documented simulation parameters")
            .with_climate(climate);
        if let Some((snow, _)) = snow {
            config = config.with_snow(snow);
        }
        let mut sim = WorldSim::new(config).expect("the erosion fixture must be accepted");
        sim.hydrology
            .set(source, HydrologyCell::new(0, 400, CAPACITY, 0));
        sim.hydrology.set(
            CellCoord::new(1, 10, 0),
            HydrologyCell::new(0, 0, CAPACITY, 0),
        );
        sim.voxels.set(
            source,
            VoxelCell::new(1, 100, 100).expect("documented voxel"),
        );
        if let Some((_, depth)) = snow {
            sim.snow.set(SnowCell::new(source, depth, SNOW_DENSITY_Q16));
        }
        sim
    };

    let mut bare = build(None);
    let bare_report = tick(&mut bare, BUDGET);
    assert_eq!(
        bare_report
            .delta
            .voxel_deltas
            .first()
            .map(|delta| delta.removed_mass),
        Some(8)
    );

    // A half-strength pack at the reference depth halves the removable mass, so
    // the erosion drops with it.
    let half = SnowConfig::default().with_gains(32_767, 32_767);
    let mut covered = build(Some((half, SNOW_PROTECTION_DEPTH)));
    let covered_report = tick(&mut covered, BUDGET);
    assert_eq!(
        covered_report
            .delta
            .voxel_deltas
            .first()
            .map(|delta| delta.removed_mass),
        Some(4),
        "a half-strength pack halves the eroded mass"
    );
    assert_eq!(snow_protection(SNOW_PROTECTION_DEPTH, 32_767), 32_768);

    // A full pack removes the whole removable mass.
    let full = SnowConfig::default().with_gains(65_535, 65_535);
    let mut sealed = build(Some((full, SNOW_PROTECTION_DEPTH)));
    let sealed_report = tick(&mut sealed, BUDGET);
    // A fully protected cell releases no mass at all, so the tick emits no voxel
    // record instead of a zero-mass one.
    assert!(sealed_report.delta.voxel_deltas.is_empty());
    assert_eq!(snow_protection(SNOW_PROTECTION_DEPTH, 65_535), 0);
    assert_eq!(snow_protection(0, 65_535), NEUTRAL_COEFFICIENT);
}

#[test]
fn frozen_snow_is_bit_identical_to_no_snow() {
    // Both worlds carry the same pack depth, but only one of them has a snow
    // layer configured. The frozen configuration neutralizes every coefficient
    // the layer feeds, so the tick must be bit-identical.
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let source = CellCoord::new(0, 10, 0);
    let build = |snow: Option<SnowConfig>| {
        let mut config = WorldSimConfig::new(None, 50, 8, frozen_ecology())
            .expect("documented simulation parameters")
            .with_climate(climate);
        if let Some(snow) = snow {
            config = config.with_snow(snow);
        }
        let mut sim = WorldSim::new(config).expect("the identity fixture must be accepted");
        sim.hydrology
            .set(source, HydrologyCell::new(0, 400, CAPACITY, 0));
        sim.hydrology.set(
            CellCoord::new(1, 10, 0),
            HydrologyCell::new(0, 0, CAPACITY, 0),
        );
        sim.voxels.set(
            source,
            VoxelCell::new(1, 100, 100).expect("documented voxel"),
        );
        sim.snow.set(SnowCell::new(
            source,
            SNOW_PROTECTION_DEPTH,
            SNOW_DENSITY_Q16,
        ));
        sim
    };

    let mut bare = build(None);
    let mut frozen = build(Some(SnowConfig::frozen()));
    let bare_report = tick(&mut bare, BUDGET);
    let frozen_report = tick(&mut frozen, BUDGET);
    assert_eq!(
        bare_report.delta, frozen_report.delta,
        "a frozen pack must leave the tick bit-identical"
    );
    assert_eq!(
        bare_report.budget.sediment_units,
        frozen_report.budget.sediment_units
    );
    assert_eq!(bare.hydrology, frozen.hydrology);
    assert_eq!(bare.voxels, frozen.voxels);
    assert_eq!(bare.ecology, frozen.ecology);
    assert_eq!(bare_report.delta.snow_deltas.len(), 0);
    assert_eq!(bare_report.delta.ice_deltas.len(), 0);
    assert_eq!(snow_of(&frozen_report).accumulated_mm, 0);
    assert_eq!(snow_of(&frozen_report).melted_mm, 0);
    assert_eq!(frozen.snow.depth_at(source), SNOW_PROTECTION_DEPTH);
}

#[test]
fn ice_freezes_and_thaws_with_the_season_keeping_total_water() {
    // The cell sits at 60_000 milli-degrees of latitude, so its mean is -10_666
    // and its seasonal swing is +-10_000, which makes the temperature run from
    // -20_666 at the winter solstice to -666 at the summer one. The configured
    // window freezes at -15_000 and thaws at -5_000.
    let climate = ClimateConfig::new(15_000, 60_000, 1_000, 0).expect("documented climate");
    let ice = IceConfig::new(-15_000, -5_000, 16_384, 32_768).expect("documented phase parameters");
    let config = world_config().with_climate(climate).with_ice(ice);
    let mut sim = WorldSim::new(config).expect("the phase fixture must be accepted");
    let coord = CellCoord::new(0, 0, 1);
    // The cell starts with ice only, so the first warm ticks have to thaw.
    sim.hydrology.set(
        coord,
        HydrologyCell::new(0, 0, CAPACITY, 0).with_ice(10_000),
    );

    let mut frozen_total = 0u64;
    let mut thawed_total = 0u64;
    for _ in 0..24 {
        let report = tick(&mut sim, BUDGET);
        let section = ice_of(&report);
        frozen_total = frozen_total.saturating_add(section.frozen);
        thawed_total = thawed_total.saturating_add(section.thawed);
        let cell = sim.hydrology.get(coord).expect("the cell must exist");
        assert_eq!(
            cell.total_water(),
            10_000,
            "the phase identity must hold on every tick"
        );
        assert_eq!(section.total_water(), 10_000);
        assert_eq!(cell.water + cell.ice, 10_000);
    }
    // Measured: the warm half thaws 17_507 units and the cold half freezes 8_091
    // units. The two differ because thawing runs on a half of the ice stock
    // while freezing runs on a quarter of the liquid stock, so a year of
    // alternating phases settles into a stock that is mostly liquid.
    assert_eq!(thawed_total, 17_507);
    assert_eq!(frozen_total, 8_091);
    assert_eq!(ice_coverage(5_000, 5_000), 32_767);
    assert_eq!(drain_coefficient(5_000, 0, 32_768), NEUTRAL_COEFFICIENT);
}

#[test]
fn ice_cover_slows_drainage_and_raises_deposition() {
    // The phase is configured but switched off, so the cells keep exactly the
    // ice they are seeded with and the coefficients are the only thing moving.
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let phase = IceConfig::disabled().with_gains(32_768, 32_768, 32_768);
    let source = CellCoord::new(0, 0, 0);
    let sink = CellCoord::new(1, 0, 0);
    let build = |ice: u32, settle: u16| {
        let config = world_config()
            .with_climate(climate)
            .with_coupling(transport(settle))
            .with_ice(phase);
        let mut sim = WorldSim::new(config).expect("the phase fixture must be accepted");
        sim.hydrology.set(
            source,
            HydrologyCell::new(100_000, 1_000, CAPACITY, 0).with_ice(ice),
        );
        sim.hydrology
            .set(sink, HydrologyCell::new(0, 0, CAPACITY, 0).with_ice(ice));
        sim
    };

    let mut open = build(0, 32_768);
    let open_report = tick(&mut open, BUDGET);
    let open_flow = routed_total(&open_report);
    let mut locked = build(1_000, 32_768);
    let locked_report = tick(&mut locked, BUDGET);
    let locked_flow = routed_total(&locked_report);
    assert_eq!(open_flow, 250);
    // Measured: a half-iced cell keeps 49_152 of 65_535 of its routed share, so
    // the 250-unit flow becomes 187, which is 74.8 percent of the open cell.
    assert_eq!(locked_flow, 187);
    assert_eq!(drain_coefficient(1_000, 1_000, 32_768), 49_152);
    // The deposition share of a half-iced receiving cell grows from one half to
    // 0.625, which is 1.25 times the open-surface rule.
    assert_eq!(settle_ratio_with_ice(32_768, 32_767, 32_768), 40_959);
    assert_eq!(settle_ratio_with_ice(32_768, 0, 32_768), 32_768);
}

/// Builds the fixture whose snow pack accumulates every tick.
fn accumulating_world() -> WorldSim {
    let climate = ClimateConfig::new(0, 0, 1_000, 0).expect("documented climate geometry");
    let snow = SnowConfig::new(30_000, 30_000, 120_000).expect("documented snow parameters");
    let config = world_config().with_climate(climate).with_snow(snow);
    let mut sim = WorldSim::new(config).expect("the cold fixture must be accepted");
    sim.hydrology.set(
        CellCoord::new(0, 0, 0),
        HydrologyCell::new(0, 0, CAPACITY, 0),
    );
    sim
}

/// Builds the fixture whose water phase changes every tick it can.
fn phase_world() -> WorldSim {
    let climate = ClimateConfig::new(15_000, 60_000, 1_000, 0).expect("documented climate");
    let ice = IceConfig::new(-15_000, -5_000, 16_384, 32_768).expect("documented phase");
    let config = world_config().with_climate(climate).with_ice(ice);
    let mut sim = WorldSim::new(config).expect("the phase fixture must be accepted");
    sim.hydrology.set(
        CellCoord::new(0, 0, 1),
        HydrologyCell::new(0, 0, CAPACITY, 0).with_ice(10_000),
    );
    sim
}

/// Asserts that a rejected tick left the whole world untouched.
fn assert_untouched(before: &WorldSim, after: &WorldSim) {
    assert_eq!(after.current_tick(), 0, "a rejected tick publishes nothing");
    assert_eq!(after.hydrology, before.hydrology);
    assert_eq!(after.voxels, before.voxels);
    assert_eq!(after.ecology, before.ecology);
    assert_eq!(after.snow, before.snow);
    assert_eq!(after.fragments, before.fragments);
}

#[test]
fn snow_budget_rejects_each_dimension_one_short() {
    // The first admitted tick reports exactly what the snow layer needs, so the
    // per-dimension check can be expressed as "one short is rejected".
    let mut reference = accumulating_world();
    let requirement = tick(&mut reference, BUDGET).budget.snow;
    assert_eq!(requirement.cells, 1);
    assert_eq!(requirement.work, 1);
    assert_eq!(requirement.entries, 1);

    let exact = TickBudget::new(64, 64, 16).with_snow_budget(CryosphereBudget::new(
        requirement.cells,
        requirement.work,
        requirement.entries,
    ));
    let mut admitted = accumulating_world();
    let report = tick(&mut admitted, exact);
    assert_eq!(report.budget.snow, requirement);

    for (budget, dimension) in [
        (
            CryosphereBudget::new(requirement.cells - 1, requirement.work, requirement.entries),
            CryosphereBudgetDimension::Cells,
        ),
        (
            CryosphereBudget::new(requirement.cells, requirement.work - 1, requirement.entries),
            CryosphereBudgetDimension::Work,
        ),
        (
            CryosphereBudget::new(requirement.cells, requirement.work, requirement.entries - 1),
            CryosphereBudgetDimension::Entries,
        ),
    ] {
        let mut sim = accumulating_world();
        let before = sim.clone();
        let result = sim.step(TickBudget::new(64, 64, 16).with_snow_budget(budget));
        assert_eq!(
            result.err(),
            Some(SimulationError::SnowBudgetExceeded {
                dimension,
                required: match dimension {
                    CryosphereBudgetDimension::Cells => requirement.cells,
                    CryosphereBudgetDimension::Work => requirement.work,
                    CryosphereBudgetDimension::Entries => requirement.entries,
                },
                limit: match dimension {
                    CryosphereBudgetDimension::Cells => requirement.cells - 1,
                    CryosphereBudgetDimension::Work => requirement.work - 1,
                    CryosphereBudgetDimension::Entries => requirement.entries - 1,
                },
            })
        );
        assert_untouched(&before, &sim);
    }
}

#[test]
fn ice_budget_rejects_each_dimension_one_short() {
    let mut reference = phase_world();
    let requirement = tick(&mut reference, BUDGET).budget.ice;
    assert_eq!(requirement.cells, 1);
    assert_eq!(requirement.work, 1);
    assert_eq!(requirement.entries, 1);

    let exact = TickBudget::new(64, 64, 16).with_ice_budget(CryosphereBudget::new(
        requirement.cells,
        requirement.work,
        requirement.entries,
    ));
    let mut admitted = phase_world();
    let report = tick(&mut admitted, exact);
    assert_eq!(report.budget.ice, requirement);

    for (budget, dimension) in [
        (
            CryosphereBudget::new(requirement.cells - 1, requirement.work, requirement.entries),
            CryosphereBudgetDimension::Cells,
        ),
        (
            CryosphereBudget::new(requirement.cells, requirement.work - 1, requirement.entries),
            CryosphereBudgetDimension::Work,
        ),
        (
            CryosphereBudget::new(requirement.cells, requirement.work, requirement.entries - 1),
            CryosphereBudgetDimension::Entries,
        ),
    ] {
        let mut sim = phase_world();
        let before = sim.clone();
        let result = sim.step(TickBudget::new(64, 64, 16).with_ice_budget(budget));
        match result {
            Err(SimulationError::IceBudgetExceeded {
                dimension: reported,
                ..
            }) => assert_eq!(reported, dimension),
            other => panic!("the ice budget must reject {dimension:?}, got {other:?}"),
        }
        assert_untouched(&before, &sim);
    }
}

#[test]
fn two_runs_of_the_same_cryosphere_schedule_are_bit_identical() {
    let mut first = accumulating_world();
    let mut second = accumulating_world();
    let mut ice_first = phase_world();
    let mut ice_second = phase_world();
    for _ in 0..12 {
        let left = tick(&mut first, BUDGET);
        let right = tick(&mut second, BUDGET);
        assert_eq!(left.delta, right.delta, "snow deltas must replay exactly");
        assert_eq!(left.snow, right.snow);
        assert_eq!(left.ice, right.ice);
        let ice_left = tick(&mut ice_first, BUDGET);
        let ice_right = tick(&mut ice_second, BUDGET);
        assert_eq!(ice_left.delta, ice_right.delta, "ice deltas must replay");
        assert_eq!(ice_left.ice, ice_right.ice);
    }
    assert_eq!(first, second, "two identical runs must end identical");
    assert_eq!(ice_first, ice_second);
}
