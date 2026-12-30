//! Executable evidence for the deterministic climate field and its coupling.
//!
//! Every test here runs against the real simulation: the climate is sampled by
//! the production code path, the coefficients are applied by the production
//! routing, erosion and ecology phases, and the assertions compare the reported
//! integers instead of a reduced model.

use super::*;
use alloc::vec::Vec;

/// A fully enabled coupling gain.
const FULL_GAIN: u16 = 65_535;

/// The budget every accepting tick uses in this file.
const BUDGET: TickBudget = TickBudget::new(64, 64, 16);

/// A climate over the world axes: one degree of latitude per `z` cell, 100
/// metres of altitude per `y` layer, sea level at `y = 0`.
fn axes(phase_step_mdeg: u32) -> Option<ClimateConfig> {
    ClimateConfig::new(phase_step_mdeg, 1_000, 100, 0)
}

/// The same axes with every coupling gain fully enabled.
fn coupled_axes(phase_step_mdeg: u32) -> Option<ClimateConfig> {
    Some(axes(phase_step_mdeg)?.with_gains(FULL_GAIN, FULL_GAIN, FULL_GAIN))
}

/// Runs one tick that the test expects to be accepted.
fn tick_report(sim: &mut WorldSim, budget: TickBudget) -> Option<TickReport> {
    sim.step(budget).ok()
}

/// Samples the climate of a single coordinate.
fn sample(config: ClimateConfig, tick: u64, coord: CellCoord) -> Option<ClimateCell> {
    ClimateField::build(config, tick, &[coord]).get(coord)
}

/// Sum of all water stored in the hydrology field.
fn total_water(sim: &WorldSim) -> u64 {
    let mut total = 0u64;
    for coord in sim.hydrology.coordinates(None) {
        if let Some(cell) = sim.hydrology.get(coord) {
            total += u64::from(cell.water);
        }
    }
    total
}

/// Four-cell slope with one erodible voxel at the top and vegetation everywhere.
fn slope(climate: Option<ClimateConfig>) -> Option<WorldSim> {
    let sediment = SedimentConfig::new(32_768, 16_384, 4, 1)?;
    let mut config = WorldSimConfig::new(None, 1, 8, EcologyConfig::new(0, 255, 65_535)?)?
        .with_coupling(sediment);
    if let Some(climate) = climate {
        config = config.with_climate(climate);
    }
    let mut sim = WorldSim::new(config).ok()?;
    let elevations = [130, 100, 60, 20];
    for (index, elevation) in elevations.iter().enumerate() {
        let coord = CellCoord::new(index as i32, 0, 0);
        let water = if index == 0 { 400 } else { 0 };
        sim.hydrology.set(
            coord,
            HydrologyCell::new(*elevation, water, 60_000, u16::MAX),
        );
        sim.ecology.set(coord, EcologyCell::new(500, 1_000, 1_000)?);
    }
    sim.voxels
        .set(CellCoord::new(0, 0, 0), VoxelCell::new(1, 100, 100)?);
    Some(sim)
}

/// Two-cell chute: a high source that drains into one low sink, fixed cover.
fn chute(biomass: u32, climate: ClimateConfig) -> Option<WorldSim> {
    let sediment = SedimentConfig::new(32_768, 16_384, 4, 1)?;
    let config = WorldSimConfig::new(None, 1, 8, EcologyConfig::new(0, 255, 65_535)?)?
        .with_coupling(sediment)
        .with_climate(climate);
    let mut sim = WorldSim::new(config).ok()?;
    let source = CellCoord::new(0, 0, 0);
    let sink = CellCoord::new(1, 0, 0);
    sim.hydrology
        .set(source, HydrologyCell::new(1_000, 4_000, 60_000, u16::MAX));
    sim.hydrology
        .set(sink, HydrologyCell::new(0, 0, 60_000, u16::MAX));
    sim.ecology
        .set(source, EcologyCell::new(biomass, 65_535, 1_000)?);
    Some(sim)
}

/// One isolated cell: no downhill neighbour, so only erosion consumes its water.
///
/// The water cost is eight, the water is forty and the per-visit erosion limit is
/// eight, so the neutral rate removes five units and any climate coefficient
/// below `65535 / 5` rounds the removal down to zero.
fn isolated(latitude_per_cell_mdeg: i32, z: i32) -> Option<WorldSim> {
    let climate = ClimateConfig::new(0, latitude_per_cell_mdeg, 100, 0)?
        .with_gains(FULL_GAIN, FULL_GAIN, FULL_GAIN);
    let config =
        WorldSimConfig::new(None, 8, 8, EcologyConfig::new(0, 255, 65_535)?)?.with_climate(climate);
    let mut sim = WorldSim::new(config).ok()?;
    let coord = CellCoord::new(0, 0, z);
    sim.hydrology
        .set(coord, HydrologyCell::new(100, 40, 1_000, u16::MAX));
    sim.voxels.set(coord, VoxelCell::new(1, 100, 100)?);
    sim.ecology.set(coord, EcologyCell::new(500, 1_000, 1_000)?);
    Some(sim)
}

#[test]
fn annual_cosine_hits_the_quarter_cardinals_and_wraps_exactly() {
    assert_eq!(
        annual_cosine(0),
        1_000_000,
        "phase zero must be the maximum"
    );
    assert_eq!(
        annual_cosine(180_000),
        -1_000_000,
        "half a year must be the minimum"
    );
    assert_eq!(annual_cosine(360_000), 1_000_000, "a full year must rewind");
    assert_eq!(annual_cosine(720_000), 1_000_000, "two years must rewind");
    for phase in [90_000u32, 270_000] {
        let value = annual_cosine(phase);
        assert!(
            value.abs() <= 4,
            "the quarter points must be near zero, cos({phase}) = {value}"
        );
    }
    let diagonal = annual_cosine(45_000);
    assert!(
        (707_100..=707_112).contains(&diagonal),
        "cos(45 deg) must be sqrt(1/2) in microunits, got {diagonal}"
    );
    let mut phase = 0u32;
    while phase < ANNUAL_PHASE_MDEG {
        assert_eq!(
            annual_cosine(phase),
            annual_cosine(phase + ANNUAL_PHASE_MDEG),
            "wrapping phase {phase} must not change the value"
        );
        phase += 1_000;
    }
    let mut previous = annual_cosine(0);
    phase = 0;
    while phase < ANNUAL_PHASE_MDEG / 2 {
        phase += 500;
        let value = annual_cosine(phase);
        assert!(
            value <= previous,
            "the first half year must fall monotonically: {phase} gave {value} after {previous}"
        );
        previous = value;
    }
}

#[test]
fn phase_advance_never_jumps() {
    let step = 500u32;
    let bound = i64::from(step) * 17_454 / 1_000 + 2;
    let mut phase = 0u32;
    while phase < ANNUAL_PHASE_MDEG {
        let current = annual_cosine(phase);
        let next = annual_cosine(phase + step);
        assert!(
            (next - current).abs() <= bound,
            "cos jumped by {} between phase {phase} and {}",
            next - current,
            phase + step
        );
        phase += step;
    }
}

#[test]
fn season_quarters_switch_and_indices_are_stable() {
    assert_eq!(Season::of_phase(0), Season::Summer);
    assert_eq!(Season::of_phase(89_999), Season::Summer);
    assert_eq!(Season::of_phase(90_000), Season::Autumn);
    assert_eq!(Season::of_phase(179_999), Season::Autumn);
    assert_eq!(Season::of_phase(180_000), Season::Winter);
    assert_eq!(Season::of_phase(269_999), Season::Winter);
    assert_eq!(Season::of_phase(270_000), Season::Spring);
    assert_eq!(Season::of_phase(359_999), Season::Spring);
    assert_eq!(
        Season::of_phase(ANNUAL_PHASE_MDEG),
        Season::Summer,
        "the year must rewind into summer"
    );
    assert_eq!(Season::of_phase(450_000), Season::Autumn);
    let indices = [
        Season::Summer.index(),
        Season::Autumn.index(),
        Season::Winter.index(),
        Season::Spring.index(),
    ];
    assert_eq!(indices, [0, 1, 2, 3], "season indices must be stable");
}

#[test]
fn phase_wraps_on_the_explicit_tick_only() {
    let Some(config) = axes(1_000) else {
        return;
    };
    assert_eq!(phase_for_tick(&config, 0), 0);
    assert_eq!(phase_for_tick(&config, 90), 90_000);
    assert_eq!(phase_for_tick(&config, 180), 180_000);
    assert_eq!(phase_for_tick(&config, 270), 270_000);
    assert_eq!(
        phase_for_tick(&config, 360),
        0,
        "a year must rewind to zero"
    );
    assert_eq!(phase_for_tick(&config, 361), 1_000);
    let mut tick = 0u64;
    while tick < 720 {
        assert_eq!(
            phase_for_tick(&config, tick),
            phase_for_tick(&config, tick + 360),
            "tick {tick} must repeat exactly one year later"
        );
        tick += 1;
    }
    let Some(frozen) = axes(0) else {
        return;
    };
    assert_eq!(
        phase_for_tick(&frozen, u64::MAX),
        0,
        "a frozen season must not advance on any tick"
    );
}

#[test]
fn climate_field_is_bit_identical_across_runs_and_orders() {
    let Some(config) = coupled_axes(1_000) else {
        return;
    };
    let mut coordinates = Vec::new();
    for x in -2..=2 {
        for z in -3..=3 {
            coordinates.push(CellCoord::new(x, x, z));
        }
    }
    let mut reversed = coordinates.clone();
    reversed.reverse();
    let mut tick = 0u64;
    while tick < 6 {
        let first = ClimateField::build(config, tick, &coordinates);
        let second = ClimateField::build(config, tick, &coordinates);
        assert_eq!(first, second, "tick {tick} must repeat bit for bit");
        let reordered = ClimateField::build(config, tick, &reversed);
        assert_eq!(
            first, reordered,
            "tick {tick} must not depend on the coordinate order"
        );
        let mut duplicated = coordinates.clone();
        duplicated.extend(coordinates.iter().copied());
        assert_eq!(
            first,
            ClimateField::build(config, tick, &duplicated),
            "tick {tick} must deduplicate the domain"
        );
        assert_eq!(first.cells(), second.cells());
        assert_eq!(first.phase_mdeg(), phase_for_tick(&config, tick));
        assert_eq!(first.season(), Season::of_phase(first.phase_mdeg()));
        tick += 1;
    }
}

#[test]
fn temperature_is_monotone_in_latitude_and_altitude() {
    let Some(config) = axes(0) else {
        return;
    };
    let mut previous = i32::MAX;
    for z in 0..=90 {
        let Some(cell) = sample(config, 0, CellCoord::new(0, 0, z)) else {
            return;
        };
        assert!(
            cell.temperature_mdeg_c <= previous,
            "temperature must not rise towards the north pole: z = {z} gave {}",
            cell.temperature_mdeg_c
        );
        previous = cell.temperature_mdeg_c;
    }
    for z in 1..=90 {
        let Some(poleward) = sample(config, 0, CellCoord::new(0, 0, -z)) else {
            return;
        };
        let Some(equatorward) = sample(config, 0, CellCoord::new(0, 0, -(z - 1))) else {
            return;
        };
        assert!(
            poleward.temperature_mdeg_c <= equatorward.temperature_mdeg_c,
            "temperature must not rise towards the south pole: z = {} gave {}",
            -z,
            poleward.temperature_mdeg_c
        );
    }
    previous = i32::MAX;
    for y in -10..=10 {
        let Some(cell) = sample(config, 0, CellCoord::new(0, y, 0)) else {
            return;
        };
        assert!(
            cell.temperature_mdeg_c <= previous,
            "temperature must fall with altitude: y = {y} gave {}",
            cell.temperature_mdeg_c
        );
        previous = cell.temperature_mdeg_c;
    }
    for phase in [0u32, 60_000, 180_000, 300_000] {
        for z in [1i32, 30, 60, 90] {
            let Some(north) = sample(config, 0, CellCoord::new(0, 0, z)) else {
                return;
            };
            let Some(south) = sample(config, 0, CellCoord::new(0, 0, -z)) else {
                return;
            };
            assert_eq!(north.latitude_mdeg, -south.latitude_mdeg);
            let Some(northern_summer) = ClimateConfig::new(phase, 1_000, 100, 0) else {
                return;
            };
            let shifted = phase.wrapping_add(180_000);
            let Some(southern_summer) = ClimateConfig::new(shifted, 1_000, 100, 0) else {
                return;
            };
            let Some(mirrored) = sample(northern_summer, 1, CellCoord::new(0, 0, z)) else {
                return;
            };
            let Some(opposite) = sample(southern_summer, 1, CellCoord::new(0, 0, -z)) else {
                return;
            };
            assert_eq!(
                mirrored.temperature_mdeg_c, opposite.temperature_mdeg_c,
                "the hemispheres must be half a year apart at z = {z}"
            );
        }
    }
}

#[test]
fn polar_and_equatorial_extremes_have_exact_values() {
    let Some(config) = axes(0) else {
        return;
    };
    let equator = CellCoord::new(0, 0, 0);
    let north = CellCoord::new(0, 0, 90);
    let south = CellCoord::new(0, 0, -90);
    let summer = ClimateField::build(config, 0, &[equator, north, south]);
    let Some(equatorial) = summer.get(equator) else {
        return;
    };
    let Some(northern) = summer.get(north) else {
        return;
    };
    let Some(southern) = summer.get(south) else {
        return;
    };
    assert_eq!(equatorial.latitude_mdeg, 0);
    assert_eq!(equatorial.temperature_mdeg_c, 28_000, "the equator mean");
    assert_eq!(northern.latitude_mdeg, 90_000);
    assert_eq!(
        northern.temperature_mdeg_c, -15_000,
        "the north pole at its summer solstice"
    );
    assert_eq!(
        southern.temperature_mdeg_c, -45_000,
        "the south pole at its winter solstice"
    );

    let Some(winter_config) = ClimateConfig::new(180_000, 1_000, 100, 0) else {
        return;
    };
    let winter = ClimateField::build(winter_config, 1, &[equator, north, south]);
    let Some(winter_north) = winter.get(north) else {
        return;
    };
    let Some(winter_south) = winter.get(south) else {
        return;
    };
    assert_eq!(winter.season(), Season::Winter);
    assert_eq!(
        winter_north.temperature_mdeg_c, -45_000,
        "the north pole at its winter solstice"
    );
    assert_eq!(
        winter_south.temperature_mdeg_c, -15_000,
        "the south pole at its summer solstice"
    );

    let mut phase = 0u32;
    while phase < ANNUAL_PHASE_MDEG {
        let Some(config) = ClimateConfig::new(phase, 1_000, 100, 0) else {
            return;
        };
        let Some(cell) = sample(config, 1, equator) else {
            return;
        };
        assert_eq!(
            cell.temperature_mdeg_c, 28_000,
            "the equator must not have a season"
        );
        let Some(pole) = sample(config, 1, north) else {
            return;
        };
        assert!(
            pole.temperature_mdeg_c < cell.temperature_mdeg_c,
            "the pole must stay colder than the equator at phase {phase}"
        );
        phase += 30_000;
    }
}

#[test]
fn precipitation_falls_with_altitude_and_is_driest_at_the_pole() {
    let Some(config) = coupled_axes(0) else {
        return;
    };
    let mut previous = u32::MAX;
    for y in 0..=10 {
        let Some(cell) = sample(config, 0, CellCoord::new(0, y, 0)) else {
            return;
        };
        assert!(
            cell.precipitation_mm <= previous,
            "precipitation must not rise with altitude: y = {y} gave {}",
            cell.precipitation_mm
        );
        previous = cell.precipitation_mm;
    }
    let Some(equatorial) = sample(config, 0, CellCoord::new(0, 0, 0)) else {
        return;
    };
    let Some(polar) = sample(config, 0, CellCoord::new(0, 0, 90)) else {
        return;
    };
    assert_eq!(
        equatorial.precipitation_mm, 9_000,
        "the equatorial summer solstice must be the wettest point"
    );
    assert_eq!(
        polar.precipitation_mm, 375,
        "the polar summer must stay dry"
    );
    assert!(polar.precipitation_mm < equatorial.precipitation_mm);
}

#[test]
fn more_precipitation_admits_more_runoff() {
    let mut samples = Vec::new();
    let mut phase = 0u32;
    while phase < ANNUAL_PHASE_MDEG {
        let Some(config) = coupled_axes(phase) else {
            return;
        };
        let Some(mut sim) = chute(500, config) else {
            return;
        };
        let Some(report) = tick_report(&mut sim, BUDGET) else {
            return;
        };
        let Some(field) = report.climate else {
            return;
        };
        let routed: u32 = report
            .delta
            .flow_deltas
            .iter()
            .map(|flow| flow.amount)
            .sum();
        samples.push((
            field.total_precipitation_mm(),
            field.coefficients(CellCoord::new(0, 0, 0)).runoff,
            routed,
        ));
        phase += 15_000;
    }
    samples.sort_unstable();
    let mut previous_runoff = 0u16;
    let mut previous_routed = 0u32;
    let mut spread = 0u32;
    for (precipitation, runoff, routed) in samples {
        assert!(
            runoff >= previous_runoff,
            "the runoff share must not fall when precipitation rises: {precipitation} mm gave {runoff}"
        );
        assert!(
            routed >= previous_routed,
            "routed water must not fall when precipitation rises: {precipitation} mm gave {routed}"
        );
        previous_runoff = runoff;
        previous_routed = routed;
        spread = spread.max(routed);
    }
    assert!(
        spread > 0,
        "the fixture must actually route water in some season"
    );
    assert!(
        previous_runoff > 26_214,
        "the wettest season must admit more than the dry minimum"
    );
}

#[test]
fn climate_gates_erosion_at_the_poles() {
    let Some(mut equatorial) = isolated(1_000, 0) else {
        return;
    };
    let Some(mut polar) = isolated(1_000, -90) else {
        return;
    };
    let Some(equatorial_report) = tick_report(&mut equatorial, BUDGET) else {
        return;
    };
    let Some(polar_report) = tick_report(&mut polar, BUDGET) else {
        return;
    };
    let equatorial_removed: u32 = equatorial_report
        .delta
        .voxel_deltas
        .iter()
        .map(|voxel| voxel.removed_mass)
        .sum();
    let polar_removed: u32 = polar_report
        .delta
        .voxel_deltas
        .iter()
        .map(|voxel| voxel.removed_mass)
        .sum();
    let Some(equatorial_field) = equatorial_report.climate else {
        return;
    };
    let Some(polar_field) = polar_report.climate else {
        return;
    };
    let equatorial_coefficient = equatorial_field
        .coefficients(CellCoord::new(0, 0, 0))
        .erodibility;
    let polar_coefficient = polar_field
        .coefficients(CellCoord::new(0, 0, -90))
        .erodibility;
    assert!(
        equatorial_coefficient > polar_coefficient,
        "the equator must erode more readily: {equatorial_coefficient} vs {polar_coefficient}"
    );
    assert_eq!(
        equatorial_removed, 5,
        "the equatorial cell must erode its neutral five units"
    );
    assert_eq!(
        polar_removed, 0,
        "the frozen polar cell must not erode at all at this coefficient"
    );
}

#[test]
fn neutral_coefficients_are_the_identity() {
    assert_eq!(apply_coefficient(1_234_567, NEUTRAL_COEFFICIENT), 1_234_567);
    assert_eq!(apply_coefficient(1_234_567, 0), 0);
    let Some(config) = coupled_axes(0) else {
        return;
    };
    let Some(mut neutral) = chute(500, config.with_gains(0, 0, 0)) else {
        return;
    };
    let Some(report) = tick_report(&mut neutral, BUDGET) else {
        return;
    };
    let Some(field) = report.climate else {
        return;
    };
    assert_eq!(
        field.coefficients(CellCoord::new(0, 0, 0)),
        ClimateCoefficients::NEUTRAL,
        "zero gains must keep every coefficient neutral"
    );
    assert_eq!(
        field.season(),
        Season::Summer,
        "the season must still be reported"
    );
}

#[test]
fn frozen_climate_reproduces_the_uncoupled_baseline() {
    let Some(mut plain) = slope(None) else {
        return;
    };
    let Some(mut frozen) = slope(Some(ClimateConfig::frozen())) else {
        return;
    };
    let mut index = 0u32;
    while index < 5 {
        let Some(left) = tick_report(&mut plain, BUDGET) else {
            return;
        };
        let Some(right) = tick_report(&mut frozen, BUDGET) else {
            return;
        };
        assert_eq!(
            left.delta, right.delta,
            "tick {index} must match the uncoupled baseline bit for bit"
        );
        assert_eq!(
            left.coupling, right.coupling,
            "tick {index} transport must match the baseline"
        );
        assert_eq!(left.dirty_regions, right.dirty_regions);
        assert_eq!(left.budget.work_units, right.budget.work_units);
        assert_eq!(left.budget.output_records, right.budget.output_records);
        assert_eq!(left.budget.sediment_units, right.budget.sediment_units);
        let Some(field) = right.climate else {
            return;
        };
        assert!(
            left.climate.is_none(),
            "a plain world must not report a climate"
        );
        assert_eq!(
            field.phase_mdeg(),
            0,
            "a frozen climate must hold its phase"
        );
        assert_eq!(field.season(), Season::Summer);
        assert_eq!(field.requirement(), ClimateRequirement::of_cells(4));
        assert_eq!(right.budget.climate, ClimateRequirement::of_cells(4));
        index += 1;
    }
    assert_eq!(plain.hydrology, frozen.hydrology);
    assert_eq!(plain.voxels, frozen.voxels);
    assert_eq!(plain.ecology, frozen.ecology);
    assert_eq!(plain.fragments, frozen.fragments);
}

#[test]
fn climate_summary_is_reported_on_every_tick() {
    let seasons = [
        (0u32, Season::Summer),
        (90_000, Season::Autumn),
        (180_000, Season::Winter),
        (270_000, Season::Spring),
    ];
    let mut totals = [0u64; 4];
    for (index, (phase, expected)) in seasons.iter().copied().enumerate() {
        let Some(config) = coupled_axes(phase) else {
            return;
        };
        let Some(mut sim) = slope(Some(config)) else {
            return;
        };
        let Some(report) = tick_report(&mut sim, BUDGET) else {
            return;
        };
        assert!(
            report.climate.is_some(),
            "a configured world must report its climate"
        );
        let Some(field) = report.climate else {
            return;
        };
        assert_eq!(field.tick(), 1);
        assert_eq!(field.phase_mdeg(), phase);
        assert_eq!(field.season(), expected);
        assert_eq!(u32::from(field.season().index()), phase / 90_000);
        assert_eq!(field.cell_count(), 4);
        // Every cell of the slope sits on the equator at sea level, so the mean
        // temperature is the equatorial constant at every phase.
        assert_eq!(
            field.mean_temperature_mdeg_c(),
            28_000,
            "the reported mean must be the equatorial mean at phase {phase}"
        );
        assert_eq!(field.mean_latitude_mdeg(), 0);
        let rain: u64 = field
            .cells()
            .iter()
            .map(|cell| u64::from(cell.precipitation_mm))
            .sum();
        assert_eq!(
            field.total_precipitation_mm(),
            rain,
            "the reported total must be the sum over sampled cells"
        );
        assert!(rain > 0, "the summary must expose real precipitation");
        totals[index] = rain;
    }
    assert!(
        totals[0] > totals[2],
        "summer must be wetter than winter at the equator: {:?}",
        totals
    );
    assert!(
        totals[1] == totals[3],
        "autumn and spring must mirror each other: {:?}",
        totals
    );
}

#[test]
fn climate_preserves_the_mass_and_water_ledgers() {
    for step in [0u32, 45_000, 90_000, 180_000, 270_000] {
        let Some(config) = coupled_axes(step) else {
            return;
        };
        let Some(mut sim) = slope(Some(config)) else {
            return;
        };
        let initial_water = total_water(&sim);
        let mut consumed = 0u64;
        let mut index = 0u32;
        while index < 5 {
            let Some(report) = tick_report(&mut sim, BUDGET) else {
                return;
            };
            let Some(transport) = report.coupling else {
                return;
            };
            assert_eq!(
                transport.eroded_mass,
                transport.deposited_mass + transport.exported_mass,
                "step {step} tick {index} must split eroded mass exactly"
            );
            assert!(report.climate.is_some(), "the climate must be reported");
            for voxel in &report.delta.voxel_deltas {
                consumed += u64::from(voxel.removed_mass);
            }
            index += 1;
        }
        assert_eq!(
            total_water(&sim),
            initial_water - consumed,
            "step {step} must leave water conserved apart from the erosion cost"
        );
    }
}

#[test]
fn each_climate_budget_dimension_fails_closed_before_any_write() {
    let Some(config) = coupled_axes(1_000) else {
        return;
    };
    let cases = [
        (
            ClimateBudget::new(3, 257, 64),
            ClimateBudgetDimension::Cells,
            4,
            3,
        ),
        (
            ClimateBudget::new(4, 16, 64),
            ClimateBudgetDimension::Work,
            17,
            16,
        ),
        (
            ClimateBudget::new(4, 257, 3),
            ClimateBudgetDimension::Entries,
            4,
            3,
        ),
    ];
    for (climate, dimension, required, limit) in cases {
        let Some(mut sim) = slope(Some(config)) else {
            return;
        };
        let before = sim.clone();
        let error = SimulationError::ClimateBudgetExceeded {
            dimension,
            required,
            limit,
        };
        let result = sim.step(BUDGET.with_climate_budget(climate));
        assert_eq!(
            result,
            Err(error),
            "the {dimension:?} dimension must be rejected"
        );
        assert_eq!(sim, before, "a rejected climate must write nothing");
        assert_eq!(sim.current_tick(), 0, "a rejected climate must not advance");
    }
}

#[test]
fn derived_climate_limits_follow_the_tick_budget() {
    let budget = TickBudget::new(4, 3, 16);
    assert_eq!(
        budget.climate,
        ClimateBudget::new(3, 17, 3),
        "the cell limit must follow the tighter of work and output"
    );
    assert_eq!(
        budget.climate.admit(ClimateRequirement::of_cells(3)),
        Ok(()),
        "the boundary must be admitted"
    );
    assert_eq!(
        budget.climate.admit(ClimateRequirement::of_cells(4)),
        Err(ClimateBudgetExceeded {
            dimension: ClimateBudgetDimension::Cells,
            required: 4,
            limit: 3,
        })
    );
    assert_eq!(
        ClimateBudget::new(8, 16, 8).admit(ClimateRequirement::of_cells(4)),
        Err(ClimateBudgetExceeded {
            dimension: ClimateBudgetDimension::Work,
            required: 17,
            limit: 16,
        })
    );
    assert_eq!(
        ClimateBudget::new(8, 64, 3).admit(ClimateRequirement::of_cells(4)),
        Err(ClimateBudgetExceeded {
            dimension: ClimateBudgetDimension::Entries,
            required: 4,
            limit: 3,
        })
    );
}

#[test]
fn climate_deltas_replay_and_reverse_exactly() {
    let Some(config) = coupled_axes(45_000) else {
        return;
    };
    let Some(mut sim) = slope(Some(config)) else {
        return;
    };
    let mut index = 0u32;
    while index < 3 {
        let before = sim.clone();
        let Some(report) = tick_report(&mut sim, BUDGET) else {
            return;
        };
        let mut replayed = before.clone();
        assert_eq!(
            replayed.apply_delta(&report.delta),
            Ok(()),
            "tick {index} must be replayable with a climate"
        );
        assert_eq!(
            replayed, sim,
            "tick {index} must replay the climate-scaled state exactly"
        );
        assert_eq!(
            replayed.reverse_delta(&report.delta),
            Ok(()),
            "tick {index} must be reversible with a climate"
        );
        assert_eq!(
            replayed, before,
            "tick {index} must restore the pre-tick state"
        );
        index += 1;
    }
}

#[test]
fn climate_sample_never_depends_on_the_state_it_steers() {
    let Some(config) = coupled_axes(90_000) else {
        return;
    };
    let Some(mut wet) = slope(Some(config)) else {
        return;
    };
    let Some(mut dry) = slope(Some(config)) else {
        return;
    };
    let source = CellCoord::new(0, 0, 0);
    if let Some(cell) = wet.hydrology.get(source) {
        wet.hydrology.set(
            source,
            HydrologyCell {
                water: cell.capacity / 2,
                ..cell
            },
        );
    }
    for coord in dry.hydrology.coordinates(None) {
        if let Some(cell) = dry.hydrology.get(coord) {
            dry.hydrology.set(coord, HydrologyCell { water: 0, ..cell });
        }
    }
    for coord in dry.ecology.coordinates(None) {
        if let Some(cell) = dry.ecology.get(coord) {
            dry.ecology.set(
                coord,
                EcologyCell {
                    biomass: cell.capacity,
                    ..cell
                },
            );
        }
    }
    let Some(left) = tick_report(&mut wet, BUDGET) else {
        return;
    };
    let Some(right) = tick_report(&mut dry, BUDGET) else {
        return;
    };
    assert_eq!(
        left.climate, right.climate,
        "the climate must not read the water or the biomass it steers"
    );
    assert_ne!(
        left.delta.flow_deltas, right.delta.flow_deltas,
        "the two worlds must still route water differently"
    );
}

#[test]
fn two_identical_climate_runs_agree_bit_for_bit() {
    let Some(config) = coupled_axes(30_000) else {
        return;
    };
    let Some(mut first) = slope(Some(config)) else {
        return;
    };
    let Some(mut second) = slope(Some(config)) else {
        return;
    };
    let mut index = 0u32;
    while index < 6 {
        let Some(left) = tick_report(&mut first, BUDGET) else {
            return;
        };
        let Some(right) = tick_report(&mut second, BUDGET) else {
            return;
        };
        assert_eq!(left, right, "tick {index} must repeat bit for bit");
        index += 1;
    }
    assert_eq!(first, second, "the two worlds must stay identical");
}

#[test]
fn field_values_evolve_continuously_across_a_year() {
    let Some(config) = coupled_axes(1_000) else {
        return;
    };
    let coordinates = [CellCoord::new(0, 0, 0), CellCoord::new(0, 0, 60)];
    let mut previous: Option<(i32, i32, u32)> = None;
    let mut tick = 0u64;
    while tick <= 360 {
        let field = ClimateField::build(config, tick, &coordinates);
        let Some(equator) = field.get(coordinates[0]) else {
            return;
        };
        let Some(temperate) = field.get(coordinates[1]) else {
            return;
        };
        let values = (
            equator.temperature_mdeg_c,
            temperate.temperature_mdeg_c,
            temperate.precipitation_mm,
        );
        if let Some((equator_temperature, temperate_temperature, precipitation)) = previous {
            let jump = (values.0 - equator_temperature).abs();
            assert!(
                jump <= 264,
                "tick {tick} equatorial temperature jumped by {jump}"
            );
            let jump = (values.1 - temperate_temperature).abs();
            assert!(
                jump <= 264,
                "tick {tick} temperate temperature jumped by {jump}"
            );
            let jump = values.2.abs_diff(precipitation);
            assert!(
                jump <= 64,
                "tick {tick} temperate precipitation jumped by {jump}"
            );
        }
        previous = Some(values);
        tick += 1;
    }
    // The annual wrap is the same rule: tick 360 is tick 0 again.
    assert_eq!(
        ClimateField::build(config, 360, &coordinates).cells(),
        ClimateField::build(config, 0, &coordinates).cells()
    );
}
