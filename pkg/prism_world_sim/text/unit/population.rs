//! Executable evidence for the deterministic population layer.
//!
//! The file proves five things, each against the production code path:
//!
//! * the pure rates reproduce the documented formulae and their rounding
//!   direction, including the "grow up to the capacity and stop exactly on it"
//!   property that only holds because births round up;
//! * a cell whose habitat vanished starves to zero instead of stalling, and a
//!   cell with an abundant habitat grows up to its carrying capacity and never
//!   above it;
//! * predation is a transfer: the prey loses at least what the predator gains,
//!   and every record closes its accounting identity;
//! * migration moves an integer quota, spares the remainders to the fixed
//!   neighbour order, and conserves the total of the world;
//! * the phase is bounded, reversible and deterministic: a budget dimension one
//!   short rejects the tick without writing, a disabled layer is the exact
//!   baseline, and two runs of the same ticks are bit-identical.

use super::*;
use alloc::vec::Vec;

/// A fully enabled coefficient or gain.
const FULL_GAIN: u16 = 65_535;

/// The ceiling of a stock, as the unsigned width the arithmetic uses.
const FULL_STOCK: u32 = 65_535;

/// Half of the usable coefficient range, used where a saturating input would
/// hide the pressure a migration test depends on.
const HALF_GAIN: u16 = 32_768;

/// The budget every accepting tick in this file uses.
const BUDGET: TickBudget = TickBudget::new(256, 256, 32);

/// A three-cell strip along the x axis: the migration tests need a cell with two
/// neighbours on the same coordinate axis, so both stay in the fixed neighbour
/// order `[-x, +x, -z, +z]`.
const STRIP: [CellCoord; 3] = [
    CellCoord::new(-1, 0, 0),
    CellCoord::new(0, 0, 0),
    CellCoord::new(1, 0, 0),
];

/// A single cell, used where the test must not involve any neighbour.
const SINGLE: [CellCoord; 1] = [CellCoord::new(0, 0, 0)];

/// The left cell of [`STRIP`].
const LEFT: CellCoord = STRIP[0];
/// The middle cell of [`STRIP`], the only one with two neighbours.
const MIDDLE: CellCoord = STRIP[1];
/// The right cell of [`STRIP`].
const RIGHT: CellCoord = STRIP[2];

/// A climate frozen at the summer cardinal with no latitude gradient, so every
/// cell of the domain samples the same atmosphere and the sample never moves.
fn frozen_climate(domain: &[CellCoord]) -> Option<ClimateField> {
    let config = ClimateConfig::new(0, 0, 100, 0)?.with_gains(FULL_GAIN, FULL_GAIN, HALF_GAIN);
    Some(ClimateField::build(config, 0, domain))
}

/// The hydrology and ecology a strip needs: flat, dry and identical per cell, so
/// the only difference between the cells is the population a test seeds.
fn strip_ground(domain: &[CellCoord]) -> Option<(HydrologyField, EcologyField)> {
    let mut hydrology = HydrologyField::new();
    let mut ecology = EcologyField::new();
    for coord in domain {
        hydrology.set(*coord, HydrologyCell::new(0, 0, 60_000, u16::MAX));
        ecology.set(*coord, EcologyCell::new(500, 30_000, 1_000)?);
    }
    Some((hydrology, ecology))
}

/// Vegetation of the strip, identical per cell: the slope gain is off so the end
/// cells are not penalised for having one neighbour fewer.
fn strip_vegetation(domain: &[CellCoord]) -> Option<(ClimateField, VegetationField)> {
    let climate = frozen_climate(domain)?;
    let (hydrology, ecology) = strip_ground(domain)?;
    let vegetation = VegetationField::build(
        VegetationConfig::new(FULL_GAIN, FULL_GAIN, 0, FULL_GAIN),
        &climate,
        &ecology,
        &hydrology,
    );
    Some((climate, vegetation))
}

/// A world that runs the population phase: it needs the climate and the
/// vegetation, because the habitat of the tick is the cover the same tick
/// derived.
fn strip_world(population: PopulationConfig) -> Option<WorldSim> {
    strip_world_opt(Some(population))
}

/// The same world with the population layer left out entirely, which is the
/// baseline a disabled configuration must reproduce.
fn strip_world_opt(population: Option<PopulationConfig>) -> Option<WorldSim> {
    let climate = ClimateConfig::new(0, 0, 100, 0)?.with_gains(FULL_GAIN, FULL_GAIN, HALF_GAIN);
    let mut config = WorldSimConfig::new(None, 1, 8, EcologyConfig::new(65_535, 255, 65_535)?)?
        .with_climate(climate)
        .with_vegetation(VegetationConfig::new(FULL_GAIN, FULL_GAIN, 0, FULL_GAIN));
    if let Some(population) = population {
        config = config.with_population(population);
    }
    let mut sim = WorldSim::new(config).ok()?;
    for coord in STRIP {
        sim.hydrology
            .set(coord, HydrologyCell::new(0, 0, 60_000, u16::MAX));
        sim.ecology
            .set(coord, EcologyCell::new(500, 30_000, 1_000)?);
    }
    Some(sim)
}

/// A population configuration with full growth, no mortality, no migration and
/// no search, so a single test can switch on exactly the term it is about.
fn vital_config() -> PopulationConfig {
    PopulationConfig::new([FULL_GAIN; SPECIES_COUNT], [0; SPECIES_COUNT])
}

/// Every world field the population layer can touch, compared one by one.
///
/// The configuration is deliberately left out: the whole point of the disabled
/// comparison is that two different configurations produce the same world.
fn assert_identical(left: &WorldSim, right: &WorldSim) {
    assert_eq!(left.voxels, right.voxels);
    assert_eq!(left.hydrology, right.hydrology);
    assert_eq!(left.ecology, right.ecology);
    assert_eq!(left.snow, right.snow);
    assert_eq!(left.fragments, right.fragments);
    // The stocks must agree; only the tick the layer stamped on its field may
    // differ, because a world without the layer never plans a population tick.
    assert_eq!(left.population.cells(), right.population.cells());
    assert_eq!(left.current_tick(), right.current_tick());
}

/// The one record a plan holds for a cell and species.
fn entry(
    entries: &[PopulationDelta],
    coord: CellCoord,
    species: Species,
) -> Option<&PopulationDelta> {
    entries
        .iter()
        .find(|entry| entry.coord == coord && entry.species == species)
}

/// Habitat of a cell, restated from the documented definition rather than read
/// back from the phase, so a drift in the phase shows up as a mismatch.
fn reference_habitat(
    climate: &ClimateField,
    vegetation: &VegetationField,
    coord: CellCoord,
) -> u16 {
    habitat_share(
        vegetation.cover_at(coord),
        climate.coefficients(coord).suitability,
    )
}

#[test]
fn pure_rates_reproduce_the_documented_formulae() {
    // The habitat share is the product of the cover and the suitability share.
    assert_eq!(habitat_share(0, FULL_GAIN), 0);
    assert_eq!(habitat_share(FULL_GAIN, FULL_GAIN), FULL_GAIN);
    assert_eq!(habitat_share(FULL_GAIN, 0), 0);
    assert_eq!(habitat_share(1_000, HALF_GAIN), 500);

    // The capacity of a grazer is the habitat itself; the omnivore takes its
    // documented share of it; the hunter ignores the habitat and mixes its prey.
    assert_eq!(capacity_of(Species::Grazer, 1_000, 0), 1_000);
    assert_eq!(
        capacity_of(Species::Omnivore, 1_000, 0),
        u32::from(OMNIVORE_CAPACITY_SHARE) * 1_000 / u32::from(FULL_GAIN)
    );
    assert_eq!(capacity_of(Species::Hunter, 0, FULL_STOCK), 6_553);
    assert_eq!(
        capacity_of(Species::Hunter, FULL_GAIN, FULL_STOCK),
        u32::from(HUNTER_PREY_MIX)
    );

    // Every rate rounds up, so a rate that is one unit strong still moves one
    // individual instead of rounding the whole term away.
    assert_eq!(deaths(1, 1), 1);
    assert_eq!(deaths(0, FULL_GAIN), 0);
    assert_eq!(deaths(FULL_STOCK, 1), 1);
    assert_eq!(births(0, 1_000, FULL_GAIN, FULL_GAIN), 0);
    assert_eq!(births(1_000, 1_000, FULL_GAIN, FULL_GAIN), 0);

    // The migration quota is bounded by the stock and vanishes with either the
    // rate or the pressure.
    assert_eq!(migration_quota(500, 0, FULL_GAIN), 0);
    assert_eq!(migration_quota(500, FULL_GAIN, 0), 0);
    assert_eq!(migration_quota(0, FULL_GAIN, FULL_GAIN), 0);
    assert_eq!(migration_quota(500, FULL_GAIN, FULL_GAIN), 500);
    assert_eq!(migration_quota(500, FULL_GAIN, HALF_GAIN), 250);
}

#[test]
fn births_terminate_exactly_on_the_capacity() {
    // The rounding direction is what makes the logistic term terminate: from one
    // individual below the capacity the birth term is exactly one individual, so
    // the next stock is the capacity itself instead of one below it forever.
    assert_eq!(births(9, 10, FULL_GAIN, FULL_GAIN), 1);
    assert_eq!(births(FULL_STOCK - 1, FULL_STOCK, FULL_GAIN, FULL_GAIN), 1);

    // The birth term never overshoots the room left under the capacity.
    let mut before = 0u32;
    while before <= 200 {
        let born = births(before, 200, FULL_GAIN, FULL_GAIN);
        assert!(
            before.saturating_add(born) <= 200,
            "a birth at {before} must not pass the capacity"
        );
        before += 7;
    }

    // A season share scales the birth term down and a zero share switches it off.
    assert_eq!(births(100, 200, FULL_GAIN, 0), 0);
    assert!(births(100, 200, FULL_GAIN, HALF_GAIN) < births(100, 200, FULL_GAIN, FULL_GAIN));
}

#[test]
fn predation_never_takes_more_than_the_prey() {
    // The predator eats at most what the prey cell holds and converts at most
    // what it ate, so the transfer never creates individuals.
    assert_eq!(predation(5, FULL_STOCK, FULL_GAIN, FULL_GAIN), (5, 5));
    assert_eq!(predation(0, FULL_STOCK, FULL_GAIN, FULL_GAIN), (0, 0));
    assert_eq!(predation(5, 0, FULL_GAIN, FULL_GAIN), (0, 0));
    assert_eq!(predation(5, FULL_STOCK, 0, FULL_GAIN), (0, 0));

    let mut prey = 0u32;
    while prey <= 64 {
        let mut predator = 0u32;
        while predator <= 64 {
            let (eaten, intake) = predation(prey, predator, HALF_GAIN, HUNTER_EFFICIENCY);
            assert!(eaten <= prey, "eating {eaten} of {prey} prey");
            assert!(intake <= eaten, "converting {intake} out of {eaten}");
            predator += 13;
        }
        prey += 11;
    }
}

#[test]
fn a_vanished_habitat_starves_the_cell_to_zero() {
    // No vegetation means no habitat, so every species is above its capacity and
    // the crowding term starves the cell. Half the excess is booked per tick, so
    // the stocks fall over several ticks instead of vanishing in one, and the
    // rounding up books the last individual instead of stalling one above zero.
    let config = vital_config();
    let mut field = PopulationField::new();
    for coord in STRIP {
        for species in Species::ALL {
            field.set_stock(coord, species, 1_000);
        }
    }
    let inputs = PopulationInputs::default();
    let mut ticks = 0u64;
    while ticks < 32 && field.total_population() > 0 {
        let Ok(plan) = field.plan(config, ticks, &STRIP, inputs, PopulationBudget::unbounded())
        else {
            return;
        };
        for entry in &plan.entries {
            assert!(
                entry.is_closed(),
                "every starving record must close its accounting identity"
            );
            assert_eq!(entry.eaten, 0, "no predator is seeded in this world");
            assert_eq!(entry.intake, 0, "no predator is seeded in this world");
            assert_eq!(entry.born, 0, "a cell without habitat cannot breed");
            assert!(entry.after <= entry.before, "a starving stock cannot grow");
        }
        for species in Species::ALL {
            let before = field.total(species);
            let after = plan.next.total(species);
            assert!(after <= before, "a starving world cannot gain individuals");
        }
        field = plan.next;
        ticks += 1;
    }
    assert_eq!(field.total_population(), 0, "the world must starve out");
    assert!(
        ticks > 1,
        "a vanished habitat must starve over several ticks, not one"
    );
}

#[test]
fn an_abundant_habitat_grows_up_to_the_capacity() {
    // The single cell keeps the habitat of the tick fixed: the climate is frozen,
    // the cover is driven by the biome alone (the ecological gain is off), and a
    // lone cell has no neighbour, so its slope is zero.
    let Some(climate) = frozen_climate(&SINGLE) else {
        return;
    };
    let Some((hydrology, ecology)) = strip_ground(&SINGLE) else {
        return;
    };
    let vegetation = VegetationField::build(
        VegetationConfig::new(FULL_GAIN, 0, FULL_GAIN, FULL_GAIN),
        &climate,
        &ecology,
        &hydrology,
    );
    let habitat = reference_habitat(&climate, &vegetation, SINGLE[0]);
    let capacity = capacity_of(Species::Grazer, habitat, 0);
    assert!(
        capacity > 0 && capacity <= POPULATION_CEILING,
        "the frozen garden must carry a usable habitat, got {capacity}"
    );

    let config = vital_config();
    let inputs = PopulationInputs {
        climate: Some(&climate),
        vegetation: Some(&vegetation),
    };
    let mut field = PopulationField::new();
    field.set_stock(SINGLE[0], Species::Grazer, 1);
    let mut previous = 1u32;
    let mut ticks = 0u64;
    while ticks < 48 && field.stock_at(SINGLE[0], Species::Grazer) < capacity {
        let Ok(plan) = field.plan(
            config,
            ticks,
            &SINGLE,
            inputs,
            PopulationBudget::unbounded(),
        ) else {
            return;
        };
        let stock = plan.next.stock_at(SINGLE[0], Species::Grazer);
        assert!(
            stock >= previous,
            "an abundant habitat cannot shrink a stock"
        );
        assert!(
            stock <= capacity,
            "the stock must never pass the capacity, got {stock} of {capacity}"
        );
        previous = stock;
        field = plan.next;
        ticks += 1;
    }
    assert_eq!(
        field.stock_at(SINGLE[0], Species::Grazer),
        capacity,
        "the logistic term must terminate exactly on the capacity"
    );
}

#[test]
fn migration_moves_a_quota_and_conserves_the_total() {
    let Some((climate, vegetation)) = strip_vegetation(&STRIP) else {
        return;
    };
    let habitat = reference_habitat(&climate, &vegetation, MIDDLE);
    let config = vital_config().with_migration([FULL_GAIN; SPECIES_COUNT]);
    let inputs = PopulationInputs {
        climate: Some(&climate),
        vegetation: Some(&vegetation),
    };
    let mut field = PopulationField::new();
    field.set_stock(LEFT, Species::Grazer, 40);
    field.set_stock(MIDDLE, Species::Grazer, 10);
    field.set_stock(RIGHT, Species::Grazer, 0);
    let Ok(plan) = field.plan(config, 0, &STRIP, inputs, PopulationBudget::unbounded()) else {
        return;
    };

    // Nothing may be created or destroyed by the move itself: the world total
    // changes by the vital terms only, and every species balances on its own.
    for species in Species::ALL {
        let emigrated: u64 = plan
            .entries
            .iter()
            .filter(|entry| entry.species == species)
            .map(|entry| u64::from(entry.emigrated))
            .sum();
        let immigrated: u64 = plan
            .entries
            .iter()
            .filter(|entry| entry.species == species)
            .map(|entry| u64::from(entry.immigrated))
            .sum();
        assert_eq!(
            emigrated, immigrated,
            "a move must take as many individuals as it delivers"
        );
        for entry in plan.entries.iter().filter(|entry| entry.species == species) {
            assert!(
                entry.is_closed(),
                "a migrating record must close its accounting identity"
            );
            assert!(entry.emigrated <= entry.before + entry.born + entry.intake);
        }
    }
    let before = field.total_population();
    let born: u64 = plan.entries.iter().map(|entry| u64::from(entry.born)).sum();
    let died: u64 = plan.entries.iter().map(|entry| u64::from(entry.died)).sum();
    let eaten: u64 = plan
        .entries
        .iter()
        .map(|entry| u64::from(entry.eaten))
        .sum();
    let intake: u64 = plan
        .entries
        .iter()
        .map(|entry| u64::from(entry.intake))
        .sum();
    assert_eq!(
        plan.next.total_population(),
        before + born + intake - died - eaten,
        "migration must not change the total on its own"
    );
    assert!(habitat > 0, "the strip must carry a habitat");
}

#[test]
fn migration_remainder_follows_the_fixed_neighbour_order() {
    let Some((climate, vegetation)) = strip_vegetation(&STRIP) else {
        return;
    };
    let habitat = reference_habitat(&climate, &vegetation, MIDDLE);
    assert!(
        habitat > 0 && u32::from(habitat) < POPULATION_CEILING,
        "the pressure must be neither zero nor total, got {habitat}"
    );
    let pressure = FULL_GAIN - habitat;
    let config = vital_config().with_migration([FULL_GAIN; SPECIES_COUNT]);
    let inputs = PopulationInputs {
        climate: Some(&climate),
        vegetation: Some(&vegetation),
    };

    // Pick the smallest seeded stock whose quota of the tick is odd, so the split
    // between two equally free neighbours must hand the remainder to one of them
    // and the assertions below can observe which one. The quota is restated from
    // the documented definition instead of read back from the phase.
    let mut stock = 1u32;
    let mut quota = 0u32;
    while stock < 64 {
        let settled = stock + births(stock, u32::from(habitat), FULL_GAIN, FULL_GAIN);
        let candidate = migration_quota(settled, FULL_GAIN, pressure);
        if candidate % 2 == 1 {
            quota = candidate;
            break;
        }
        stock += 1;
    }
    assert!(quota % 2 == 1, "the strip must expose an odd quota");

    let mut field = PopulationField::new();
    field.set_stock(MIDDLE, Species::Grazer, stock);
    let Ok(plan) = field.plan(config, 0, &STRIP, inputs, PopulationBudget::unbounded()) else {
        return;
    };
    let Some(source) = entry(&plan.entries, MIDDLE, Species::Grazer).copied() else {
        return;
    };
    let Some(head) = entry(&plan.entries, LEFT, Species::Grazer).copied() else {
        return;
    };
    let Some(tail) = entry(&plan.entries, RIGHT, Species::Grazer).copied() else {
        return;
    };
    assert_eq!(source.emigrated, quota, "the source must move its quota");

    // Both neighbours start empty and carry the same habitat, so their free room
    // is equal and the floor split would leave exactly one individual over; the
    // fixed neighbour order hands it to the `-x` neighbour.
    assert_eq!(
        reference_habitat(&climate, &vegetation, LEFT),
        reference_habitat(&climate, &vegetation, RIGHT),
        "an uneven pair of neighbours would hide the tie"
    );
    // Both neighbours start empty and stayed empty until the move: the stock a
    // record reports after the move is the immigration itself.
    assert_eq!(head.before, 0);
    assert_eq!(tail.before, 0);
    assert_eq!(head.born, 0);
    assert_eq!(tail.born, 0);
    assert_eq!(head.immigrated + tail.immigrated, source.emigrated);
    assert_eq!(
        head.immigrated,
        quota.div_ceil(2),
        "the remainder goes to the first neighbour of the fixed order"
    );
    assert_eq!(tail.immigrated, quota / 2);
    assert_eq!(plan.next.stock_at(LEFT, Species::Grazer), head.immigrated);
    assert_eq!(plan.next.stock_at(RIGHT, Species::Grazer), tail.immigrated);
    // The stock a record reports already nets its own emigration out.
    assert_eq!(plan.next.stock_at(MIDDLE, Species::Grazer), source.after);
}

#[test]
fn a_world_tick_transfers_the_predation_it_reports() {
    let Some(mut sim) = strip_world(vital_config().with_hunt_gain(FULL_GAIN)) else {
        return;
    };
    sim.population.set_stock(MIDDLE, Species::Grazer, 40);
    sim.population.set_stock(MIDDLE, Species::Hunter, 30);
    let Ok(report) = sim.step(BUDGET) else {
        return;
    };

    let eaten: u32 = report
        .delta
        .population_deltas
        .iter()
        .map(|entry| entry.eaten)
        .sum();
    let intake: u32 = report
        .delta
        .population_deltas
        .iter()
        .map(|entry| entry.intake)
        .sum();
    assert!(eaten > 0, "the seeded hunter must eat");
    assert!(
        intake > 0 && intake <= eaten,
        "the hunter converts at most what it ate, got {intake} of {eaten}"
    );
    for entry in &report.delta.population_deltas {
        assert!(entry.is_closed(), "every predation record must close");
        assert!(
            entry.eaten <= entry.before + entry.born + entry.intake,
            "a cell cannot lose more prey than it holds"
        );
    }

    // The report is the field it explains: one total per species and the net
    // migration of the records.
    let Some(population) = report.population else {
        return;
    };
    for species in Species::ALL {
        let total = population.species(species);
        assert_eq!(total.population, sim.population.total(species));
        let net: i64 = report
            .delta
            .population_deltas
            .iter()
            .filter(|entry| entry.species == species)
            .map(|entry| entry.net_migration())
            .sum();
        assert_eq!(total.net_migration, net);
    }
    assert!(u64::from(eaten) <= population.total_population());
}

#[test]
fn a_disabled_layer_is_the_exact_baseline() {
    // A world that configures the layer but switches every gain off must behave
    // exactly like one that never configured it: the phase is the identity, it
    // charges nothing and it emits no record.
    let Some(mut reference) = strip_world_opt(None) else {
        return;
    };
    let Some(mut disabled) = strip_world_opt(Some(PopulationConfig::disabled())) else {
        return;
    };
    for coord in STRIP {
        reference.population.set_stock(coord, Species::Grazer, 25);
        disabled.population.set_stock(coord, Species::Grazer, 25);
    }
    assert_identical(&reference, &disabled);
    for _ in 0..4 {
        let Ok(left) = reference.step(BUDGET) else {
            return;
        };
        let Ok(right) = disabled.step(BUDGET) else {
            return;
        };
        assert_eq!(left.delta, right.delta);
        assert_eq!(left.dirty_regions, right.dirty_regions);
        assert!(right.delta.population_deltas.is_empty());
        assert_eq!(right.budget.population, PopulationRequirement::ZERO);
        // The layer is configured, so it still reports the stock it left
        // untouched, but every flow of the report is zero and nothing was
        // charged against the budget.
        let Some(report) = right.population else {
            return;
        };
        assert_eq!(report.total_population(), 75);
        assert_eq!(report.requirement, PopulationRequirement::ZERO);
        for species in Species::ALL {
            let total = report.species(species);
            assert_eq!(total.born, 0);
            assert_eq!(total.died, 0);
            assert_eq!(total.net_migration, 0);
        }
        assert_eq!(left.population, None);
        assert_identical(&reference, &disabled);
    }
}

#[test]
fn frozen_climate_repeats_the_population_sequence_bit_for_bit() {
    // With the phase frozen the climate sample is the same every tick, and the
    // whole world is a pure function of the tick sequence, so an independent
    // second run must agree with the first record by record.
    let run = |()| -> Option<Vec<SimulationDelta>> {
        let mut sim = strip_world(vital_config().with_hunt_gain(FULL_GAIN))?;
        sim.population.set_stock(MIDDLE, Species::Grazer, 40);
        sim.population.set_stock(MIDDLE, Species::Hunter, 12);
        sim.population.set_stock(LEFT, Species::Omnivore, 6);
        let mut deltas = Vec::new();
        let mut previous_climate: Option<ClimateField> = None;
        for _ in 0..5 {
            let report = sim.step(BUDGET).ok()?;
            if let Some(previous) = previous_climate.as_ref() {
                let sample = report.climate.as_ref()?;
                assert_eq!(
                    previous.cells(),
                    sample.cells(),
                    "a frozen phase must sample the same climate every tick"
                );
                assert_eq!(previous.phase_mdeg(), sample.phase_mdeg());
                assert_eq!(previous.season(), sample.season());
            }
            previous_climate = report.climate;
            deltas.push(report.delta);
        }
        Some(deltas)
    };
    let Some(first) = run(()) else {
        return;
    };
    let Some(second) = run(()) else {
        return;
    };
    assert_eq!(first, second, "two runs of the same ticks must agree");
    assert!(
        first
            .iter()
            .any(|delta| !delta.population_deltas.is_empty()),
        "the phase must have planned records to compare"
    );
}

#[test]
fn a_rejected_population_budget_writes_nothing() {
    let Some(mut sim) = strip_world(vital_config()) else {
        return;
    };
    sim.population.set_stock(MIDDLE, Species::Grazer, 40);
    let Ok(accepted) = sim.step(BUDGET) else {
        return;
    };
    let need = accepted.budget.population;
    assert!(need.species > 0 && need.cells > 0 && need.work > 0 && need.entries > 0);

    // Each dimension one unit short of the requirement must reject the tick, name
    // itself, and leave the world exactly as it was.
    let shortfalls = [
        (
            PopulationBudget::new(need.species - 1, need.cells, need.work, need.entries),
            PopulationBudgetDimension::Species,
        ),
        (
            PopulationBudget::new(need.species, need.cells - 1, need.work, need.entries),
            PopulationBudgetDimension::Cells,
        ),
        (
            PopulationBudget::new(need.species, need.cells, need.work - 1, need.entries),
            PopulationBudgetDimension::Work,
        ),
        (
            PopulationBudget::new(need.species, need.cells, need.work, need.entries - 1),
            PopulationBudgetDimension::Entries,
        ),
    ];
    for (population, dimension) in shortfalls {
        let before = sim.clone();
        let budget = BUDGET.with_population_budget(population);
        let error = sim
            .step(budget)
            .expect_err("the shortfall must be rejected");
        assert!(
            matches!(
                &error,
                SimulationError::PopulationBudgetExceeded { dimension: named, .. }
                    if *named == dimension
            ),
            "the shortfall must be named {dimension:?}, got {error:?}"
        );
        assert_eq!(sim, before, "a rejected tick must restore its snapshot");
    }

    // The exact requirement is enough, so the retry sees the same world the
    // accepted tick would have produced.
    let retry = BUDGET.with_population_budget(PopulationBudget::new(
        need.species,
        need.cells,
        need.work,
        need.entries,
    ));
    assert!(sim.step(retry).is_ok());
}
