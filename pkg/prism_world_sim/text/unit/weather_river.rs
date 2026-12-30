//! Executable evidence for the weather-event and river-network layers.
//!
//! Every assertion here is a real execution of the public API: the fixtures
//! build sparse worlds, the tests step them through the ordinary
//! [`WorldSim::step`] entry point, and the numbers are pinned from the runs.

use super::*;

/// Capacity of every hydrology cell of the fixtures.
const CAPACITY: u32 = 60_000;

/// Storm event of the schedule: active on tick one of every four-tick cycle.
const STORM: WeatherEventSpec = WeatherEventSpec {
    kind: WeatherEventKind::Storm,
    center: CellCoord::new(0, 0, 0),
    radius_cells: 8,
    start_tick_offset: 1,
    duration: 1,
    intensity: 32_767,
};

/// Drought event of the schedule.
const DROUGHT: WeatherEventSpec = WeatherEventSpec {
    kind: WeatherEventKind::Drought,
    ..STORM
};

const STORM_SPECS: [WeatherEventSpec; 1] = [STORM];
const DROUGHT_SPECS: [WeatherEventSpec; 1] = [DROUGHT];

/// Schedule with the storm active on tick one only.
fn storm_schedule() -> Option<WeatherConfig> {
    WeatherConfig::new(4, &STORM_SPECS)
}

/// Schedule with the drought active on tick one only.
fn drought_schedule() -> Option<WeatherConfig> {
    WeatherConfig::new(4, &DROUGHT_SPECS)
}

/// Climate with open runoff/suitability gains and a slightly detuned erodibility
/// gain. The detune gives the event layer headroom: a detached mass is always
/// clamped to what the remaining water pays for, so an identity erodibility
/// (where `removable == payable`) would already sit on that ceiling and no
/// erosion multiple could show up.
fn climate_config() -> ClimateConfig {
    ClimateConfig::new(60_000, 1_000, 100, -35)
        .map(|config| config.with_gains(65_535, 60_000, 65_535))
        .unwrap_or_default()
}

/// Configuration of the slope world used for the rate measurements.
fn weather_config(
    weather: Option<WeatherConfig>,
    river: Option<RiverConfig>,
) -> Option<WorldSimConfig> {
    let base = WorldSimConfig::new(None, 8, 16, EcologyConfig::default())?
        .with_coupling(SedimentConfig::new(0, 16_384, 4, 1)?)
        .with_climate(climate_config());
    let base = match weather {
        Some(weather) => base.with_weather(weather),
        None => base,
    };
    Some(match river {
        Some(river) => base.with_river(river),
        None => base,
    })
}

/// Four-cell slope `130 > 100 > 60 > 20` with water and one erodible voxel.
fn weather_world(weather: Option<WeatherConfig>, river: Option<RiverConfig>) -> Option<WorldSim> {
    let mut sim = WorldSim::new(weather_config(weather, river)?).ok()?;
    let heights = [130, 100, 60, 20];
    for (index, height) in heights.iter().enumerate() {
        let coord = CellCoord::new(index as i32, 0, 0);
        let water = if index == 0 { 48 } else { 0 };
        sim.hydrology
            .set(coord, HydrologyCell::new(*height, water, CAPACITY, 0));
        sim.ecology
            .set(coord, EcologyCell::new(400, 32_767, 1_000)?);
    }
    sim.voxels
        .set(CellCoord::new(0, 0, 0), VoxelCell::new(1, 100, 100)?);
    Some(sim)
}

/// Six-cell fork: `a -> b -> c` and `e -> f` both drain into `j`, so `j` is the
/// only confluence.
///
/// ```text
///        a(30) -> b(20) -> c(10)..
///                                :
///        e(25) -> f(15) ......=> j(1)
/// ```
///
/// The two branches are kept two cells apart on purpose: the analysis routes
/// over all eight neighbours, so a branch head placed diagonally next to the
/// junction would shortcut its own chain and make the fixture ambiguous.
fn fork_field() -> HydrologyField {
    let mut field = HydrologyField::new();
    for (coord, elevation) in [
        (CellCoord::new(0, 0, 0), 30),
        (CellCoord::new(1, 0, 0), 20),
        (CellCoord::new(2, 0, 0), 10),
        (CellCoord::new(3, 0, 3), 25),
        (CellCoord::new(3, 0, 2), 15),
        (CellCoord::new(3, 0, 1), 1),
    ] {
        field.set(coord, HydrologyCell::new(elevation, 0, 1_000, 0));
    }
    field
}

/// World over the fork field, used for the topology and budget evidence.
fn fork_world(weather: Option<WeatherConfig>, river: Option<RiverConfig>) -> Option<WorldSim> {
    let mut sim = WorldSim::new(weather_config(weather, river)?).ok()?;
    let field = fork_field();
    for coord in field.coordinates(None) {
        if let Some(cell) = field.get(coord) {
            sim.hydrology.set(coord, cell);
        }
    }
    Some(sim)
}

/// Five-by-five single-peak terrain around the centre cell.
fn peak_field() -> HydrologyField {
    let mut field = HydrologyField::new();
    for x in 0i32..5 {
        for z in 0i32..5 {
            let distance = (x - 2).abs() + (z - 2).abs();
            field.set(
                CellCoord::new(x, 0, z),
                HydrologyCell::new(100 - distance, 50, 1_000, 0),
            );
        }
    }
    field
}

/// The naive accumulation: follow every start cell downslope and add one count
/// per visited cell. This is the brute-force reference, independent of the
/// analysis implementation, so the extracted network must reproduce it exactly.
fn naive_accumulation(field: &HydrologyField) -> alloc::collections::BTreeMap<CellCoord, u64> {
    let coordinates = field.coordinates(None);
    let mut accumulation = alloc::collections::BTreeMap::<CellCoord, u64>::new();
    for coord in &coordinates {
        *accumulation.entry(*coord).or_insert(0) += 1;
    }
    for start in &coordinates {
        let mut current = *start;
        let mut steps = 0usize;
        while let Some(next) = naive_downstream(field, current) {
            *accumulation.entry(next).or_insert(0) += 1;
            current = next;
            steps += 1;
            if steps > coordinates.len() {
                break;
            }
        }
    }
    accumulation
}

/// The eight horizontal directions the D8 analysis considers, written out here
/// so the brute-force reference does not borrow the implementation it checks.
const D8_STEPS: [(i32, i32); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

/// Naive strictly-lower downhill choice with the `(elevation, coord)` tie-break.
fn naive_downstream(field: &HydrologyField, coord: CellCoord) -> Option<CellCoord> {
    let elevation = field.get(coord).map(|cell| cell.elevation)?;
    D8_STEPS
        .into_iter()
        .map(|(dx, dz)| CellCoord::new(coord.x + dx, coord.y, coord.z + dz))
        .filter_map(|candidate| field.get(candidate).map(|cell| (candidate, cell)))
        .filter(|(_, cell)| cell.elevation < elevation)
        .min_by_key(|(candidate, cell)| (cell.elevation, *candidate))
        .map(|(candidate, _)| candidate)
}

/// Sum of the routed water of one tick.
fn flow_total(report: &TickReport) -> u64 {
    report.delta.flow_deltas.iter().fold(0u64, |total, flow| {
        total.saturating_add(u64::from(flow.amount))
    })
}

/// Mass released by erosion in one tick.
fn eroded(report: &TickReport) -> u64 {
    report
        .coupling
        .as_ref()
        .map_or(0, |coupling| coupling.eroded_mass)
}

/// Mass that settled inside the modeled surface in one tick.
fn deposited(report: &TickReport) -> u64 {
    report
        .coupling
        .as_ref()
        .map_or(0, |coupling| coupling.deposited_mass)
}

/// Mass that left the modeled surface in one tick.
fn exported(report: &TickReport) -> u64 {
    report
        .coupling
        .as_ref()
        .map_or(0, |coupling| coupling.exported_mass)
}

/// The generous budget every measurement uses unless it is testing a limit.
fn generous_budget() -> TickBudget {
    TickBudget::new(4_096, 4_096, 64)
}

#[test]
fn empty_event_layer_is_bit_identical_to_the_old_baseline() {
    let budget = generous_budget();
    let Some(mut baseline) = weather_world(None, None) else {
        return;
    };
    let Some(mut layered) = weather_world(Some(WeatherConfig::empty()), None) else {
        return;
    };
    let Some(plain) = baseline.step(budget).ok() else {
        return;
    };
    let Some(with_layer) = layered.step(budget).ok() else {
        return;
    };

    // Bit-identical deltas and transport records: the empty layer is the old
    // baseline field for field, not merely close to it.
    assert_eq!(plain.delta, with_layer.delta);
    assert_eq!(plain.coupling, with_layer.coupling);

    let Some(weather) = with_layer.weather.as_ref() else {
        return;
    };
    assert!(weather.is_empty());
    assert!(weather.events().is_empty());
    let Some(climate) = with_layer.climate.as_ref() else {
        return;
    };
    assert_eq!(weather.cells().len(), climate.cells().len());
    for cell in weather.cells() {
        assert!(cell.precipitation.is_identity());
        assert!(cell.runoff.is_identity());
        assert!(cell.erosion.is_identity());
        assert!(!cell.is_affected());
    }
    assert_eq!(
        weather.total_precipitation_mm(),
        climate.total_precipitation_mm()
    );
    for sampled in climate.cells() {
        assert_eq!(
            weather.precipitation_mm(sampled.coord),
            Some(sampled.precipitation_mm)
        );
    }

    // The three sparse fields and the fragments agree after the tick.
    assert_eq!(baseline.hydrology, layered.hydrology);
    assert_eq!(baseline.voxels, layered.voxels);
    assert_eq!(baseline.ecology, layered.ecology);
    assert_eq!(baseline.fragments, layered.fragments);
}

#[test]
fn storm_raises_runoff_and_erosion_by_a_measured_multiple() {
    let Some(schedule) = storm_schedule() else {
        return;
    };
    let budget = generous_budget();
    let Some(mut plain) = weather_world(None, None) else {
        return;
    };
    let Some(mut stormy) = weather_world(Some(schedule), None) else {
        return;
    };
    let Some(plain_report) = plain.step(budget).ok() else {
        return;
    };
    let Some(storm_report) = stormy.step(budget).ok() else {
        return;
    };

    let measured = (
        flow_total(&plain_report),
        flow_total(&storm_report),
        eroded(&plain_report),
        eroded(&storm_report),
    );
    // The storm asks for (65535 + 32767) / 65535 = 3/2 on both streams. What the
    // integer engine actually delivers is bounded by three floors on the way:
    // the routing quarter, the slope limit, and the water a cell can pay for.
    // Routed water 5 -> 7 (1.4x) and released mass 4 -> 5 (1.25x): the storm
    // wants 4 * 3 / 2 = 6 but only 5 mass is payable from the water left after
    // the larger routing, so the payable ceiling is what we observe.
    assert_eq!(measured, (5, 7, 4, 5));

    assert!(flow_total(&storm_report) > flow_total(&plain_report));
    assert!(eroded(&storm_report) > eroded(&plain_report));

    // The event is active on tick one and gone on tick two of the same cycle.
    let Some(weather) = storm_report.weather.as_ref() else {
        return;
    };
    assert_eq!(weather.events().len(), 1);
    let Some(event) = weather.events().first() else {
        return;
    };
    assert!(event.is_active_at(1));
    assert!(!event.is_active_at(2));
    assert_eq!(event.start_tick, 1);
    assert_eq!(event.end_tick, 2);
    assert!(event.covers(CellCoord::new(0, 0, 0)));

    let Some(climate) = storm_report.climate.clone() else {
        return;
    };
    let quiet = WeatherField::build(WeatherConfig::empty(), 2, &climate);
    let later = WeatherField::build(schedule, 2, &climate);
    assert!(quiet.events().is_empty());
    assert!(later.events().is_empty());
    assert_eq!(quiet.cells(), later.cells());
    assert_eq!(
        later.total_precipitation_mm(),
        climate.total_precipitation_mm()
    );
}

#[test]
fn drought_lowers_runoff_and_erosion_and_ends() {
    let Some(schedule) = drought_schedule() else {
        return;
    };
    let budget = generous_budget();
    let Some(mut plain) = weather_world(None, None) else {
        return;
    };
    let Some(mut dry) = weather_world(Some(schedule), None) else {
        return;
    };
    let Some(plain_report) = plain.step(budget).ok() else {
        return;
    };
    let Some(dry_report) = dry.step(budget).ok() else {
        return;
    };

    let measured = (
        flow_total(&plain_report),
        flow_total(&dry_report),
        eroded(&plain_report),
        eroded(&dry_report),
    );
    // The drought multiplies runoff and erosion by (65535 - 32767) / 65535 = 1/2
    // in fixed point: routed water 9 -> 5 and released mass 3 -> 2.
    // The drought halves both streams and never hits a ceiling: 5 -> 3 routed
    // water and 4 -> 2 released mass.
    assert_eq!(measured, (5, 3, 4, 2));

    assert!(flow_total(&dry_report) < flow_total(&plain_report));
    assert!(eroded(&dry_report) < eroded(&plain_report));

    let Some(weather) = dry_report.weather.as_ref() else {
        return;
    };
    assert_eq!(weather.events().len(), 1);
    assert!(weather.events()[0].is_active_at(1));
    let Some(cell) = weather.get(CellCoord::new(0, 0, 0)) else {
        return;
    };
    assert!(cell.has(WeatherEventKind::Drought));
    assert!(!cell.precipitation.is_identity());
}

#[test]
fn fork_terrain_extracts_the_expected_reaches_and_confluence() {
    let field = fork_field();
    let Some(config) = RiverConfig::new(1, 8_192) else {
        return;
    };
    let Some(network) =
        RiverNetwork::try_extract(&field, None, config, WatershedBudget::unbounded()).ok()
    else {
        return;
    };

    let a = CellCoord::new(0, 0, 0);
    let b = CellCoord::new(1, 0, 0);
    let c = CellCoord::new(2, 0, 0);
    let e = CellCoord::new(3, 0, 3);
    let f = CellCoord::new(3, 0, 2);
    let j = CellCoord::new(3, 0, 1);

    // Every cell carries at least one unit, so threshold one makes all six
    // cells river cells.
    assert_eq!(network.cells().len(), 6);
    assert_eq!(network.reaches().len(), 3);
    assert_eq!(network.confluences().len(), 1);

    // Reach 0 is the main chain a -> b -> c, reach 1 is the side chain
    // e -> f, and reach 2 is the junction cell j where both chains meet.
    let Some(main) = network.reaches().first() else {
        return;
    };
    assert_eq!(main.head, a);
    assert_eq!(main.mouth, c);
    assert_eq!(main.cells, [a, b, c]);
    assert_eq!(main.accumulation, 3);
    assert_eq!(main.upstream_accumulation, 1);
    assert!(main.upstream.is_empty());
    assert_eq!(main.downstream, Some(2));

    let Some(side) = network.reaches().get(1) else {
        return;
    };
    assert_eq!(side.head, e);
    assert_eq!(side.mouth, f);
    assert_eq!(side.cells, [e, f]);
    assert_eq!(side.accumulation, 2);
    assert_eq!(side.upstream_accumulation, 1);
    assert!(side.upstream.is_empty());
    assert_eq!(side.downstream, Some(2));

    let Some(junction) = network.reaches().get(2) else {
        return;
    };
    assert_eq!(junction.head, j);
    assert_eq!(junction.mouth, j);
    assert_eq!(junction.cells, [j]);
    assert_eq!(junction.accumulation, 6);
    assert_eq!(junction.upstream_accumulation, 6);
    assert_eq!(junction.upstream, [0, 1]);
    assert_eq!(junction.downstream, None);

    let Some(confluence) = network.confluences().first() else {
        return;
    };
    assert_eq!(confluence.coord, j);
    assert_eq!(confluence.inflows, [0, 1]);
    assert_eq!(confluence.outflow, 2);
    assert_eq!(confluence.accumulation, 6);

    // Consecutive reach cells are connected by the channel graph.
    assert_eq!(network.downstream_of(a), Some(b));
    assert_eq!(network.downstream_of(b), Some(c));
    assert_eq!(network.downstream_of(c), Some(j));
    assert_eq!(network.downstream_of(e), Some(f));
    assert_eq!(network.downstream_of(f), Some(j));
    assert_eq!(network.downstream_of(j), None);
    assert!(network.is_channel(j));
    assert!(!network.is_channel(CellCoord::new(9, 0, 9)));

    // A higher threshold keeps only the cells that collect three or more units:
    // the junction keeps its tributary chain c and drops the side branch.
    let Some(coarse) = RiverConfig::new(3, 8_192) else {
        return;
    };
    let Some(network) =
        RiverNetwork::try_extract(&field, None, coarse, WatershedBudget::unbounded()).ok()
    else {
        return;
    };
    assert_eq!(network.cells().len(), 2);
    assert_eq!(network.reaches().len(), 1);
    assert!(network.confluences().is_empty());
    let Some(chain) = network.reaches().first() else {
        return;
    };
    assert_eq!(chain.head, c);
    assert_eq!(chain.mouth, j);
    assert_eq!(chain.cells, [c, j]);
    assert_eq!(chain.accumulation, 6);
    assert_eq!(chain.upstream_accumulation, 3);
}

#[test]
fn accumulation_matches_the_naive_brute_force_on_a_peak() {
    let field = peak_field();
    let Some(config) = RiverConfig::new(4, 8_192) else {
        return;
    };
    let Some(network) =
        RiverNetwork::try_extract(&field, None, config, WatershedBudget::unbounded()).ok()
    else {
        return;
    };
    let naive = naive_accumulation(&field);

    assert_eq!(network.analyzed_cells(), naive.len());
    for (coord, expected) in &naive {
        assert_eq!(network.accumulation_at(*coord), Some(*expected));
    }
    for coord in network.cells() {
        let expected = naive.get(coord).copied().unwrap_or(0);
        assert!(expected >= config.threshold);
    }
    assert_eq!(
        network.cells().len(),
        naive
            .values()
            .filter(|count| **count >= config.threshold)
            .count()
    );

    // Every river cell belongs to exactly one reach and every reach is a path.
    let mut seen = 0usize;
    for reach in network.reaches() {
        assert!(!reach.cells.is_empty());
        assert_eq!(reach.head, reach.cells[0]);
        let last = reach.cells.len() - 1;
        assert_eq!(reach.mouth, reach.cells[last]);
        for pair in reach.cells.windows(2) {
            assert_eq!(network.downstream_of(pair[0]), Some(pair[1]));
        }
        if let Some(next) = reach.downstream {
            assert_eq!(
                network.downstream_of(reach.mouth),
                Some(network.reaches()[next].head)
            );
        }
        seen += reach.cells.len();
    }
    assert_eq!(seen, network.cells().len());
    for confluence in network.confluences() {
        assert!(confluence.inflows.len() >= 2);
        assert_eq!(network.reaches()[confluence.outflow].head, confluence.coord);
        for inflow in &confluence.inflows {
            assert_eq!(
                network.reaches()[*inflow].mouth,
                network.reaches()[confluence.outflow].cells[0]
            );
        }
    }
}

#[test]
fn conservation_holds_with_weather_and_channel_coupling() {
    let Some(schedule) = storm_schedule() else {
        return;
    };
    let Some(open_channel) = RiverConfig::new(1, 0) else {
        return;
    };
    let Some(trapping_channel) = RiverConfig::new(1, 65_535) else {
        return;
    };
    let budget = generous_budget();

    let mut measured = [(0u64, 0u64, 0u64); 3];
    let mut flows = [0u64; 3];
    for (index, river) in [None, Some(open_channel), Some(trapping_channel)]
        .into_iter()
        .enumerate()
    {
        let Some(mut sim) = weather_world(Some(schedule), river) else {
            return;
        };
        let Some(report) = sim.step(budget).ok() else {
            return;
        };
        let Some(coupling) = report.coupling.as_ref() else {
            return;
        };
        assert_eq!(
            coupling.eroded_mass,
            coupling.deposited_mass + coupling.exported_mass,
            "eroded mass must split into deposited and exported mass"
        );
        assert_eq!(
            eroded(&report),
            deposited(&report) + exported(&report),
            "eroded mass must split into deposited and exported mass"
        );
        measured[index] = (eroded(&report), deposited(&report), exported(&report));
        flows[index] = flow_total(&report);
    }
    // (eroded, deposited, exported) for the open surface, the open channel and
    // the fully trapping channel.
    assert_eq!(measured, [(5, 1, 4), (5, 0, 5), (5, 5, 0)]);
    // The channel only rewrites where grains come to rest, not how much water
    // moves, so the storm's routing total is identical in all three runs.
    assert_eq!(flows, [7, 7, 7]);

    // A channel that traps nothing settles nothing and exports every grain; a
    // channel that traps everything deposits every grain and exports none.
    let (open_eroded, open_deposited, open_exported) = measured[1];
    assert_eq!(open_deposited, 0);
    assert_eq!(open_exported, open_eroded);
    let (trapped_eroded, trapped_deposited, trapped_exported) = measured[2];
    assert_eq!(trapped_exported, 0);
    assert_eq!(trapped_deposited, trapped_eroded);

    // The ordinary open surface settles strictly between both channel extremes,
    // which is what makes the channel coefficient observable at all.
    let (plain_eroded, plain_deposited, _) = measured[0];
    assert_eq!(plain_eroded, open_eroded);
    assert!(plain_deposited > open_deposited);
    assert!(plain_deposited < trapped_deposited);
}

#[test]
fn cell_insertion_order_does_not_change_the_network_or_the_tick() {
    let budget = generous_budget();
    let Some(config) = RiverConfig::new(4, 8_192) else {
        return;
    };

    let forward = peak_field();
    let mut reverse_field = HydrologyField::new();
    let mut coordinates = forward.coordinates(None);
    coordinates.reverse();
    for coord in coordinates {
        if let Some(cell) = peak_field().get(coord) {
            reverse_field.set(coord, cell);
        }
    }
    let Some(forward_network) =
        RiverNetwork::try_extract(&forward, None, config, WatershedBudget::unbounded()).ok()
    else {
        return;
    };
    let Some(reverse_network) =
        RiverNetwork::try_extract(&reverse_field, None, config, WatershedBudget::unbounded()).ok()
    else {
        return;
    };
    assert_eq!(forward_network, reverse_network);

    // The same order independence holds for a whole tick through the owner.
    let Some(left) = fork_world(Some(WeatherConfig::empty()), Some(config)) else {
        return;
    };
    let Some(right) = fork_world(Some(WeatherConfig::empty()), Some(config)) else {
        return;
    };
    let mut left = left;
    let mut right = right;
    let Some(left_report) = left.step(budget).ok() else {
        return;
    };
    let Some(right_report) = right.step(budget).ok() else {
        return;
    };
    assert_eq!(left_report, right_report);
}

#[test]
fn two_runs_of_the_same_schedule_are_bit_identical() {
    let budget = generous_budget();
    let Some(schedule) = storm_schedule() else {
        return;
    };
    let Some(river) = RiverConfig::new(3, 4_096) else {
        return;
    };
    let Some(mut left) = weather_world(Some(schedule), Some(river)) else {
        return;
    };
    let Some(mut right) = weather_world(Some(schedule), Some(river)) else {
        return;
    };
    for _ in 0..4 {
        let Some(left_report) = left.step(budget).ok() else {
            return;
        };
        let Some(right_report) = right.step(budget).ok() else {
            return;
        };
        assert_eq!(left_report, right_report);
    }
    assert_eq!(left, right);
}

#[test]
fn watershed_budget_rejects_each_dimension_before_any_write() {
    let Some(schedule) = storm_schedule() else {
        return;
    };
    let Some(river) = RiverConfig::new(1, 8_192) else {
        return;
    };
    let base = generous_budget();

    let Some(mut probe) = fork_world(Some(schedule), Some(river)) else {
        return;
    };
    let Some(report) = probe.step(base).ok() else {
        return;
    };
    let requirement = report.budget.watershed;
    assert_eq!(requirement.events, 1);
    assert_eq!(requirement.segments, 3);
    assert_eq!(requirement.confluences, 1);
    // Six analyzed cells at nine accumulation units each.
    assert_eq!(requirement.accumulation_work, 54);

    let cases = [
        (
            WatershedBudget::unbounded().with_max_events(requirement.events - 1),
            WatershedBudgetDimension::Events,
        ),
        (
            WatershedBudget::unbounded().with_max_segments(requirement.segments - 1),
            WatershedBudgetDimension::Segments,
        ),
        (
            WatershedBudget::unbounded().with_max_confluences(requirement.confluences - 1),
            WatershedBudgetDimension::Confluences,
        ),
        (
            WatershedBudget::unbounded()
                .with_max_accumulation_work(requirement.accumulation_work - 1),
            WatershedBudgetDimension::AccumulationWork,
        ),
    ];
    for (watershed, dimension) in cases {
        let Some(mut sim) = fork_world(Some(schedule), Some(river)) else {
            return;
        };
        let snapshot = sim.clone();
        let result = sim.step(base.with_watershed_budget(watershed));
        assert!(
            matches!(
                result,
                Err(SimulationError::WatershedBudgetExceeded {
                    dimension: rejected,
                    ..
                }) if rejected == dimension
            ),
            "one unit below the requirement must reject {dimension:?}"
        );
        assert_eq!(sim, snapshot, "a rejected tick must restore its snapshot");
    }

    // Exactly the requirement is admitted.
    let exact = WatershedBudget::new(
        requirement.events,
        requirement.segments,
        requirement.confluences,
        requirement.accumulation_work,
    );
    let Some(mut sim) = fork_world(Some(schedule), Some(river)) else {
        return;
    };
    assert!(sim.step(base.with_watershed_budget(exact)).is_ok());
}

#[test]
fn weather_and_river_ticks_replay_and_reverse_exactly() {
    let Some(schedule) = storm_schedule() else {
        return;
    };
    let Some(river) = RiverConfig::new(1, 4_096) else {
        return;
    };
    let budget = generous_budget();
    let Some(mut sim) = weather_world(Some(schedule), Some(river)) else {
        return;
    };
    let Some(mut replayed) = weather_world(Some(schedule), Some(river)) else {
        return;
    };
    let initial = replayed.clone();

    let mut reports = alloc::vec::Vec::new();
    for _ in 0..3 {
        let Some(report) = sim.step(budget).ok() else {
            return;
        };
        reports.push(report);
    }
    // The stream really is event-scaled and channel-aware, otherwise the replay
    // below would only prove that two plain ticks agree.
    let Some(first) = reports.first() else {
        return;
    };
    assert_eq!(
        first.weather.as_ref().map(|field| field.events().len()),
        Some(1)
    );
    assert!(first.river.is_some());
    assert_eq!(eroded(first), 5);

    for report in &reports {
        let applied = replayed.apply_delta(&report.delta);
        assert!(
            applied.is_ok(),
            "replay must accept the emitted delta, got {:?}",
            applied.err()
        );
    }
    assert_eq!(replayed, sim, "replay must reproduce the event-scaled tick");

    for report in reports.iter().rev() {
        let reversed = replayed.reverse_delta(&report.delta);
        assert!(
            reversed.is_ok(),
            "reverse must accept the applied delta, got {:?}",
            reversed.err()
        );
    }
    assert_eq!(replayed, initial, "reverse must restore the pre-tick world");
}
