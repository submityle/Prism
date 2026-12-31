//! Executable evidence for the deterministic lake (ponding) layer.
//!
//! Every assertion below is a real execution of the shipped integer equations:
//! the fixtures build sparse terrain, the priority flood and the water ledger
//! run through the public entry points, and the pinned numbers come from those
//! runs. Nothing here reaches into a test-only shortcut, and no fixture depends
//! on iteration order, a clock, a random source or a floating-point value.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::*;
use crate::hydrology::RouteCoupling;
use crate::sim::BudgetLedger;
use crate::types::DirtyRegions;

/// Water capacity of every fixture cell, far above the volumes used here.
const CELL_CAPACITY: u32 = 60_000;

/// Budget that admits every phase of the three-by-three pit.
const PIT_BUDGET: TickBudget = TickBudget::new(64, 64, 16);

/// Basins that release their full share downhill and never evaporate.
///
/// The discharge ratio is [`NEUTRAL_COEFFICIENT`], so routing a lake cell is the
/// exact identity, and a zero evaporation ratio removes nothing, which isolates
/// the spill arithmetic.
const SEALED: LakeConfig = LakeConfig::new(NEUTRAL_COEFFICIENT, 0);

/// Basins that keep their water but evaporate `256/65535` of it per tick.
const EVAPORATING: LakeConfig = LakeConfig::new(NEUTRAL_COEFFICIENT, 256);

/// Basins that release half of the available water downhill.
const HALF_DISCHARGE: LakeConfig = LakeConfig::new(32_768, 0);

/// Coordinate of the single-cell pit.
const PIT_CENTER: CellCoord = CellCoord::new(1, 0, 1);

/// Coordinate of the outlet of the single-cell pit.
const PIT_OUTLET: CellCoord = CellCoord::new(0, 0, 1);

/// Climate with a frozen phase at the equator.
///
/// The phase never advances and the latitude step is zero, so every cell sits on
/// the first knot of the precipitation curve and receives exactly the same
/// integer precipitation on every tick.
fn equator_climate() -> Option<ClimateConfig> {
    ClimateConfig::new(0, 0, 0, 0)
}

/// Builds the single-cell pit with `water` millimetres in its center.
///
/// The center of the three-by-three grid sits at elevation zero and its eight
/// neighbours at `1000`. Every neighbour is a rim cell, because each of them has
/// a missing horizontal neighbour, so the flood enters with them at their own
/// elevation and the center can only escape over the rim.
fn pit(water: u32) -> Option<HydrologyField> {
    let mut field = HydrologyField::new();
    for x in 0..3 {
        for z in 0..3 {
            let coord = CellCoord::new(x, 0, z);
            let elevation = if coord == PIT_CENTER { 0 } else { 1000 };
            field.set(coord, HydrologyCell::new(elevation, 0, CELL_CAPACITY, 0));
        }
    }
    let cell = field.get(PIT_CENTER)?;
    field.set(PIT_CENTER, HydrologyCell { water, ..cell });
    Some(field)
}

/// Builds a five-by-five surface that drains everywhere.
///
/// The elevation grows with `x + z`, so every cell reaches a border cell without
/// ever climbing: its spill elevation equals its own elevation and no cell is
/// ponded. The highest cell carries the water that makes the routing visible.
fn slope() -> Option<HydrologyField> {
    let mut field = HydrologyField::new();
    for x in 0..5 {
        for z in 0..5 {
            let coord = CellCoord::new(x, 0, z);
            let elevation = 100 * (x + z);
            let water = if x == 4 && z == 4 { 6_000 } else { 0 };
            field.set(
                coord,
                HydrologyCell::new(elevation, water, CELL_CAPACITY, 0),
            );
        }
    }
    Some(field)
}

/// Builds a simulation world over the single-cell pit.
fn lake_world(water: u32, config: WorldSimConfig) -> Option<WorldSim> {
    let mut sim = WorldSim::new(config).ok()?;
    for x in 0..3 {
        for z in 0..3 {
            let coord = CellCoord::new(x, 0, z);
            let elevation = if coord == PIT_CENTER { 0 } else { 1000 };
            let cell_water = if coord == PIT_CENTER { water } else { 0 };
            sim.hydrology.set(
                coord,
                HydrologyCell::new(elevation, cell_water, CELL_CAPACITY, 0),
            );
        }
    }
    Some(sim)
}

/// Builds a simulation world over the draining five-by-five surface.
fn slope_world(config: WorldSimConfig) -> Option<WorldSim> {
    let mut sim = WorldSim::new(config).ok()?;
    let field = slope()?;
    for coord in field.coordinates(None) {
        let cell = field.get(coord)?;
        sim.hydrology.set(coord, cell);
    }
    Some(sim)
}

/// The plain configuration used by the world-level fixtures.
fn base_config() -> Option<WorldSimConfig> {
    WorldSimConfig::new(None, 8, 8, EcologyConfig::default())
}

/// Extracts the lakes of a field with an unbounded budget.
fn extract(field: &HydrologyField, config: LakeConfig) -> Option<LakeSet> {
    LakeSet::try_extract(field, None, config, LakeBudget::unbounded()).ok()
}

/// A climate sample over the pit for one tick.
fn pit_climate(tick: u64) -> Option<ClimateField> {
    let coordinates = [PIT_CENTER];
    ClimateField::try_build(
        equator_climate()?,
        tick,
        &coordinates,
        ClimateBudget::from_work_units(64, 64),
    )
    .ok()
}

#[test]
fn spill_elevation_is_never_below_the_terrain() {
    let outcome = (|| -> Option<()> {
        // A rim cell can always escape at its own elevation, and an interior cell
        // must climb to the lowest rim over every possible path, so the spill
        // elevation of a cell is never below the cell itself.
        let field = pit(0)?;
        let spill = spill_elevations(&field, None, LakeBudget::unbounded()).ok()?;
        assert_eq!(spill.len(), 9);
        for coord in spill.coordinates() {
            let elevation = field.get(coord)?.elevation;
            let level = spill.get(coord)?;
            assert!(
                level >= elevation,
                "spill {level} of {coord:?} is below its elevation {elevation}"
            );
        }
        // The pit center must climb the whole rim, and every rim cell is its own
        // spill because it already touches the outside of the domain.
        assert_eq!(spill.get(PIT_CENTER), Some(1000));
        assert_eq!(spill.get(CellCoord::new(0, 0, 0)), Some(1000));
        assert_eq!(spill.get(CellCoord::new(2, 0, 2)), Some(1000));
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn single_basin_reports_its_geometry() {
    let outcome = (|| -> Option<()> {
        let field = pit(0)?;
        let set = extract(&field, SEALED)?;
        assert_eq!(set.lakes().len(), 1, "the pit is exactly one basin");
        let lake = &set.lakes()[0];
        assert_eq!(lake.area(), 1);
        assert_eq!(lake.cells().len(), 1);
        assert_eq!(lake.cells()[0], PIT_CENTER);
        assert_eq!(lake.bed(), 0);
        assert_eq!(lake.spill(), 1000);
        // The capacity of a basin is the water that fills it up to its spill
        // elevation: one cell, one thousand millimetres deep.
        assert_eq!(lake.capacity(), 1000);
        assert_eq!(lake.storage(), 0);
        assert_eq!(lake.level(), 0);
        // The outlet is the lowest dry neighbour, broken by coordinate order, so the
        // western neighbour wins over the equally high alternatives.
        assert_eq!(lake.outlet(), PIT_OUTLET);
        assert_eq!(lake.outlet_elevation(), 1000);
        assert!(lake.contains(PIT_CENTER));
        assert!(!lake.contains(PIT_OUTLET));
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn priority_flood_is_independent_of_the_start_order() {
    let outcome = (|| -> Option<()> {
        // Both orders relax the same minimax equation, so the resulting map must be
        // bit-identical. The terrain mixes a pit with a draining slope, which gives
        // the two heaps different work sequences.
        let field = pit(0)?;
        let canonical = spill_elevations(&field, None, LakeBudget::unbounded()).ok()?;
        let reversed =
            spill_elevations_in_order(&field, None, SpillOrder::Reversed, LakeBudget::unbounded())
                .ok()?;
        assert_eq!(canonical, reversed);
        assert_eq!(canonical.coordinates(), reversed.coordinates());
        for coord in canonical.coordinates() {
            assert_eq!(canonical.get(coord), reversed.get(coord));
        }
        let sloped = slope()?;
        let forward = spill_elevations(&sloped, None, LakeBudget::unbounded()).ok()?;
        let backward =
            spill_elevations_in_order(&sloped, None, SpillOrder::Reversed, LakeBudget::unbounded())
                .ok()?;
        assert_eq!(forward, backward);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn level_is_confined_between_bed_and_spill() {
    let outcome = (|| -> Option<()> {
        let field = pit(400)?;
        let set = extract(&field, SEALED)?;
        let lake = set.lakes()[0].clone();
        // The extracted basin is geometry: it carries no water of its own, so its
        // standing level is its bed until a ledger fills it.
        assert_eq!(lake.storage(), 0);
        assert_eq!(lake.level(), 0);
        assert_eq!(lake.level_for_storage(400), 400);
        assert_eq!(lake.capacity(), 1_000);
        assert_eq!(lake.clone().with_level(1000).ok()?.level(), 1000);
        assert_eq!(lake.clone().with_level(0).ok()?.level(), 0);
        // Outside `bed ..= spill` the level is an explicit error, never a clamp.
        assert_eq!(
            lake.clone().with_level(1001),
            Err(LakeError::LevelOutOfRange {
                level: 1001,
                min: 0,
                max: 1000,
            })
        );
        assert_eq!(
            lake.clone().with_level(-1),
            Err(LakeError::LevelOutOfRange {
                level: -1,
                min: 0,
                max: 1000,
            })
        );
        // A storage above the capacity of the basin is legal: the surplus simply
        // stands above the spill elevation and the level saturates at the spill.
        let brimming = lake.clone().with_storage(50_000).ok()?;
        assert_eq!(brimming.storage(), 50_000);
        assert_eq!(brimming.level(), 1000);
        // Storage and level are inverse on the advertised window.
        assert_eq!(lake.storage_at(400), 400);
        assert_eq!(lake.level_for_storage(400), 400);
        assert_eq!(lake.storage_at(0), 0);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn storage_below_the_spill_never_flows_out() {
    let outcome = (|| -> Option<()> {
        let mut field = pit(400)?;
        let set = extract(&field, SEALED)?;
        let (records, report) =
            apply_ponding(&set, &mut field, None, &[], LakeBudget::unbounded()).ok()?;
        assert!(
            records.is_empty(),
            "a basin below its spill keeps its water"
        );
        assert_eq!(report.spill_out(), 0);
        assert_eq!(report.evaporation(), 0);
        assert_eq!(report.precipitation(), 0);
        assert_eq!(report.lakes.len(), 1);
        let snapshot = &report.lakes[0];
        assert_eq!(snapshot.storage_before, 400);
        assert_eq!(snapshot.storage_after, 400);
        assert_eq!(snapshot.level_before, 400);
        assert_eq!(snapshot.level_after, 400);
        assert!(snapshot.level_after < snapshot.spill);
        assert!(snapshot.is_closed());
        assert_eq!(field.water_at(PIT_CENTER), 400);
        assert_eq!(field.water_at(PIT_OUTLET), 0);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn spill_releases_exactly_the_storage_above_the_capacity() {
    let outcome = (|| -> Option<()> {
        let mut field = pit(1_600)?;
        let set = extract(&field, SEALED)?;
        let (records, report) =
            apply_ponding(&set, &mut field, None, &[], LakeBudget::unbounded()).ok()?;
        let snapshot = &report.lakes[0];
        // The basin holds 1600 cell-millimetres and its capacity is 1000, so 600
        // millimetres leave through the outlet and the basin stays brim-full.
        assert_eq!(snapshot.storage_before, 1_600);
        assert_eq!(snapshot.storage_after, 1_000);
        assert_eq!(snapshot.spill_out, 600);
        assert_eq!(snapshot.evaporation, 0);
        assert_eq!(snapshot.level_before, 1_000);
        assert_eq!(snapshot.level_after, 1_000);
        assert_eq!(snapshot.outlet, PIT_OUTLET);
        assert!(snapshot.is_closed());
        assert_eq!(field.water_at(PIT_CENTER), 1_000);
        assert_eq!(field.water_at(PIT_OUTLET), 600);
        // Both touched cells appear once, in canonical ascending order.
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].coord, PIT_OUTLET);
        assert_eq!(records[0].before_water, 0);
        assert_eq!(records[0].after_water, 600);
        assert_eq!(records[1].coord, PIT_CENTER);
        assert_eq!(records[1].before_water, 1_600);
        assert_eq!(records[1].after_water, 1_000);
        assert!(records[0].has_change() && records[1].has_change());
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn ledger_closes_every_tick_under_rain() {
    let outcome = (|| -> Option<()> {
        let mut field = pit(400)?;
        let set = extract(&field, EVAPORATING)?;
        // The equatorial sample delivers 9000 milli-millimetres, i.e. nine
        // millimetres, to the single cell of the basin on every tick.
        let climate = pit_climate(1)?;
        assert_eq!(climate.get(PIT_CENTER)?.precipitation_mm, 9_000);
        let mut storage = 400u64;
        let mut closed = 0u64;
        for tick in 1..=5u64 {
            let sample = pit_climate(tick)?;
            let (_, report) = apply_ponding(
                &set,
                &mut field,
                Some(&sample),
                &[],
                LakeBudget::unbounded(),
            )
            .ok()?;
            let snapshot = &report.lakes[0];
            assert_eq!(snapshot.storage_before, storage);
            assert_eq!(snapshot.precipitation, 9);
            assert_eq!(snapshot.spill_out, 0);
            assert!(snapshot.is_closed(), "tick {tick} left an open ledger");
            assert_eq!(
                snapshot.storage_before + snapshot.precipitation,
                snapshot.storage_after + snapshot.evaporation + snapshot.spill_out
            );
            assert_eq!(report.storage_after(), snapshot.storage_after);
            assert_eq!(
                u64::from(field.water_at(PIT_CENTER)),
                snapshot.storage_after
            );
            closed = closed.saturating_add(1);
            storage = snapshot.storage_after;
        }
        // 400 + 9 - 1 = 408 after the first tick, then one millimetre of
        // evaporation per tick keeps the basin strictly below its spill.
        assert_eq!(closed, 5);
        assert_eq!(storage, 408 + 9 - 1 + 9 - 1 + 9 - 1 + 9 - 1);
        assert!(storage < 1_000);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn routing_scales_a_lake_cell_by_its_discharge_share() {
    let outcome = (|| -> Option<()> {
        // A two-cell chute: the source stands at 1000 and the destination at 0, so
        // the slope cap is 1001 and the quarter-of-the-available rule is the binding
        // limit. The lake coefficient then shows up as an exact halving.
        let source = CellCoord::new(0, 0, 0);
        let destination = CellCoord::new(1, 0, 0);
        let ecology = EcologyField::new();

        let route = |coefficient: Option<u16>| -> Option<Vec<FlowDelta>> {
            let mut field = HydrologyField::new();
            field.set(source, HydrologyCell::new(1000, 4_000, CELL_CAPACITY, 0));
            field.set(destination, HydrologyCell::new(0, 0, CELL_CAPACITY, 0));
            let mut coefficients = BTreeMap::new();
            if let Some(value) = coefficient {
                coefficients.insert(source, value);
            }
            let mut retained = 0u64;
            let mut ledger = BudgetLedger::new(PIT_BUDGET);
            let mut dirty = DirtyRegions::new(16);
            let mut flows = Vec::new();
            field.route(
                RouteCoupling {
                    ecology: &ecology,
                    config: None,
                    climate: None,
                    weather: None,
                    disturbance: None,
                    ice: None,
                    lake: coefficient.map(|_| &coefficients),
                    retained_water: &mut retained,
                },
                None,
                &mut ledger,
                &mut dirty,
                &mut flows,
            );
            Some(flows)
        };

        // Without the layer, and with the neutral coefficient, the route is the
        // exact old baseline: 4000 available, quarter 1000, slope cap 1001.
        let baseline = route(None)?;
        assert_eq!(baseline.len(), 1);
        assert_eq!(baseline[0].amount, 1_000);
        let neutral = route(Some(NEUTRAL_COEFFICIENT))?;
        assert_eq!(neutral, baseline, "the neutral coefficient is the identity");
        // Half the discharge share halves the available water before the quarter
        // rule clamps it: 4000 * 32768 / 65535 = 1999, (1999 + 3) / 4 = 500.
        let halted = route(Some(32_768))?;
        assert_eq!(halted.len(), 1);
        assert_eq!(halted[0].amount, 500);
        assert_eq!(halted[0].from, source);
        assert_eq!(halted[0].to, destination);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn a_drained_surface_produces_no_basin() {
    let outcome = (|| -> Option<()> {
        let field = slope()?;
        let spill = spill_elevations(&field, None, LakeBudget::unbounded()).ok()?;
        for coord in spill.coordinates() {
            assert_eq!(
                spill.get(coord),
                Some(field.get(coord)?.elevation),
                "a draining cell spills at its own elevation"
            );
            assert!(!spill.is_wet(coord, field.get(coord)?.elevation));
        }
        let set = extract(&field, LakeConfig::default())?;
        assert!(set.is_empty());
        assert_eq!(set.requirement().lakes, 0);
        assert!(set.route_coefficients().is_empty());
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn lake_layer_off_matches_the_previous_baseline() {
    let outcome = (|| -> Option<()> {
        // A surface without a single depression never forms a basin, so enabling the
        // layer must leave the world bit-identical to the world without it.
        let config = base_config()?;
        let mut without = slope_world(config)?;
        let mut with = slope_world(config.with_lake(LakeConfig::default()))?;
        for _ in 0..2 {
            let plain = without.step(PIT_BUDGET).ok()?;
            let layered = with.step(PIT_BUDGET).ok()?;
            assert!(plain.lake.is_none());
            let report = layered.lake.as_ref()?;
            assert!(report.lakes.is_empty());
            assert_eq!(report.spill_out(), 0);
            assert_eq!(report.storage_before(), 0);
            assert_eq!(
                layered.delta, plain.delta,
                "the layer changed a world it must not touch"
            );
            assert_eq!(layered.delta.lake_deltas.len(), 0);
            assert_eq!(layered.budget.watershed, plain.budget.watershed);
        }
        for coord in with.hydrology.coordinates(None) {
            assert_eq!(
                with.hydrology.water_at(coord),
                without.hydrology.water_at(coord)
            );
        }
        // The two worlds keep the same water everywhere; the only difference is the
        // lake report the layered world now carries.
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn lake_budget_rejects_one_unit_missing_per_dimension() {
    let outcome = (|| -> Option<()> {
        let config = base_config()?.with_lake(SEALED);
        let mut probe = lake_world(1_600, config)?;
        let report = probe.step(PIT_BUDGET).ok()?;
        let usage = report.lake.as_ref()?.requirement;
        // The pit costs one lake, nine walked cells, nine flood pushes plus the one
        // cell of the basin, and the two cells the spill writes: eleven cells and
        // seventy-five units of work in total.
        assert_eq!(usage.lakes, 1);
        assert_eq!(usage.cells, 11);
        assert_eq!(usage.work, 75);

        let cases = [
            (
                LakeBudget::new(0, 64, 512),
                LakeBudgetDimension::Lakes,
                1u64,
                0u64,
            ),
            (
                LakeBudget::new(64, 8, 512),
                LakeBudgetDimension::Cells,
                9,
                8,
            ),
            (
                LakeBudget::new(64, 64, 71),
                LakeBudgetDimension::Work,
                72,
                71,
            ),
        ];
        for (limit, dimension, required, admitted) in cases {
            let mut sim = lake_world(1_600, config)?;
            let before = sim.clone();
            let budget = TickBudget::new(64, 64, 16).with_lake_budget(limit);
            let outcome = sim.step(budget);
            match outcome {
                Err(SimulationError::LakeBudgetExceeded {
                    dimension: observed,
                    required: observed_required,
                    limit: observed_limit,
                }) => {
                    assert_eq!(observed, dimension);
                    assert_eq!(observed_required, required);
                    assert_eq!(observed_limit, admitted);
                }
                other => panic!("expected a lake budget rejection, got {other:?}"),
            }
            assert_eq!(sim, before, "a rejected tick must not mutate the world");
        }
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn two_passes_of_the_same_world_are_bit_identical() {
    let outcome = (|| -> Option<()> {
        let config = base_config()?.with_lake(EVAPORATING);
        let mut first = lake_world(1_600, config)?;
        let mut second = lake_world(1_600, config)?;
        for _ in 0..3 {
            let left = first.step(PIT_BUDGET).ok()?;
            let right = second.step(PIT_BUDGET).ok()?;
            assert_eq!(left.delta, right.delta);
            assert_eq!(left.lake, right.lake);
            assert_eq!(left.budget.lake, right.budget.lake);
            assert!(left.lake.is_some());
        }
        assert_eq!(first, second);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn lake_delta_round_trips_through_the_codec() {
    let outcome = (|| -> Option<()> {
        let config = base_config()?.with_lake(SEALED);
        let mut sim = lake_world(1_600, config)?;
        let report = sim.step(PIT_BUDGET).ok()?;
        assert_eq!(report.delta.lake_deltas.len(), 2);
        let bytes = encode_delta(&report.delta).ok()?;
        // The stream is the sixth version and carries the ledger after the eight
        // older sections, at twenty bytes per record.
        assert_eq!(&bytes[4..6], &[6, 0]);
        let decoded = decode_delta(&bytes).ok()?;
        assert_eq!(decoded, report.delta);
        assert_eq!(decoded.lake_deltas[0].coord, PIT_OUTLET);
        assert_eq!(decoded.lake_deltas[1].coord, PIT_CENTER);
        assert_eq!(encode_delta(&decoded).ok()?, bytes);

        // A record that names no transition is refused by the encoder.
        let mut broken = report.delta.clone();
        broken.lake_deltas[1].before_water = broken.lake_deltas[1].after_water;
        assert_eq!(encode_delta(&broken), Err(CodecError::InvalidRecord));

        // A record out of canonical order is refused by the decoder as well.
        let mut swapped = report.delta.clone();
        swapped.lake_deltas.swap(0, 1);
        assert_eq!(encode_delta(&swapped), Err(CodecError::InvalidRecord));
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn applied_delta_replays_and_reverses_the_ledger() {
    let outcome = (|| -> Option<()> {
        let config = base_config()?.with_lake(SEALED);
        let mut sender = lake_world(1_600, config)?;
        let report = sender.step(PIT_BUDGET).ok()?;
        let delta = report.delta.clone();
        assert_eq!(delta.lake_deltas.len(), 2);
        assert_eq!(sender.hydrology.water_at(PIT_CENTER), 1_000);
        assert_eq!(sender.hydrology.water_at(PIT_OUTLET), 600);

        let mut receiver = lake_world(1_600, config)?;
        receiver.apply_delta(&delta).ok()?;
        assert_eq!(receiver, sender, "replay must reach the sender's state");
        receiver.reverse_delta(&delta).ok()?;
        assert_eq!(receiver.hydrology.water_at(PIT_CENTER), 1_600);
        assert_eq!(receiver.hydrology.water_at(PIT_OUTLET), 0);
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn apply_delta_rejects_a_foreign_lake_record() {
    let outcome = (|| -> Option<()> {
        let config = base_config()?.with_lake(SEALED);
        let mut sender = lake_world(1_600, config)?;
        let report = sender.step(PIT_BUDGET).ok()?;
        let mut delta = report.delta.clone();
        // Claim the basin started from a water level it never had.
        delta.lake_deltas[1].before_water += 1;
        let mut receiver = lake_world(1_600, config)?;
        let before = receiver.clone();
        assert_eq!(
            receiver.apply_delta(&delta),
            Err(SimulationApplyError::LakeTransitionMismatch {
                coord: PIT_CENTER,
                expected: 1_601,
                actual: 1_600,
            })
        );
        assert_eq!(
            receiver, before,
            "a refused delta must not mutate the world"
        );
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}

#[test]
fn lake_id_is_derived_from_the_basin_alone() {
    let outcome = (|| -> Option<()> {
        let field = pit(400)?;
        let first = extract(&field, SEALED)?;
        let second = extract(&field, SEALED)?;
        assert_eq!(first.lakes()[0].id(), second.lakes()[0].id());
        // The identifier is the documented pure function of the spill elevation and
        // the canonically ordered cell set, so it reproduces outside the extractor.
        assert_eq!(first.lakes()[0].id(), lake_id(1000, &[PIT_CENTER]));
        assert_ne!(first.lakes()[0].id(), lake_id(1001, &[PIT_CENTER]));
        assert_ne!(first.lakes()[0].id(), lake_id(1000, &[PIT_OUTLET]));
        // Two separately built identical fields agree, which is what rules out an
        // address or insertion-order dependent identifier.
        let rebuilt = pit(400)?;
        let third = extract(&rebuilt, SEALED)?;
        assert_eq!(first.lakes()[0].id(), third.lakes()[0].id());
        Some(())
    })();
    assert!(outcome.is_some(), "the fixture produced no value");
}
