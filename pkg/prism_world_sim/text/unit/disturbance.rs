//! Executable evidence for the disturbance and secondary-succession layer.
//!
//! The tests are mounted from `src/lib.rs` and only use the public crate
//! surface, so every number below is produced by the shipped equations rather
//! than by a test-only shortcut.
//!
//! The fixtures are two-cell worlds. `A = (0, 0, 0)` is the cell an event covers
//! and `B = (10, 0, 0)` is the untouched control. The cells are ten apart so they
//! are not horizontal neighbours, which keeps the crowding term out of the
//! comparison and leaves the scar coefficients as the only difference between
//! the two curves.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use super::*;

/// Biomass ceiling of both fixture cells; the cover share is `biomass / 8192`.
const CAPACITY: u32 = 8_192;

/// Biomass both fixture cells start from, i.e. exactly half cover.
const INITIAL_BIOMASS: u32 = 4_096;

/// Water capacity of both fixture cells.
const WATER_CAPACITY: u32 = 1_000;

/// Water level that yields `PREFERRED_MOISTURE` exactly, so stress is zero.
const WATER_LEVEL: u32 = 500;

/// Moisture the fixture calls optimal, which makes the stress term vanish.
const PREFERRED_MOISTURE: u16 = 32_767;

/// Growth divisor that yields a potential of 127 biomass per tick at full
/// fertility and full moisture, which is a readable slope for 32-tick curves.
const GROWTH_DIVISOR: u16 = 256;

/// Stress divisor that truncates the stress term to zero for the fixture.
const STRESS_DIVISOR: u16 = 65_535;

/// Ticks a scar takes to decay to nothing.
const SCAR_TICKS: u32 = 32;

/// Cycle length of every fixture schedule.
///
/// The cycle is far longer than the measured window, so each fixture observes
/// exactly one occurrence instead of a repeating one.
const CYCLE_TICKS: u64 = 1_000;

/// Budget that admits every phase of the two-cell fixtures.
const BUDGET: TickBudget = TickBudget::new(64, 64, 16);

/// Covered coordinate of the fixtures.
const BURNED: CellCoord = CellCoord::new(0, 0, 0);

/// Control coordinate of the fixtures.
const CONTROL: CellCoord = CellCoord::new(10, 0, 0);

/// Destination of the slope fixture, one hop east of [`BURNED`].
const SINK: CellCoord = CellCoord::new(1, 0, 0);

/// Ecological parameters that grow at a readable rate without crowding or
/// stress losses.
fn ecology() -> EcologyConfig {
    // Invariant: the fixture divisors are non-zero, which is the only thing the
    // constructor rejects.
    EcologyConfig::new(PREFERRED_MOISTURE, GROWTH_DIVISOR, STRESS_DIVISOR)
        .expect("the documented fixture divisors must be accepted")
}

/// Leaks a spec list so it can be used as the `'static` schedule table.
///
/// The layer takes its table by `&'static` reference because production tables
/// are compile-time constants. A test builds them at run time, so the slice is
/// leaked once per fixture instead of being copied into the crate.
fn schedule(specs: Vec<DisturbanceSpec>) -> &'static [DisturbanceSpec] {
    Box::leak(specs.into_boxed_slice())
}

/// First tick the simulation visits.
///
/// The world publishes its first tick as one, so an occurrence scheduled at
/// offset zero would only fire at the cycle boundary. Every fixture therefore
/// ignites at this offset.
const START_TICK: u64 = 1;

/// Builds one spec that ignites on the first visited tick.
fn spec(
    kind: DisturbanceKind,
    center: CellCoord,
    radius_cells: i32,
    duration: u64,
    severity: u16,
) -> DisturbanceSpec {
    // Invariant: every fixture passes a non-negative radius, a non-zero window
    // and a non-zero severity, which is exactly what the constructor validates.
    DisturbanceSpec::new(kind, center, radius_cells, START_TICK, duration, severity)
        .expect("the documented fixture spec must be accepted")
}

/// Builds the two-cell world.
///
/// `events` is `None` for the control world, which has no disturbance layer at
/// all, and `Some` for the disturbed world. Both cells start at half cover with
/// saturated fertility and the water level the stress term prefers.
fn world(events: Option<&'static [DisturbanceSpec]>) -> WorldSim {
    let base = WorldSimConfig::new(None, 8, 8, ecology())
        .expect("the fixture configuration must be accepted");
    let config = match events {
        Some(events) => base.with_disturbance(
            // Invariant: the fixture schedule declares every occurrence inside
            // the cycle and a scar window shorter than the cycle.
            DisturbanceConfig::new(CYCLE_TICKS, SCAR_TICKS, events)
                .expect("the fixture schedule must be accepted by the layer"),
        ),
        None => base,
    };
    let mut sim = WorldSim::new(config).expect("the fixture world must be constructible");
    for coord in [BURNED, CONTROL] {
        sim.hydrology
            .set(coord, HydrologyCell::new(0, WATER_LEVEL, WATER_CAPACITY, 0));
        // Invariant: biomass does not exceed capacity, which is the only thing
        // the cell constructor rejects.
        let cell = EcologyCell::new(INITIAL_BIOMASS, 65_535, CAPACITY)
            .expect("the fixture cell must be accepted");
        sim.ecology.set(coord, cell);
    }
    sim
}

/// Runs `ticks` ticks and returns the cover of both cells after each tick.
fn curve(mut sim: WorldSim, ticks: usize) -> Vec<(u16, u16)> {
    let mut points = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        sim.step(BUDGET)
            .expect("every fixture tick must be admitted");
        points.push((sim.ecology.cover_at(BURNED), sim.ecology.cover_at(CONTROL)));
    }
    points
}

/// Renders the curve as `tick:burned/control` pairs for the drift evidence.
fn render(points: &[(u16, u16)]) -> String {
    let mut text = String::new();
    // Short windows are printed whole, long ones every fourth tick, so the
    // evidence string stays readable in both cases.
    let stride = if points.len() < 8 { 1 } else { 4 };
    for (index, (burned, control)) in points.iter().enumerate() {
        // `points` holds one entry per published tick, and the first published
        // tick is one, so the label is the tick the pair belongs to.
        if index % stride == 0 {
            let _ = write!(text, " {}:{burned}/{control}", index + 1);
        }
    }
    text
}

#[test]
fn empty_schedule_is_a_structural_no_op() {
    // Invariant: a configured layer whose table holds no occurrence must leave
    // the tick bit-identical to the world without the layer, because a sample
    // without an occurrence reports the neutral coefficients everywhere.
    let mut plain = world(None);
    let mut layered = world(Some(&[]));
    for tick in 0..4 {
        let without = plain.step(BUDGET).expect("the plain tick must be admitted");
        let with = layered
            .step(BUDGET)
            .expect("the layered tick must be admitted");
        assert_eq!(
            without.delta, with.delta,
            "tick {tick}: an empty schedule must not change the delta"
        );
        assert!(
            with.disturbance.is_some(),
            "tick {tick}: the empty layer still reports its sample"
        );
        assert!(
            with.delta.disturbance_deltas.is_empty(),
            "tick {tick}: an empty schedule clears nothing"
        );
    }
    assert_eq!(
        plain.ecology.cover_at(BURNED),
        layered.ecology.cover_at(BURNED)
    );
}

#[test]
fn fire_curve_stays_below_the_control_and_returns_monotonically() {
    // Invariant: a burned cell is cleared at the ignition tick, stays far below
    // the untouched control while the scar decays, and its cover rises without a
    // single decrease on the way back, because the recovery flows through the
    // existing growth channel instead of being written by this layer.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let points = curve(world(Some(events)), 40);
    let first = points
        .first()
        .copied()
        .expect("the curve has a first point");
    assert_eq!(first.0, 0, "the ignition tick clears the burned cell");
    for (index, (burned, control)) in points.iter().enumerate() {
        assert!(
            *burned < *control,
            "tick {index}: burned {burned} must stay below control {control}"
        );
        if index > 0 {
            let previous = points[index - 1].0;
            assert!(
                *burned >= previous,
                "tick {index}: {burned} must not fall below the previous {previous}"
            );
        }
    }
    // The scar window is the documented boundary: at its last tick the burned
    // cell still trails the control, and it only closes the gap afterwards.
    let scarred = points[SCAR_TICKS as usize];
    assert!(
        scarred.0 < scarred.1,
        "the scar must still suppress cover at the end of its window, got {scarred:?}"
    );
    assert_eq!(
        render(&points),
        " 1:0/33783 5:7/37847 9:127/41911 13:479/45975 17:1151/50039 21:2255/54103 25:3903/58167 29:6191/62231 33:9223/65535 37:12807/65535",
        "the curve below is the documented evidence of the shape"
    );
}

#[test]
fn fire_keeps_a_burn_loss_and_an_ash_gain() {
    // Invariant: fire changes fertility by both a burn loss and an ash gain, and
    // the loss dominates for the documented parameters, so a burned cell keeps
    // less fertility than the control and therefore grows slower afterwards.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let mut sim = world(Some(events));
    sim.step(BUDGET)
        .expect("the ignition tick must be admitted");
    let burned = sim.ecology.get(BURNED).expect("the burned cell exists");
    let control = sim.ecology.get(CONTROL).expect("the control cell exists");
    assert_eq!(
        burned.fertility, 57_600,
        "the fire burns 8191 of fertility and leaves 256 of ash"
    );
    assert!(
        burned.fertility < control.fertility,
        "the burn loss must dominate the ash gain"
    );
    assert_eq!(burned.biomass, 0, "the ignition clears the biomass");
    assert_eq!(
        control.biomass,
        INITIAL_BIOMASS + 127,
        "the control grows one full potential per tick"
    );
}

#[test]
fn windthrow_clears_cover_without_burning_fertility() {
    // Invariant: a windthrow clears the stand but keeps the soil, and the fallen
    // wood adds nutrients, so fertility must not fall and the biomass must be
    // cleared in the same tick.
    let events = schedule(vec![spec(DisturbanceKind::Windthrow, BURNED, 0, 1, 65_535)]);
    let mut sim = world(Some(events));
    // Start below saturation so the deadwood gain is observable instead of being
    // clamped away by the fertility ceiling.
    let cell = EcologyCell::new(INITIAL_BIOMASS, 30_000, CAPACITY)
        .expect("the fixture cell must be accepted");
    sim.ecology.set(BURNED, cell);
    sim.step(BUDGET)
        .expect("the windthrow tick must be admitted");
    let burned = sim.ecology.get(BURNED).expect("the burned cell exists");
    assert_eq!(burned.biomass, 0, "the windthrow clears the stand");
    assert_eq!(
        burned.fertility, 30_514,
        "the fallen wood adds 514 of nutrients to 30000"
    );
}

#[test]
fn infestation_drains_cover_over_several_ticks() {
    // Invariant: an infestation never clears in one step. Each tick of the window
    // removes a share of the current stand, so the cover falls strictly and the
    // cell still holds biomass after the first tick of the outbreak.
    let events = schedule(vec![spec(
        DisturbanceKind::Infestation,
        BURNED,
        0,
        4,
        65_535,
    )]);
    let points = curve(world(Some(events)), 5);
    let first = points
        .first()
        .copied()
        .expect("the curve has a first point");
    assert!(
        first.0 > 0,
        "the first outbreak tick must not clear the stand, got {}",
        first.0
    );
    for index in 1..4 {
        let previous = points[index - 1].0;
        let current = points[index].0;
        assert!(
            current < previous,
            "tick {index}: {current} must be below the previous {previous}"
        );
    }
    assert!(
        points[3].0 < 16_384,
        "four outbreak ticks must remove more than half of the cover, got {}",
        points[3].0
    );
    assert_eq!(
        render(&points),
        " 1:24663/33783 2:18599/34799 3:14063/35815 4:10671/36831 5:10863/37847",
        "the infestation curve is the documented evidence of the gradual drain"
    );
}

#[test]
fn scar_raises_runoff_above_the_untouched_cell() {
    // Invariant: a scarred cell intercepts less rain, so the same water routes
    // further. The fixture keeps the retention ratio at zero, so the only
    // difference between the two worlds is the runoff coefficient of the scar.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let burn = run_downhill(Some(events));
    let control = run_downhill(None);
    assert!(
        burn > control,
        "the scar must shed more water than the intact cell, got {burn} against {control}"
    );
    assert_eq!(
        burn,
        control * 3 / 2,
        "the documented fire coefficient sheds exactly three halves"
    );
}

/// Routes one tick down a two-cell slope and returns the transported volume.
fn run_downhill(events: Option<&'static [DisturbanceSpec]>) -> u32 {
    let base = WorldSimConfig::new(None, 8, 8, ecology())
        .expect("the slope configuration must be accepted")
        // Invariant: a zero retention ratio removes the cover term, so the only
        // difference between the two runs is the scar runoff coefficient.
        .with_coupling(
            SedimentConfig::new(0, 32_768, 4, 1).expect("the slope transport must be accepted"),
        );
    let config = match events {
        Some(events) => base.with_disturbance(
            DisturbanceConfig::new(CYCLE_TICKS, SCAR_TICKS, events)
                .expect("the slope schedule must be accepted"),
        ),
        None => base,
    };
    let mut sim = WorldSim::new(config).expect("the slope world must be constructible");
    // The destination is a horizontal neighbour, because the routing phase only
    // drains into the four cells the source can reach in one hop.
    sim.hydrology
        .set(BURNED, HydrologyCell::new(2, 800, WATER_CAPACITY, 65_535));
    sim.hydrology
        .set(SINK, HydrologyCell::new(0, 0, 10_000, 65_535));
    sim.ecology.set(
        BURNED,
        EcologyCell::new(INITIAL_BIOMASS, 65_535, CAPACITY)
            .expect("the slope cell must be accepted"),
    );
    let report = sim.step(BUDGET).expect("the slope tick must be admitted");
    report
        .delta
        .flow_deltas
        .iter()
        .map(|flow| flow.amount)
        .sum()
}

#[test]
fn overrun_rolls_back_to_the_tick_start() {
    // Invariant: the phase is admitted as a whole before any write, so a tick
    // whose sample does not fit the budget is rejected and the world is exactly
    // the world of the previous tick.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let mut sim = world(Some(events));
    let before = sim.ecology.get(BURNED);
    let starved =
        TickBudget::new(64, 64, 16).with_disturbance_budget(DisturbanceBudget::new(0, 0, 0));
    assert_eq!(
        sim.step(starved),
        Err(SimulationError::DisturbanceBudgetExceeded {
            dimension: DisturbanceBudgetDimension::Cells,
            required: 2,
            limit: 0,
        })
    );
    assert_eq!(sim.current_tick(), 0, "the rejected tick must not publish");
    assert_eq!(sim.ecology.get(BURNED), before, "no cell may be cleared");
}

#[test]
fn delta_replays_and_reverses_the_clearing() {
    // Invariant: both directions carry the clearing. A replay on a twin reaches
    // the same cover without rerunning the phase, and a reversal restores the
    // exact cell the tick started from, including the burnt fertility.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let mut sim = world(Some(events));
    let mut deltas = Vec::new();
    for _ in 0..8 {
        let report = sim
            .step(BUDGET)
            .expect("every replay tick must be admitted");
        deltas.push(report.delta);
    }
    assert!(
        !deltas[0].disturbance_deltas.is_empty(),
        "the ignition tick must carry a clearing record"
    );
    let mut twin = world(Some(events));
    for delta in &deltas {
        twin.apply_delta(delta)
            .unwrap_or_else(|error| panic!("replay must accept the emitted delta: {error:?}"));
    }
    assert_eq!(
        twin.ecology.cover_at(BURNED),
        sim.ecology.cover_at(BURNED),
        "replay must reproduce the burned cover"
    );
    assert_eq!(
        twin.ecology.get(BURNED).map(|cell| cell.fertility),
        sim.ecology.get(BURNED).map(|cell| cell.fertility),
        "replay must reproduce the burnt fertility"
    );
    // Every emitted delta is reversible, so unwinding the whole window must land
    // on the exact state the fixture started from.
    for delta in deltas.iter().rev() {
        twin.reverse_delta(delta)
            .unwrap_or_else(|error| panic!("reversal must accept the emitted delta: {error:?}"));
    }
    assert_eq!(twin.current_tick(), 0, "the reversal reaches the start");
    assert_eq!(
        twin.ecology.get(BURNED).map(|cell| cell.biomass),
        Some(INITIAL_BIOMASS),
        "reversal must restore the biomass the ignition tick started from"
    );
    assert_eq!(
        twin.ecology.get(BURNED).map(|cell| cell.fertility),
        Some(65_535),
        "reversal must restore the fertility the ignition tick started from"
    );
}

#[test]
fn tampered_clearing_records_are_rejected() {
    // Invariant: the replay validates the record against the layer it samples and
    // against the state the growth phase closed with, so a record that invents a
    // clearance, inflates it or drops it cannot be applied.
    let events = schedule(vec![spec(DisturbanceKind::Fire, BURNED, 0, 1, 65_535)]);
    let mut sim = world(Some(events));
    let delta = sim
        .step(BUDGET)
        .expect("the ignition tick must be admitted")
        .delta;
    let mut inflated = delta.clone();
    let record = inflated
        .disturbance_deltas
        .first_mut()
        .expect("the ignition tick clears the burned cell");
    record.after_fertility = 65_535;
    let mut twin = world(Some(events));
    assert_eq!(
        twin.apply_delta(&inflated),
        Err(SimulationApplyError::DisturbanceFertilityMismatch {
            coord: BURNED,
            expected: 65_535,
            actual: 57_600,
        })
    );
    let mut dropped = delta;
    dropped.disturbance_deltas.clear();
    let mut other = world(Some(events));
    assert_eq!(
        other.apply_delta(&dropped),
        Err(SimulationApplyError::DisturbanceRecordCountMismatch {
            actual: 0,
            expected: 1,
        })
    );
}

#[test]
fn codec_round_trips_the_clearing_records() {
    // Invariant: the binary codec carries the clearing record and rejects a
    // record that claims to grow biomass, so a stream can never smuggle a
    // direction the phase cannot produce.
    let delta = SimulationDelta {
        tick: 3,
        disturbance_deltas: vec![DisturbanceDelta {
            coord: BURNED,
            kind: DisturbanceKind::Fire,
            before_biomass: 4_096,
            after_biomass: 0,
            before_fertility: 65_535,
            after_fertility: 57_599,
        }],
        ..SimulationDelta::default()
    };
    let encoded = encode_delta(&delta).expect("the fixture delta must encode");
    assert_eq!(
        encoded.len(),
        14 + 8 * 4 + DISTURBANCE_ENTRY_BYTES as usize,
        "the stream carries a header, eight counts and one clearing record"
    );
    assert_eq!(decode_delta(&encoded), Ok(delta));
    let growing = SimulationDelta {
        tick: 3,
        disturbance_deltas: vec![DisturbanceDelta {
            coord: BURNED,
            kind: DisturbanceKind::Fire,
            before_biomass: 0,
            after_biomass: 4_096,
            before_fertility: 65_535,
            after_fertility: 65_535,
        }],
        ..SimulationDelta::default()
    };
    assert_eq!(encode_delta(&growing), Err(CodecError::InvalidRecord));
}

#[cfg(feature = "persist")]
#[test]
fn persistence_round_trips_the_clearing_records() {
    // Invariant: the persist wrapper stores the encoded delta as one field and
    // decodes it back unchanged, so a record that survives the codec also
    // survives the transaction layer under `--features persist`.
    let delta = SimulationDelta {
        tick: 5,
        disturbance_deltas: vec![DisturbanceDelta {
            coord: BURNED,
            kind: DisturbanceKind::Infestation,
            before_biomass: 4_096,
            after_biomass: 3_072,
            before_fertility: 65_535,
            after_fertility: 65_535,
        }],
        ..SimulationDelta::default()
    };
    let transaction = crate::simulation_delta_to_transaction(
        prism_world_persist::TransactionId(1),
        prism_world_persist::ActorId(2),
        prism_world_persist::LogicalClock(3),
        4,
        prism_world_persist::PersistentId(5),
        &delta,
    )
    .expect("the clearing delta must persist");
    assert_eq!(
        crate::transaction_to_simulation_delta(&transaction),
        Ok(delta)
    );
}
