//! Executable evidence for the erosion, transport, nutrient, and runoff loop.
//!
//! The tests are mounted from `src/lib.rs` and only use the public crate
//! surface, so every number below is produced by the shipped equations rather
//! than by a test-only shortcut.

use alloc::vec::Vec;

use super::*;

/// Water capacity used by every slope fixture, large enough to stay unbound.
const SLOPE_CAPACITY: u32 = 60_000;

/// Budget that admits every phase of the slope fixtures.
const SLOPE_BUDGET: TickBudget = TickBudget::new(64, 64, 16);

/// Transport parameters with the documented settle fraction and one fertility
/// point per mass unit.
fn transport(settle_ratio: u16, retention_ratio: u16) -> Option<SedimentConfig> {
    let config = SedimentConfig::new(retention_ratio, settle_ratio, 4, 1);
    assert!(
        config.is_some(),
        "documented transport parameters must be accepted"
    );
    config
}

/// Ecological parameters that hold biomass constant.
///
/// A zero growth divisor window and a full stress divisor make both the growth
/// and the stress term truncate to zero, so the fixture measures cover instead
/// of ecology dynamics.
fn frozen_ecology() -> Option<EcologyConfig> {
    EcologyConfig::new(0, 65_535, 65_535)
}

/// Ecological parameters that grow biomass at a readable rate.
fn growing_ecology() -> Option<EcologyConfig> {
    EcologyConfig::new(0, 255, 65_535)
}

/// Builds the four-cell slope `c0 > c1 > c2 > c3` with one erodible voxel.
///
/// `c0` holds the only voxel, so the tick erodes there and transports the mass
/// over the downhill chain until it settles or reaches the terminal sink.
fn slope(settle_ratio: u16, retention_ratio: u16, ecology: EcologyConfig) -> Option<WorldSim> {
    let config = WorldSimConfig::new(None, 8, 8, ecology)?
        .with_coupling(transport(settle_ratio, retention_ratio)?);
    let sim = WorldSim::new(config);
    assert!(sim.is_ok(), "slope configuration must be accepted");
    let mut sim = sim.ok()?;
    sim.hydrology.set(
        CellCoord::new(0, 0, 0),
        HydrologyCell::new(130, 400, SLOPE_CAPACITY, 0),
    );
    sim.hydrology.set(
        CellCoord::new(1, 0, 0),
        HydrologyCell::new(100, 0, SLOPE_CAPACITY, 0),
    );
    sim.hydrology.set(
        CellCoord::new(2, 0, 0),
        HydrologyCell::new(60, 0, SLOPE_CAPACITY, 0),
    );
    sim.hydrology.set(
        CellCoord::new(3, 0, 0),
        HydrologyCell::new(20, 0, SLOPE_CAPACITY, 0),
    );
    let voxel = VoxelCell::new(1, 100, 100);
    assert!(voxel.is_some(), "documented voxel must be accepted");
    sim.voxels.set(CellCoord::new(0, 0, 0), voxel?);
    Some(sim)
}

/// Builds the steep two-cell chute used by the runoff feedback test.
fn chute(retention_ratio: u16, biomass: u32, ecology: EcologyConfig) -> Option<WorldSim> {
    let config = WorldSimConfig::new(None, 8, 8, ecology)?
        .with_coupling(transport(16_384, retention_ratio)?);
    let sim = WorldSim::new(config);
    assert!(sim.is_ok(), "chute configuration must be accepted");
    let mut sim = sim.ok()?;
    sim.hydrology.set(
        CellCoord::new(0, 0, 0),
        HydrologyCell::new(1_000, 4_000, SLOPE_CAPACITY, 0),
    );
    sim.hydrology.set(
        CellCoord::new(1, 0, 0),
        HydrologyCell::new(0, 0, SLOPE_CAPACITY, 0),
    );
    sim.ecology
        .set(CellCoord::new(0, 0, 0), eco_cell(biomass, 65_535, 1_000));
    Some(sim)
}

/// Runs one tick and fails the test when the tick is rejected.
fn tick(sim: &mut WorldSim, budget: TickBudget) -> TickReport {
    let result = sim.step(budget);
    assert!(
        result.is_ok(),
        "tick must be accepted, got {:?}",
        result.as_ref().err()
    );
    result.unwrap_or(TickReport {
        delta: SimulationDelta::default(),
        dirty_regions: Vec::new(),
        budget: BudgetUsage::default(),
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

/// Returns the reported transport record of a coupled tick.
fn coupling_of(report: &TickReport) -> SedimentTransport {
    assert!(
        report.coupling.is_some(),
        "a configured coupling must be observable in the tick report"
    );
    report.coupling.clone().unwrap_or_default()
}

/// Sums the mass carried by the flow, deposit, or export records of one tick.
fn deposit_total(coupling: &SedimentTransport) -> u64 {
    coupling
        .deposits
        .iter()
        .map(|deposit| u64::from(deposit.mass))
        .sum()
}

fn export_total(coupling: &SedimentTransport) -> u64 {
    coupling
        .exports
        .iter()
        .map(|export| u64::from(export.mass))
        .sum()
}

fn eroded_total(coupling: &SedimentTransport) -> u64 {
    coupling.eroded_mass
}

/// Encodes one delta and fails the test when the encoder rejects it.
fn encode_ok(delta: &SimulationDelta) -> Option<Vec<u8>> {
    let encoded = encode_delta(delta);
    assert!(
        encoded.is_ok(),
        "encoder must accept an emitted delta, got {:?}",
        encoded.as_ref().err()
    );
    encoded.ok()
}

/// Builds an ecological cell and fails the test when the crate rejects it.
fn eco_cell(biomass: u32, fertility: u16, capacity: u32) -> EcologyCell {
    let cell = EcologyCell::new(biomass, fertility, capacity);
    assert!(
        cell.is_some(),
        "documented ecological cell must be accepted"
    );
    cell.unwrap_or(EcologyCell {
        biomass: 0,
        fertility: 0,
        capacity: 1,
    })
}

#[test]
fn transport_conserves_eroded_mass_exactly() {
    let Some(mut sim) = slope(16_384, 0, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let mut eroded = 0u64;
    let mut deposited = 0u64;
    let mut exported = 0u64;
    for index in 0..5 {
        let report = tick(&mut sim, SLOPE_BUDGET);
        let coupling = coupling_of(&report);
        let washed: u64 = report
            .delta
            .voxel_deltas
            .iter()
            .map(|voxel| u64::from(voxel.removed_mass))
            .sum();
        assert_eq!(
            coupling.eroded_mass, washed,
            "tick {index}: erosion must equal the sum of voxel removals"
        );
        assert_eq!(
            coupling.deposited_mass,
            deposit_total(&coupling),
            "tick {index}: settlement total must match its records"
        );
        assert_eq!(
            coupling.exported_mass,
            export_total(&coupling),
            "tick {index}: export total must match its records"
        );
        // Conservation of the transported mass: nothing is created or lost by
        // the hop walk, because every carried amount is split into one settle
        // plus one remainder.
        assert_eq!(
            eroded_total(&coupling),
            coupling.deposited_mass + coupling.exported_mass,
            "tick {index}: eroded mass must equal settled plus exported mass"
        );
        // The fertility ledger carries the same mass in nutrient units.
        let removed: u64 = coupling
            .nutrients
            .iter()
            .map(|nutrient| u64::from(nutrient.removed))
            .sum();
        let added: u64 = coupling
            .nutrients
            .iter()
            .map(|nutrient| u64::from(nutrient.added))
            .sum();
        assert_eq!(removed, coupling.eroded_mass, "tick {index}: wash-out");
        assert_eq!(added, coupling.deposited_mass, "tick {index}: deposition");
        eroded += coupling.eroded_mass;
        deposited += coupling.deposited_mass;
        exported += coupling.exported_mass;
    }
    assert_eq!(eroded, deposited + exported, "totals over five ticks");
    assert!(eroded > 0, "the fixture must actually erode");
    assert_eq!(deposited, 13, "settled mass over five ticks");
    assert_eq!(exported, 21, "exported mass over five ticks");
}

#[test]
fn first_tick_transport_matches_the_hand_computed_plan() {
    let Some(mut sim) = slope(16_384, 0, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let report = tick(&mut sim, SLOPE_BUDGET);
    let coupling = coupling_of(&report);
    // `c0` holds 400 water and drops 30 units of elevation, so the slope limit
    // of 31 binds before the quarter rule of 100: 31 water leaves `c0`.
    assert_eq!(report.delta.flow_deltas.len(), 1);
    assert_eq!(report.delta.flow_deltas[0].amount, 31);
    // 400 - 31 water is left, and `min(100 mass, 369 / 8, 8, 101)` removes 8.
    assert_eq!(coupling.eroded_mass, 8);
    // 8 * 16384 / 65535 floors to 2 at the first hop, and the remaining 6 has no
    // downhill edge of its own because `c1` routed no water in this tick.
    assert_eq!(coupling.deposited_mass, 2);
    assert_eq!(coupling.exported_mass, 6);
    assert_eq!(coupling.routed_mass, 6);
    assert_eq!(coupling.hops, 1);
    assert_eq!(coupling.deposits.len(), 1);
    assert_eq!(coupling.deposits[0].coord, CellCoord::new(1, 0, 0));
    assert_eq!(coupling.deposits[0].mass, 2);
    assert_eq!(coupling.exports[0].coord, CellCoord::new(1, 0, 0));
    assert_eq!(coupling.exports[0].mass, 6);
}

#[test]
fn deposition_raises_fertility_and_washout_lowers_it() {
    let Some(mut sim) = slope(16_384, 0, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let source = CellCoord::new(0, 0, 0);
    let first = CellCoord::new(1, 0, 0);
    let second = CellCoord::new(2, 0, 0);
    for coord in [source, first, second] {
        sim.ecology.set(coord, eco_cell(0, 1_000, 1_000));
    }
    let report = tick(&mut sim, SLOPE_BUDGET);
    let coupling = coupling_of(&report);
    assert_eq!(coupling.eroded_mass, 8);
    assert_eq!(deposit_total(&coupling), 2);
    // The eroded cell loses fertility, the receiving cell gains it. Both move by
    // exactly one point per transported mass unit.
    assert_eq!(sim.ecology.coordinates(None).len(), 3);
    let washed = sim.ecology.get(source).map(|cell| cell.fertility);
    let received = sim.ecology.get(first).map(|cell| cell.fertility);
    assert_eq!(washed, Some(992), "wash-out must lower fertility");
    assert_eq!(received, Some(1_002), "deposition must raise fertility");
    assert!(
        washed < Some(1_000) && received > Some(1_000),
        "the nutrient direction must be observable in both directions"
    );
}

#[test]
fn cover_reduces_runoff_monotonically_and_repeats_bit_for_bit() {
    let covers = [0u32, 250, 500, 1_000];
    let expected_flow = [1_000u32, 751, 501, 0];
    let expected_retained = [0u64, 999, 1_999, 4_000];
    for (index, biomass) in covers.iter().copied().enumerate() {
        let Some(mut sim) = chute(65_535, biomass, frozen_ecology().unwrap_or_default()) else {
            return;
        };
        let report = tick(&mut sim, SLOPE_BUDGET);
        let coupling = coupling_of(&report);
        assert_eq!(
            report.delta.flow_deltas.len(),
            usize::from(expected_flow[index] > 0),
            "cover {biomass}: only a non-zero runoff may emit a flow record"
        );
        let flow = report
            .delta
            .flow_deltas
            .first()
            .map(|flow| flow.amount)
            .unwrap_or(0);
        assert_eq!(
            flow, expected_flow[index],
            "cover {biomass} must reduce runoff to the documented amount"
        );
        assert_eq!(
            coupling.retained_water, expected_retained[index],
            "cover {biomass} must retain the documented water"
        );
        // Water is conserved: retained water stays at the source cell.
        let total = sim.hydrology.water_at(CellCoord::new(0, 0, 0))
            + sim.hydrology.water_at(CellCoord::new(1, 0, 0));
        assert_eq!(total, 4_000, "cover {biomass} must not consume water");
    }
    let Some(mut left) = chute(65_535, 500, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let Some(mut right) = chute(65_535, 500, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    for _ in 0..3 {
        assert_eq!(
            tick(&mut left, SLOPE_BUDGET),
            tick(&mut right, SLOPE_BUDGET),
            "identical inputs must produce identical reports"
        );
    }
    assert_eq!(
        left, right,
        "identical inputs must produce identical worlds"
    );
}

#[test]
fn feedback_loop_is_delayed_one_tick_and_bounded() {
    let Some(mut sim) = chute(65_535, 0, growing_ecology().unwrap_or_default()) else {
        return;
    };
    let source = CellCoord::new(0, 0, 0);
    let mut previous_cover = sim.ecology.cover_at(source);
    let mut previous_flow = u32::MAX;
    for index in 0..10 {
        let water_before = sim.hydrology.water_at(source);
        let report = tick(&mut sim, SLOPE_BUDGET);
        let coupling = coupling_of(&report);
        let flow = report
            .delta
            .flow_deltas
            .first()
            .map(|flow| flow.amount)
            .unwrap_or(0);
        let cover = sim.ecology.cover_at(source);
        // Routing happened before the ecology phase, so the runoff of this tick
        // can only depend on the cover stored by the previous tick.
        assert!(
            coupling.deposited_mass <= coupling.eroded_mass,
            "tick {index}: settled mass cannot exceed eroded mass"
        );
        assert!(
            flow <= water_before,
            "tick {index}: runoff cannot exceed stored water"
        );
        assert!(
            flow <= previous_flow,
            "tick {index}: cover growth must not increase runoff"
        );
        assert!(
            cover >= previous_cover,
            "tick {index}: deposition must not reduce cover"
        );
        assert!(
            flow <= 4_000,
            "tick {index}: the delayed loop must stay bounded"
        );
        previous_cover = cover;
        previous_flow = flow;
    }
    // The closed loop is the reason the first tick uses the initial, zero cover.
    let Some(mut fresh) = chute(65_535, 0, growing_ecology().unwrap_or_default()) else {
        return;
    };
    let first = tick(&mut fresh, SLOPE_BUDGET);
    assert_eq!(
        first.delta.flow_deltas.first().map(|flow| flow.amount),
        Some(1_000),
        "the first tick must route the uncovered quarter amount"
    );
    assert!(
        fresh.ecology.cover_at(source) > 0,
        "the first tick must already grow cover at the end of the tick"
    );
    // That same cover would have retained water had it been visible to the
    // routing phase of tick one, which is exactly the feedback the delay forbids.
    assert!(
        retained_water(4_000, fresh.ecology.cover_at(source), 65_535) > 0,
        "the delay must be the only reason tick one routes the uncovered amount"
    );
}

#[test]
fn transport_budget_rejects_the_tick_and_restores_state() {
    let Some(mut sim) = slope(16_384, 32_768, growing_ecology().unwrap_or_default()) else {
        return;
    };
    let required = coupling_of(&tick(&mut sim, SLOPE_BUDGET)).required_units;
    assert!(required > 0, "the transport phase must need admission");
    // One voxel record (work 1), one hop (work 1), one deposit, one export and
    // two nutrient rows (records 4) is the hand-computed first-tick charge.
    assert_eq!(required, 6, "first tick transport charge");
    for limit in [required.saturating_sub(1), 0] {
        let Some(mut rejected) = slope(16_384, 32_768, growing_ecology().unwrap_or_default())
        else {
            return;
        };
        let snapshot = rejected.clone();
        let result = rejected.step(TickBudget::with_sediment_units(64, 64, 16, limit));
        assert_eq!(
            result.err(),
            Some(SimulationError::SedimentBudgetExceeded { required, limit }),
            "limit {limit} must be rejected before any state change"
        );
        assert_eq!(rejected, snapshot, "a rejected tick must not mutate state");
    }
    let Some(mut admitted) = slope(16_384, 32_768, growing_ecology().unwrap_or_default()) else {
        return;
    };
    let report = admitted.step(TickBudget::with_sediment_units(64, 64, 16, required));
    assert!(
        report.is_ok(),
        "the exact requirement must be admitted, got {:?}",
        report.as_ref().err()
    );
    assert_eq!(
        report
            .map(|report| report.budget.sediment_units)
            .unwrap_or(0),
        required,
        "admitted units must be observable in the budget usage"
    );
}

#[test]
fn coupling_ticks_replay_and_reverse_exactly() {
    let Some(ecology) = growing_ecology() else {
        return;
    };
    let Some(mut sim) = slope(16_384, 32_768, ecology) else {
        return;
    };
    let Some(mut replayed) = slope(16_384, 32_768, ecology) else {
        return;
    };
    let initial = replayed.clone();
    let mut reports = Vec::new();
    for _ in 0..3 {
        reports.push(tick(&mut sim, SLOPE_BUDGET));
    }
    for report in &reports {
        let applied = replayed.apply_delta(&report.delta);
        assert!(
            applied.is_ok(),
            "replay must accept the emitted delta, got {:?}",
            applied.err()
        );
    }
    assert_eq!(
        replayed, sim,
        "replay must reproduce water, voxels, biomass, and fertility"
    );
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

#[test]
fn coupling_delta_codec_round_trip_is_stable_and_fails_closed() {
    let Some(mut sim) = slope(16_384, 0, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let report = tick(&mut sim, SLOPE_BUDGET);
    let Some(encoded) = encode_ok(&report.delta) else {
        return;
    };
    let decoded = decode_delta(&encoded);
    assert!(
        decoded.is_ok(),
        "decoder must accept its own stream, got {:?}",
        decoded.as_ref().err()
    );
    let Some(decoded) = decoded.ok() else {
        return;
    };
    assert_eq!(
        decoded, report.delta,
        "round trip must preserve every record"
    );
    let Some(again) = encode_ok(&decoded) else {
        return;
    };
    assert_eq!(again, encoded, "re-encoding must be byte-identical");
    // Byte 4 starts the little-endian stream version. A future version must be
    // rejected instead of being decoded with the current record layout.
    let mut tampered = encoded;
    tampered[4] = tampered[4].wrapping_add(1);
    assert_eq!(
        decode_delta(&tampered).err(),
        Some(CodecError::UnsupportedVersion),
        "an unknown stream version must fail closed"
    );
}

#[test]
fn coupling_dirty_regions_cover_the_transport_cells() {
    let Some(mut sim) = slope(16_384, 0, frozen_ecology().unwrap_or_default()) else {
        return;
    };
    let report = tick(&mut sim, SLOPE_BUDGET);
    let coupling = coupling_of(&report);
    assert!(coupling.deposits.len() + coupling.exports.len() > 0);
    for deposit in &coupling.deposits {
        let covered = report
            .dirty_regions
            .iter()
            .any(|dirty| dirty.region.contains(deposit.coord));
        assert!(
            covered,
            "deposition at {:?} must be inside a dirty region",
            deposit.coord
        );
    }
    assert!(
        !report.dirty_regions.is_empty(),
        "a coupled tick must report the touched regions"
    );
}
