//! Budget guards: coarse, deliberately generous bounds that only catch a
//! catastrophic regression (allocation, float, sorting, an accidental copy of
//! the state per tick), never a normal machine-speed difference.
//!
//! Why a test and not a benchmark: `cargo test` runs everywhere, benchmarks do
//! not (this repo's `bench_check` only *compiles* benches). A threshold of
//! 20 000 ns/tick is 2 500× the measured 8 ns on an M2 and still 5× below the
//! design budget of 0.10 ms — if it ever trips, something structural broke.

use std::time::Instant;

use crate::driver::Driver;
use crate::state::EnvironmentState;

/// Measured reference (M2, Apple M2, release): 7.8–8.6 ns/tick median.
/// The guard is at 20 µs/tick, i.e. ~2 400× headroom.
const TICK_GUARD_NS: u128 = 20_000;
const GUARD_TICKS: u64 = 50_000;

#[test]
fn truth_tick_stays_within_the_design_budget() {
    let mut state = EnvironmentState::new(17);
    state.set_weather(40_000, 30_000);

    // Warm up so first-touch page faults and branch predictors do not count.
    for _ in 0..1_000 {
        state.tick();
    }

    let start = Instant::now();
    for _ in 0..GUARD_TICKS {
        state.tick();
    }
    let per_tick = start.elapsed().as_nanos() / u128::from(GUARD_TICKS);
    assert!(
        per_tick < TICK_GUARD_NS,
        "truth tick took {per_tick} ns/tick, guard is {TICK_GUARD_NS} ns/tick"
    );
}

#[test]
fn publish_path_stays_within_the_design_budget() {
    // 20 Hz truth → 60 Hz view means at most one encode per 3 ticks; measure the
    // whole publish loop (tick + occasional encode) rather than the encoder in
    // isolation, because that is what a server actually pays.
    let mut driver = Driver::new(17);
    for _ in 0..3_000 {
        let _ = driver.tick();
    }

    let start = Instant::now();
    let mut frames = 0u64;
    for _ in 0..GUARD_TICKS {
        if driver.tick().is_some() {
            frames += 1;
        }
    }
    let elapsed = start.elapsed().as_nanos();
    let per_frame = elapsed / u128::from(frames.max(1));
    assert!(
        per_frame < TICK_GUARD_NS,
        "driver tick+encode took {per_frame} ns/frame, guard is {TICK_GUARD_NS} ns/frame"
    );
    assert_eq!(frames, GUARD_TICKS / 3, "publish cadence must stay 1-in-3");
}
