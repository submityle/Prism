//! Lightning that is caused by the storm, not written down by a scenario.

use alloc::vec::Vec;

use crate::command::Command;
use crate::driver::Driver;
use crate::hazard::{Lightning, MIN_INTENSITY_Q16, MIN_STORM_Q16, PEAK_PERMILLE};
use crate::profile::BUILTIN;
use crate::state::{EnvironmentState, RegionState};
use crate::system::{SystemTable, WeatherSystem, HAZARD_LIGHTNING};

fn storm_system(hazards: u8) -> WeatherSystem {
    let mut s = WeatherSystem::new(10, BUILTIN[3]);
    s.profile.id = 10;
    s.profile.storm = 60_000;
    s.hazards = hazards;
    s
}

#[test]
fn without_the_hazard_bit_the_sky_is_quiet() {
    let mut state = EnvironmentState::new(7);
    state.weather.storm = 60_000;
    let mut lightning = Lightning::new(1);
    for _ in 0..100_000 {
        assert!(lightning.step(&state, 0).is_none());
        state.tick();
    }
    assert_eq!(lightning.strikes(), 0);
}

#[test]
fn a_drizzle_does_not_strike_even_with_permission() {
    let mut state = EnvironmentState::new(7);
    state.weather.storm = MIN_STORM_Q16 - 1;
    let mut lightning = Lightning::new(1);
    for _ in 0..100_000 {
        assert!(lightning.step(&state, HAZARD_LIGHTNING).is_none());
        state.tick();
    }
    assert_eq!(lightning.strikes(), 0);
}

#[test]
fn the_strike_rate_follows_the_declared_peak() {
    let mut state = EnvironmentState::new(7);
    state.weather.storm = 60_000;
    let mut lightning = Lightning::new(0xC0FFEE);
    let mut strikes = 0u32;
    // Re-arm the storm: the integrator decays it during the run, and this test
    // is about the rate at full energy, not about the decay curve.
    for _ in 0..100_000 {
        state.weather.storm = 60_000;
        if lightning.step(&state, HAZARD_LIGHTNING).is_some() {
            strikes += 1;
        }
        state.tick();
    }
    // Expected = ticks * PEAK_PERMILLE / 1000 = 400. Allow ±25% for the hash.
    let expected = 100_000 * PEAK_PERMILLE / 1_000;
    assert!(
        strikes > expected * 3 / 4 && strikes < expected * 5 / 4,
        "expected about {expected} strikes, got {strikes}"
    );
    assert_eq!(lightning.strikes(), strikes);
}

#[test]
fn the_same_seed_strikes_the_same_places() {
    let run = || {
        let mut state = EnvironmentState::new(7);
        let mut lightning = Lightning::new(0xBEEF);
        let mut log = Vec::new();
        for tick in 0..20_000u64 {
            state.weather.storm = 60_000;
            if let Some(flash) = lightning.step(&state, HAZARD_LIGHTNING) {
                log.push((
                    tick,
                    flash.strike_x_m,
                    flash.strike_z_m,
                    flash.intensity_q16,
                ));
            }
            state.tick();
        }
        log
    };
    let a = run();
    let b = run();
    assert!(!a.is_empty());
    assert_eq!(a, b);

    let mut other = Lightning::new(0xBEF0);
    let mut state = EnvironmentState::new(7);
    let mut different = 0;
    for _ in 0..20_000 {
        state.weather.storm = 60_000;
        if other.step(&state, HAZARD_LIGHTNING).is_some() {
            different += 1;
        }
        state.tick();
    }
    assert!(different > 0);
}

#[test]
fn a_strike_lands_inside_a_declared_region() {
    let mut state = EnvironmentState::new(7);
    let region = RegionState {
        center_cell: [100, 200],
        radius_m: 500,
        weight: 128,
        ..RegionState::default()
    };
    state.set_region(0, region);
    state.weather.storm = 60_000;

    let mut lightning = Lightning::new(0x1234);
    let centre_x = 100 * i32::from(RegionState::CELL_M);
    let centre_z = 200 * i32::from(RegionState::CELL_M);
    let mut seen = 0;
    for _ in 0..50_000 {
        state.weather.storm = 60_000;
        if let Some(flash) = lightning.step(&state, HAZARD_LIGHTNING) {
            seen += 1;
            assert!((flash.strike_x_m - centre_x).abs() <= 500);
            assert!((flash.strike_z_m - centre_z).abs() <= 500);
            assert!(flash.intensity_q16 >= MIN_INTENSITY_Q16);
            assert!(flash.t_offset_ms < 50);
        }
        state.tick();
    }
    assert!(seen > 0);
}

#[test]
fn the_driver_only_schedules_strikes_where_the_table_allows_them() {
    let build = |hazards: u8| {
        let mut table = SystemTable::new();
        let mut system = storm_system(hazards);
        system.successors[0] = 11;
        system.successor_count = 1;
        let mut calm = WeatherSystem::new(11, BUILTIN[0]);
        calm.profile.id = 11;
        table.push(system).expect("storm");
        table.push(calm).expect("calm");

        let mut d = Driver::new(0x777);
        d.set_system_table(table).expect("table");
        d.enable_hazards(0x777);
        let target = system.profile;
        d.apply(Command::BlendTo {
            target,
            duration_ms: 20_000,
            easing: 1,
        })
        .expect("apply");
        let mut flashes = 0;
        for _ in 0..30_000 {
            if let Some(bundle) = d.tick() {
                flashes += u32::from(bundle.flash_count);
            }
        }
        flashes
    };
    assert!(
        build(HAZARD_LIGHTNING) > 0,
        "permitted system produced no flashes"
    );
    assert_eq!(build(0), 0, "a system without the bit produced flashes");
}
