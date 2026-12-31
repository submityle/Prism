//! Executable evidence for point resolution and the surface integrator.
//!
//! These are the two places the design makes numeric promises: `resolve_at` must
//! be the single answer for "weather here", and the integrator must not sit on a
//! rounding floor. Both are cheap to test and expensive to debug in a match.

use super::*;

fn with_region(weight: Q16) -> EnvironmentState {
    let mut state = EnvironmentState::new(11);
    state.set_weather(4_000, 0);
    state.regions[0] = RegionState {
        center_cell: [0, 0],
        radius_m: 800,
        blend_m: 0,
        coverage: 60_000,
        precip: 50_000,
        temp_offset_q8: 0,
        flags: 0,
        weight,
    };
    state
}

#[test]
fn resolve_at_is_exactly_the_global_weather_far_from_regions() {
    let state = EnvironmentState::new(3);
    let far = state.resolve_at(100_000, -100_000);
    assert_eq!(far.coverage, state.weather.coverage);
    assert_eq!(far.precip, state.weather.precip);
    assert_eq!(far.wind_q8, state.weather.wind);
}

#[test]
fn resolve_at_blends_toward_the_region_at_the_centre() {
    let state = with_region(u16::MAX);
    let centre = state.resolve_at(0, 0);
    assert!(centre.coverage > state.weather.coverage);
    assert_eq!(centre.coverage, 60_000);
    // The falloff is quantised to 1/256, so the last few metres before the rim
    // carry no influence at all; sample where the weight is still resolvable.
    let mid = state.resolve_at(400, 0);
    let edge = state.resolve_at(700, 0);
    assert!(mid.coverage > state.weather.coverage);
    assert!(mid.coverage < centre.coverage);
    assert!(edge.coverage >= state.weather.coverage);
    assert!(edge.coverage <= mid.coverage);
    let outside = state.resolve_at(801, 0);
    assert_eq!(outside.coverage, state.weather.coverage);
}

#[test]
fn resolve_at_is_independent_of_region_count_elsewhere() {
    // Adding a far-away region must not change the weather under the player.
    let single = with_region(u16::MAX);
    let mut added = single;
    added.regions[5] = RegionState {
        center_cell: [500, 500],
        radius_m: 400,
        blend_m: 0,
        coverage: 0,
        precip: 0,
        temp_offset_q8: 0,
        flags: 0,
        weight: u16::MAX,
    };
    assert_eq!(
        single.resolve_at(0, 0),
        added.resolve_at(0, 0),
        "a remote region leaked into the local blend"
    );
}

#[test]
fn resolve_at_is_deterministic_and_hashable() {
    let state = with_region(32_000);
    let a = state.resolve_at(120, -60);
    let b = state.resolve_at(120, -60);
    assert_eq!(a, b);
}

#[test]
fn wetness_rises_under_rain_and_decays_to_zero_without_it() {
    let mut state = EnvironmentState::new(4);
    state.set_weather(32_768, 32_768); // coverage 0.5, precip 0.5
    for _ in 0..1200 {
        state.tick(); // 60 s at 20 Hz
    }
    assert!(
        state.wetness_milli() >= 300,
        "A3: 60 s of moderate rain must reach +0.3, got {}",
        state.wetness_milli()
    );

    state.set_weather(0, 0);
    let mut previous = state.wetness_milli();
    for _ in 0..1200 {
        state.tick();
        assert!(state.wetness_milli() <= previous, "wetness must not rise");
        previous = state.wetness_milli();
    }
    assert_eq!(state.wetness_milli(), 0, "V17: wetness must not stick");
}

#[test]
fn snow_accumulates_when_freezing_and_melts_above_zero() {
    let mut state = EnvironmentState::new(5);
    state.set_temp_q16(-5 << 16);
    state.set_weather(60_000, 40_000);
    for _ in 0..6000 {
        state.tick(); // 5 minutes
    }
    assert!(
        state.surface.snow_depth_mm() >= 8,
        "A4: 5 min of snow must reach 8 mm, got {}",
        state.surface.snow_depth_mm()
    );
    let peak = state.surface.snow_depth_mm();
    state.set_weather(0, 0);
    state.set_temp_q16(8 << 16);
    for _ in 0..1200 {
        state.tick(); // 60 s of melt
    }
    assert!(
        state.surface.snow_depth_mm() + 2 <= peak,
        "A4: an hour of thaw must remove at least 2 mm"
    );
}

#[test]
fn ice_needs_wet_cold_and_leaves_when_wet_ends() {
    let mut state = EnvironmentState::new(6);
    state.set_temp_q16(-8 << 16);
    state.set_weather(50_000, 60_000);
    for _ in 0..6000 {
        state.tick();
    }
    assert!(state.surface.ice_milli > 0, "ice never formed");
    state.set_weather(0, 0);
    state.set_temp_q16(2 << 16);
    for _ in 0..6000 {
        state.tick();
    }
    assert_eq!(state.surface.ice_milli, 0, "ice never melted back");
}

#[test]
fn the_clock_carries_into_the_next_day_at_any_scale() {
    let mut state = EnvironmentState::new(7);
    state.clock.tod_ms = DAY_MS - 400;
    state.clock.scale_q8 = 256 * 16; // 16x
    state.tick(); // 800 ms of game time crosses midnight
    assert_eq!(state.clock.day, 1);
    assert!(state.clock.tod_ms < 1000);
    for _ in 0..10_000 {
        state.tick();
    }
    assert!(state.clock.tod_ms < DAY_MS);
}

#[test]
fn tick_is_reproducible_from_the_same_state() {
    let mut a = EnvironmentState::new(99);
    a.set_weather(30_000, 25_000);
    let mut b = a;
    for _ in 0..5000 {
        a.tick();
    }
    for _ in 0..5000 {
        b.tick();
    }
    assert_eq!(a, b);
    assert_eq!(a.step, 5000);
    assert_eq!(a.surface, b.surface);
}

#[test]
fn visibility_drops_with_precipitation() {
    let clear = visibility_m(20_000, 0);
    let heavy = visibility_m(20_000, 60_000);
    assert!(heavy < clear);
    assert!(heavy >= 50);
}

#[test]
fn sun_path_is_sane_over_one_day() {
    let noon = sun::elevation_tenths(12 * 3_600_000);
    let midnight = sun::elevation_tenths(0);
    assert!(noon > 400, "noon sun must be high, got {noon}");
    assert!(
        midnight < -400,
        "midnight sun must be below, got {midnight}"
    );
    let (elev, azim) = sun::sun(6 * 3_600_000);
    assert!(elev.abs() <= 200);
    assert!(azim < 3600);
}
