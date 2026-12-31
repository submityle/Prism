//! The degradation ladder: it may spend the view, never the truth.

use alloc::vec::Vec;

use crate::command::{ApplyError, Command};
use crate::driver::Driver;
use crate::hash::state_digest;
use crate::health::{
    Health, LEVEL_MAX, LEVEL_MIN, LIMITS, OVER_WINDOW_TICKS, SETTLE_TICKS, SLOW_TICK_MULTIPLE,
    UNDER_WINDOW_TICKS, UPGRADE_WINDOWS,
};

const BUDGET: u32 = 1_000;

fn overloaded() -> u32 {
    BUDGET + BUDGET / 5 // 1200 µs: over 1100 ‰
}

fn comfortable() -> u32 {
    BUDGET / 2 // 500 µs: under 850 ‰
}

fn feed(h: &mut Health, from: u64, count: u64, cost: u32) -> Vec<u64> {
    let mut events = Vec::new();
    for i in 0..count {
        let tick = from + i;
        if let Some(e) = h.observe(tick, cost, BUDGET) {
            assert_eq!(e.tick, tick);
            events.push(tick);
        }
    }
    events
}

#[test]
fn a_fresh_ladder_is_level_zero_with_full_limits() {
    let h = Health::new();
    assert_eq!(h.level(), LEVEL_MIN);
    assert_eq!(h.limits(), LIMITS[0]);
    assert!(!h.is_tainted());
    assert_eq!(h.changes(), 0);
}

#[test]
fn sustained_overload_degrades_exactly_once_per_window() {
    let mut h = Health::new();
    // One sample short of the window: no change yet.
    assert!(feed(&mut h, 0, u64::from(OVER_WINDOW_TICKS) - 1, overloaded()).is_empty());
    assert_eq!(h.level(), 0);

    let events = feed(&mut h, u64::from(OVER_WINDOW_TICKS) - 1, 1, overloaded());
    assert_eq!(events.len(), 1);
    assert_eq!(h.level(), 1);
    assert_eq!(h.changes(), 1);

    // Still overloaded right after the change: the settle window suppresses a
    // second step, so a single bad second cannot drop four tiers.
    let events = feed(
        &mut h,
        u64::from(OVER_WINDOW_TICKS),
        SETTLE_TICKS,
        overloaded(),
    );
    assert!(
        events.is_empty(),
        "must not chain downgrades inside the settle window"
    );
}

#[test]
fn oscillating_load_does_not_flap() {
    let mut h = Health::new();
    let mut level_changes = 0;
    for i in 0..2_000u64 {
        let cost = if i % 2 == 0 {
            overloaded()
        } else {
            comfortable()
        };
        if h.observe(i, cost, BUDGET).is_some() {
            level_changes += 1;
        }
    }
    assert_eq!(
        level_changes, 0,
        "alternating samples must never move the ladder"
    );
    assert_eq!(h.level(), 0);
}

#[test]
fn recovery_needs_two_windows_and_is_slower_than_degrading() {
    let mut h = Health::new();
    h.observe(0, overloaded(), BUDGET);
    feed(&mut h, 0, u64::from(OVER_WINDOW_TICKS), overloaded());
    assert_eq!(h.level(), 1);

    // One full window of headroom is not enough (needs UPGRADE_WINDOWS).
    let mut tick = u64::from(OVER_WINDOW_TICKS) + SETTLE_TICKS;
    assert!(feed(&mut h, tick, u64::from(UNDER_WINDOW_TICKS), comfortable()).is_empty());
    tick += u64::from(UNDER_WINDOW_TICKS);
    assert_eq!(h.level(), 1);
    assert_eq!(UPGRADE_WINDOWS, 2);

    let events = feed(&mut h, tick, u64::from(UNDER_WINDOW_TICKS), comfortable());
    assert_eq!(events.len(), 1, "second window restores one level");
    assert_eq!(h.level(), 0);
}

#[test]
fn the_level_never_leaves_its_range() {
    let mut h = Health::new();
    let mut tick = 0;
    for _ in 0..12 {
        feed(
            &mut h,
            tick,
            u64::from(OVER_WINDOW_TICKS) + SETTLE_TICKS,
            overloaded(),
        );
        tick += u64::from(OVER_WINDOW_TICKS) + SETTLE_TICKS;
    }
    assert_eq!(h.level(), LEVEL_MAX);

    for _ in 0..12 {
        feed(
            &mut h,
            tick,
            u64::from(UNDER_WINDOW_TICKS) * 3,
            comfortable(),
        );
        tick += u64::from(UNDER_WINDOW_TICKS) * 3;
    }
    assert_eq!(h.level(), LEVEL_MIN);
    assert_eq!(h.limits(), LIMITS[0]);
}

#[test]
fn limits_only_get_cheaper_as_the_level_rises() {
    for pair in LIMITS.windows(2) {
        assert!(pair[1].map_res <= pair[0].map_res);
        assert!(pair[1].shadow_permille <= pair[0].shadow_permille);
        assert!(pair[1].regions <= pair[0].regions);
        assert!(pair[1].precip_permille <= pair[0].precip_permille);
        assert!(pair[1].map_hz <= pair[0].map_hz);
        // Booleans may only go from true to false.
        assert!(!pair[1].advanced_clouds || pair[0].advanced_clouds);
        assert!(!pair[1].raymarched_clouds || pair[0].raymarched_clouds);
    }
}

#[test]
fn a_slow_tick_is_counted_but_does_not_move_the_ladder_by_itself() {
    let mut h = Health::new();
    let slow = BUDGET * SLOW_TICK_MULTIPLE;
    assert!(h.observe(0, slow, BUDGET).is_none());
    assert_eq!(h.slow_ticks(), 1);
    assert_eq!(h.level(), 0, "one 3x tick is a symptom, not a verdict");
    assert!(h.observe(1, slow, BUDGET).is_none());
    assert_eq!(h.slow_ticks(), 2);
}

#[test]
fn an_undeclared_budget_declines_to_judge() {
    let mut h = Health::new();
    for i in 0..1_000 {
        assert!(h.observe(i, 1_000_000, 0).is_none());
    }
    assert_eq!(h.level(), 0);
}

#[test]
fn the_ladder_is_a_pure_function_of_the_sample_sequence() {
    let seq: [u32; 8] = [500, 1_200, 1_200, 500, 400, 1_300, 600, 900];
    let mut a = Health::new();
    let mut b = Health::new();
    let mut ea = Vec::new();
    let mut eb = Vec::new();
    for i in 0..2_000u64 {
        let cost = seq[(i % 8) as usize];
        if let Some(e) = a.observe(i, cost, BUDGET) {
            ea.push((e.from, e.to, e.tick));
        }
        if let Some(e) = b.observe(i, cost, BUDGET) {
            eb.push((e.from, e.to, e.tick));
        }
    }
    assert_eq!(ea, eb);
    assert_eq!(a.level(), b.level());
}

#[test]
fn degrading_the_view_never_changes_the_truth() {
    // Two drivers on identical command logs, one told its frames always miss
    // the budget, one with headroom: the truth must be byte-identical.
    let mut budget_driver = Driver::new(9);
    let mut fast_driver = Driver::new(9);
    budget_driver
        .apply(Command::blend_to(2, 30_000, 1).expect("rain"))
        .expect("apply");
    fast_driver
        .apply(Command::blend_to(2, 30_000, 1).expect("rain"))
        .expect("apply");

    for tick in 0..2_000u64 {
        budget_driver.tick();
        fast_driver.tick();
        budget_driver.observe_cost(tick, BUDGET * 2, BUDGET);
        fast_driver.observe_cost(tick, BUDGET / 4, BUDGET);
    }
    assert!(budget_driver.health().level() > fast_driver.health().level());
    assert_eq!(
        state_digest(budget_driver.state()),
        state_digest(fast_driver.state())
    );
}

#[test]
fn a_tainted_truth_refuses_commands_until_an_explicit_reset() {
    let mut driver = Driver::new(4);
    driver.mark_good();
    driver.taint();

    assert_eq!(
        driver.apply(Command::SetPaused { paused: true }),
        Err(ApplyError::Tainted)
    );
    assert!(!driver.state().clock.paused, "the refusal wrote nothing");

    driver
        .apply(Command::ResetToLastGood)
        .expect("the only exit from taint");
    assert!(!driver.health().is_tainted());
    driver
        .apply(Command::SetPaused { paused: true })
        .expect("healthy again");
}
