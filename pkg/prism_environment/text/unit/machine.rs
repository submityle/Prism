//! The seeded weather machine: autonomous evolution, proven deterministic.

extern crate alloc;
use alloc::vec::Vec;

use crate::driver::Driver;
use crate::hash::state_digest;
use crate::machine::{WeatherMachine, MAX_DWELL_TICKS, MIN_DWELL_TICKS};
use crate::profile::{builtin, nearest, PROFILE_CLEAR};
use crate::state::EnvironmentState;
use crate::step::MAX_COVERAGE_STEP;

/// Advance a machine-driven state `ticks` times, returning local observations.
///
/// The rig applies the machine's proposals directly (no `Driver`) so the test
/// can see every proposal, including the ones the command layer would reject.
fn run(seed: u32, ticks: u64) -> (EnvironmentState, WeatherMachine, Vec<(u64, u16)>, u32) {
    let mut state = EnvironmentState::new(seed);
    let mut machine = WeatherMachine::new(seed);
    let mut proposals = Vec::new();
    let mut rejected = 0;
    for _ in 0..ticks {
        if let Some(cmd) = machine.tick(&state) {
            match crate::command::apply(&mut state, cmd) {
                Ok(()) => proposals.push((
                    state.step,
                    match cmd {
                        crate::command::Command::BlendTo { target, .. } => target.id,
                        _ => unreachable!(),
                    },
                )),
                Err(_) => rejected += 1,
            }
        }
        state.tick();
    }
    (state, machine, proposals, rejected)
}

#[test]
fn every_proposal_targets_a_builtin_profile() {
    let (_, _, proposals, rejected) = run(7, 60_000);
    assert!(
        proposals.len() >= 3,
        "machine barely acted: {}",
        proposals.len()
    );
    for (_, target) in &proposals {
        assert!(
            builtin(*target).is_some(),
            "machine proposed unknown profile {target}"
        );
    }
    assert_eq!(rejected, 0, "machine proposals must never be rejected");
}

#[test]
fn the_same_seed_makes_the_same_decisions() {
    let (a, ma, pa, _) = run(42, 40_000);
    let (b, mb, pb, _) = run(42, 40_000);
    assert_eq!(state_digest(&a), state_digest(&b));
    assert_eq!(ma.decisions(), mb.decisions());
    assert_eq!(pa, pb);
    let (_c, _, pc, _) = run(43, 40_000);
    assert_ne!(pa, pc, "different seeds must not make identical choices");
}

#[test]
fn dwell_times_stay_inside_the_declared_bounds() {
    let (_, _, proposals, _) = run(9, 120_000);
    let mut prev = 0u64;
    for (step, _) in &proposals {
        let gap = *step - prev;
        assert!(
            gap >= u64::from(MIN_DWELL_TICKS),
            "decision after only {gap} ticks"
        );
        // Worst case: the full dwell plus a 60 s blend (1200 ticks at 20 Hz)
        // and the tick on which the blend finishes.
        assert!(
            gap <= u64::from(MAX_DWELL_TICKS) + 1_300,
            "decision after {gap} ticks"
        );
        prev = *step;
    }
}

#[test]
fn the_weather_actually_changes_and_never_jumps() {
    let mut state = EnvironmentState::new(5);
    let mut machine = WeatherMachine::new(5);
    let mut seen = [false; 4];
    let mut prev_cov = state.weather.coverage;
    let mut changes = 0u32;
    for _ in 0..200_000 {
        if let Some(cmd) = machine.tick(&state) {
            crate::command::apply(&mut state, cmd).expect("proposal");
            changes += 1;
        }
        state.tick();
        let cov = state.weather.coverage;
        let delta = cov.abs_diff(prev_cov);
        assert!(delta <= MAX_COVERAGE_STEP, "coverage jumped by {delta}");
        if delta > 0 {
            prev_cov = cov;
        }
        seen[nearest(&state.weather) as usize] = true;
    }
    assert!(changes >= 3, "only {changes} weather changes in 200k ticks");
    let distinct = seen.iter().filter(|s| **s).count();
    assert!(
        distinct >= 3,
        "only {distinct} distinct weather states observed"
    );
}

#[test]
fn the_machine_yields_while_a_blend_is_running() {
    let mut state = EnvironmentState::new(1);
    let mut machine = WeatherMachine::new(1);
    let mut first = None;
    for _ in 0..MIN_DWELL_TICKS + 4 {
        if let Some(cmd) = machine.tick(&state) {
            crate::command::apply(&mut state, cmd).expect("proposal");
            first = Some(());
            break;
        }
        state.tick();
    }
    assert!(first.is_some(), "machine never acted");
    assert!(state.transition.is_active());
    for _ in 0..30 {
        assert!(
            machine.tick(&state).is_none(),
            "machine acted during a blend"
        );
        state.tick();
    }
}

#[test]
fn a_driver_with_the_machine_stays_replayable() {
    // The machine's decisions enter through the command log, so two drivers with
    // the same seed must stay bit-identical; if the machine ever wrote truth
    // directly this would drift.
    let mut a = Driver::new(21);
    let mut b = Driver::new(21);
    a.enable_weather_machine(21);
    b.enable_weather_machine(21);
    for _ in 0..30_000 {
        a.tick();
        b.tick();
    }
    assert_eq!(state_digest(a.state()), state_digest(b.state()));
    assert!(
        a.state().transition.to != a.state().transition.from
            || a.state().weather.coverage != PROFILE_CLEAR
    );
}
