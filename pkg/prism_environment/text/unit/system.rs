//! Authored topology: what the weather is allowed to become.

use alloc::vec::Vec;

use crate::command::{apply, Command};
use crate::driver::Driver;
use crate::hash::state_digest;
use crate::machine::WeatherMachine;
use crate::profile::{BUILTIN, PROFILE_RAIN};
use crate::state::EnvironmentState;
use crate::system::{
    validate_system, SystemError, SystemTable, WeatherSystem, HAZARD_BITS, HAZARD_LIGHTNING,
    SYSTEM_MAX, SYSTEM_MAX_ID, SYSTEM_MAX_SUCCESSORS,
};

fn system(id: u16, profile_id: u16) -> WeatherSystem {
    let mut s = WeatherSystem::new(id, BUILTIN[profile_id as usize]);
    s.profile.id = id;
    s
}

/// `BlendTo` for an authored id: `Command::blend_to` only accepts built-ins.
fn blend(table: &SystemTable, id: u16) -> Command {
    Command::BlendTo {
        target: table.find(id).expect("system exists").profile,
        duration_ms: 20_000,
        easing: 1,
    }
}

#[test]
fn a_system_may_not_reuse_a_builtin_id() {
    let mut table = SystemTable::new();
    assert_eq!(
        table.push(system(PROFILE_RAIN, 2)),
        Err(SystemError::ReservedId)
    );
    assert_eq!(
        table.push(system(SYSTEM_MAX_ID + 1, 2)),
        Err(SystemError::IdOutOfRange)
    );
    assert_eq!(table.len(), 0);
}

#[test]
fn structural_ranges_are_enforced() {
    let mut s = system(10, 2);
    s.dwell_min = 0;
    assert_eq!(validate_system(&s), Err(SystemError::BadDwell));

    let mut s = system(10, 2);
    s.dwell_min = 9_000;
    s.dwell_max = 1_000;
    assert_eq!(validate_system(&s), Err(SystemError::BadDwell));

    let mut s = system(10, 2);
    s.blend_min_ms = 1_000; // below MIN_BLEND_MS
    assert_eq!(validate_system(&s), Err(SystemError::BadBlend));

    let mut s = system(10, 2);
    s.blend_max_ms = 700_000; // above MAX_BLEND_MS (600 s)
    assert_eq!(validate_system(&s), Err(SystemError::BadBlend));

    let mut s = system(10, 2);
    s.hazards = HAZARD_BITS | 0x80;
    assert_eq!(validate_system(&s), Err(SystemError::BadHazard));

    let mut s = system(10, 2);
    s.successor_count = SYSTEM_MAX_SUCCESSORS as u8 + 1;
    assert_eq!(validate_system(&s), Err(SystemError::TooManySuccessors));
}

#[test]
fn duplicate_ids_are_rejected_and_the_table_is_unchanged() {
    let mut table = SystemTable::new();
    table.push(system(10, 2)).expect("first");
    assert_eq!(table.push(system(10, 1)), Err(SystemError::DuplicateId));
    assert_eq!(table.len(), 1);
}

#[test]
fn a_table_may_not_be_full_beyond_its_capacity() {
    let mut table = SystemTable::new();
    for i in 0..SYSTEM_MAX {
        table.push(system(100 + i as u16, 1)).expect("push");
    }
    assert_eq!(table.push(system(999, 1)), Err(SystemError::TableFull));
}

#[test]
fn dangling_and_self_successors_are_rejected() {
    let mut table = SystemTable::new();
    let mut a = system(10, 2);
    a.successors[0] = 999; // not in the table
    a.successor_count = 1;
    table.push(a).expect("a");
    assert_eq!(table.validate_edges(), Err(SystemError::UnknownSuccessor));

    let mut table = SystemTable::new();
    let mut a = system(10, 2);
    a.successors[0] = 10; // itself
    a.successor_count = 1;
    table.push(a).expect("a");
    assert_eq!(table.validate_edges(), Err(SystemError::SelfSuccessor));
}

#[test]
fn the_machine_walks_only_declared_edges() {
    // A two-system world: rain <-> fog-bank. Clear sky is not in the table, so
    // the machine must first be taken to rain by an explicit command.
    let mut table = SystemTable::new();
    let mut rain = system(10, 2);
    rain.successors = [11, 0, 0, 0];
    rain.successor_count = 1;
    rain.dwell_min = 200;
    rain.dwell_max = 400;
    let mut fog = system(11, 1);
    fog.successors = [10, 0, 0, 0];
    fog.successor_count = 1;
    fog.hazards = HAZARD_LIGHTNING;
    table.push(rain).expect("rain");
    table.push(fog).expect("fog");
    table.validate_edges().expect("edges");

    let mut state = EnvironmentState::new(5);
    apply(&mut state, blend(&table, 10)).expect("apply");
    let mut machine = WeatherMachine::new(11);

    let mut seen = Vec::new();
    for _ in 0..100_000 {
        if let Some(cmd) = machine.tick_with(&state, Some(&table)) {
            if let Command::BlendTo {
                target,
                duration_ms,
                ..
            } = cmd
            {
                assert_eq!(duration_ms % 500, 0);
                assert!(
                    target.id == 10 || target.id == 11,
                    "left the topology: {}",
                    target.id
                );
                seen.push(target.id);
            }
            apply(&mut state, cmd).expect("proposal applies");
        }
        state.tick();
    }
    assert!(!seen.is_empty(), "the machine never moved");
    assert!(seen.iter().all(|&id| id == 10 || id == 11));
}

#[test]
fn settling_a_blend_records_which_system_we_arrived_in() {
    let mut table = SystemTable::new();
    table.push(system(10, 2)).expect("rain");
    let mut state = EnvironmentState::new(9);
    assert_eq!(state.weather.system_id, 0);
    apply(&mut state, blend(&table, 10)).expect("apply");
    for _ in 0..1_000 {
        state.tick();
    }
    assert!(!state.transition.is_active(), "the blend must settle");
    assert_eq!(state.weather.system_id, 10);
}

#[test]
fn a_table_without_edges_proposes_nothing() {
    let mut table = SystemTable::new();
    table.push(system(10, 2)).expect("rain");
    let mut state = EnvironmentState::new(5);
    apply(&mut state, blend(&table, 10)).expect("apply");
    let mut machine = WeatherMachine::new(3);
    for _ in 0..50_000 {
        assert!(machine.tick_with(&state, Some(&table)).is_none());
        state.tick();
    }
    assert_eq!(machine.decisions(), 0);
}

#[test]
fn the_table_digest_notices_any_edit() {
    let mut a = SystemTable::new();
    a.push(system(10, 2)).expect("rain");
    let mut b = SystemTable::new();
    let mut second = system(10, 2);
    second.hazards = HAZARD_LIGHTNING;
    b.push(second).expect("rain");
    assert_ne!(a.digest(), b.digest());

    let mut c = SystemTable::new();
    let mut third = system(10, 2);
    third.profile.coverage = third.profile.coverage.wrapping_add(1);
    c.push(third).expect("rain");
    assert_ne!(a.digest(), c.digest());
}

#[test]
fn a_driver_with_a_table_is_deterministic() {
    let mut table = SystemTable::new();
    let mut rain = system(10, 2);
    rain.successors = [11, 0, 0, 0];
    rain.successor_count = 1;
    rain.dwell_min = 150;
    rain.dwell_max = 300;
    let mut fog = system(11, 1);
    fog.successors = [10, 0, 0, 0];
    fog.successor_count = 1;
    table.push(rain).expect("rain");
    table.push(fog).expect("fog");

    let run = || {
        let mut d = Driver::new(0x5151);
        d.set_system_table(table).expect("table");
        d.apply(blend(&table, 10)).expect("apply");
        for _ in 0..30_000 {
            d.tick();
        }
        state_digest(d.state())
    };
    assert_eq!(run(), run());
}

#[test]
fn a_driver_refuses_a_table_with_dangling_edges() {
    let mut table = SystemTable::new();
    let mut a = system(10, 2);
    a.successors[0] = 77;
    a.successor_count = 1;
    table.push(a).expect("a");
    let mut d = Driver::new(1);
    assert_eq!(
        d.set_system_table(table),
        Err(SystemError::UnknownSuccessor)
    );
}
