//! The loaded-profile table: content may add weather, never shadow a built-in.

use crate::command::{apply, ApplyError, Command, MIN_BLEND_MS};
use crate::profile::{
    builtin, resolve, validate_profile, Profile, ProfileError, ProfileTable, BUILTIN_COUNT,
    MAX_PROFILE_ID, PROFILE_CLEAR, PROFILE_MAX, PROFILE_RAIN,
};
use crate::state::EnvironmentState;

fn authored(id: u16) -> Profile {
    Profile {
        id,
        coverage: 52_000,
        precip: 9_000,
        cloud_type: 2,
        wind: [-512, 1024],
        temp_c_q16: 3 << 16,
        humidity: 58_000,
        storm: 7_000,
    }
}

#[test]
fn a_built_in_id_cannot_be_shadowed() {
    let mut table = ProfileTable::new();
    let mut p = authored(0);
    p.id = PROFILE_CLEAR;
    assert_eq!(table.push(p), Err(ProfileError::ReservedId));
    assert_eq!(table.len(), 0);
    // Resolution still returns the built-in, so shipped content can never make
    // "clear sky" mean something else after a patch.
    assert_eq!(
        resolve(PROFILE_CLEAR, &table).unwrap().coverage,
        builtin(PROFILE_CLEAR).unwrap().coverage
    );
}

#[test]
fn duplicate_and_out_of_range_profiles_are_refused() {
    let mut table = ProfileTable::new();
    table.push(authored(10)).expect("first");
    assert_eq!(table.push(authored(10)), Err(ProfileError::DuplicateId));

    let mut bad_cloud = authored(11);
    bad_cloud.cloud_type = 4;
    assert_eq!(table.push(bad_cloud), Err(ProfileError::OutOfRange));

    let mut bad_temp = authored(12);
    bad_temp.temp_c_q16 = 61 << 16;
    assert_eq!(table.push(bad_temp), Err(ProfileError::OutOfRange));

    let mut bad_wind = authored(13);
    bad_wind.wind = [0, 10_241];
    assert_eq!(table.push(bad_wind), Err(ProfileError::OutOfRange));

    assert_eq!(table.len(), 1, "a rejected push must not consume a slot");
}

#[test]
fn the_table_is_bounded_and_ids_are_bounded() {
    let mut table = ProfileTable::new();
    for i in 0..PROFILE_MAX {
        table
            .push(authored(BUILTIN_COUNT + i as u16))
            .expect("room");
    }
    assert_eq!(table.len(), PROFILE_MAX);
    assert_eq!(
        table.push(authored(BUILTIN_COUNT + PROFILE_MAX as u16)),
        Err(ProfileError::TableFull)
    );

    let mut huge = authored(MAX_PROFILE_ID + 1);
    huge.id = MAX_PROFILE_ID + 1;
    assert_eq!(validate_profile(&huge), Err(ProfileError::ReservedId));
}

#[test]
fn removal_keeps_the_table_compacted() {
    let mut table = ProfileTable::new();
    table.push(authored(20)).expect("a");
    table.push(authored(21)).expect("b");
    table.push(authored(22)).expect("c");
    table.remove(21).expect("removable");
    assert_eq!(table.len(), 2);
    assert!(table.loaded(21).is_none());
    assert!(table.loaded(22).is_some(), "tail must shift down, not drop");
    assert_eq!(table.remove(99), Err(ProfileError::OutOfRange));
}

#[test]
fn table_digest_changes_with_content_so_a_replay_can_check_its_profiles() {
    let mut a = ProfileTable::new();
    let mut b = ProfileTable::new();
    a.push(authored(30)).expect("a");
    b.push(authored(30)).expect("b");
    assert_eq!(a.digest(), b.digest());

    b.remove(30).expect("remove");
    b.push({
        let mut p = authored(30);
        p.precip += 1;
        p
    })
    .expect("push");
    assert_ne!(a.digest(), b.digest(), "1 LSB of content must be visible");
}

#[test]
fn an_authored_profile_can_be_a_blend_target_and_the_truth_stores_it() {
    let mut table = ProfileTable::new();
    table.push(authored(40)).expect("push");
    let cmd = table.blend_to(40, 30_000, 1).expect("command");

    let mut state = EnvironmentState::new(1);
    apply(&mut state, cmd).expect("apply");
    assert_eq!(state.transition.to, 40);
    assert_eq!(state.transition.target.coverage, 52_000);
    // The truth is self-contained: it does not need the table to converge.
    for _ in 0..2_000 {
        state.tick();
    }
    assert_eq!(state.weather.coverage, 52_000);
    assert!(!state.transition.is_active());
}

#[test]
fn an_unknown_id_cannot_become_a_command() {
    let table = ProfileTable::new();
    assert!(table.blend_to(7_777, MIN_BLEND_MS, 0).is_none());
    assert!(table.blend_to(PROFILE_RAIN, MIN_BLEND_MS, 0).is_some());
}

#[test]
fn a_target_outside_the_representable_range_is_refused_at_the_door() {
    let mut state = EnvironmentState::new(2);
    let mut p = authored(50);
    p.cloud_type = 9;
    let cmd = Command::BlendTo {
        target: p,
        duration_ms: MIN_BLEND_MS,
        easing: 0,
    };
    assert_eq!(apply(&mut state, cmd), Err(ApplyError::BadProfile));
    assert!(!state.transition.is_active());
}
