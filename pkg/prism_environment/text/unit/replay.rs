//! M1 acceptance: commands are applied once, claims are authoritative, replays
//! are deterministic and divergence is locatable.

use crate::command::{
    apply, apply_with_snapshot, precip_kind, reset_to, ApplyError, Channel, Command, MAX_BLEND_MS,
    MIN_BLEND_MS,
};
use crate::hash::{state_digest, Digest64};
use crate::replay::{digest_trace, first_divergence, is_sorted, replay, trace_digest};
use crate::state::{Claim, ClaimSource, EnvironmentState, CHANNEL_MAX, DAY_MS};
use crate::validate::{validate_state, Violation};

fn log_of(entries: &[(u64, Command)]) -> &[(u64, Command)] {
    entries
}

#[test]
fn replay_is_a_pure_function_of_seed_and_log() {
    let log = log_of(&[
        (
            0,
            Command::SetWeather {
                coverage: 39_321,
                precip: 26_214,
            },
        ),
        (10, Command::SetPaused { paused: false }),
    ]);
    let a = replay(0x5EED, log, 200);
    let b = replay(0x5EED, log, 200);
    assert_eq!(a.digest, b.digest);
    assert_eq!(a.state, b.state);
    let c = replay(0x5EEE, log, 200);
    assert_ne!(a.digest, c.digest, "the seed must be part of the domain");
}

#[test]
fn every_logged_command_is_applied_exactly_once() {
    let log = [
        (
            0,
            Command::SetWeather {
                coverage: 65_535,
                precip: 0,
            },
        ),
        (5, Command::SetPaused { paused: true }),
        (5, Command::SetPaused { paused: false }),
        (
            7,
            Command::Override {
                channel: Channel::Coverage as u8,
                value: 12_345,
                source: ClaimSource::Script,
                priority: ClaimSource::Script as u8,
                ttl_ticks: 0,
            },
        ),
    ];
    let out = replay(1, &log, 50);
    assert_eq!(out.applied, 4);
    assert_eq!(out.rejected, 0);
    assert_eq!(out.state.weather.coverage, 12_345);
}

#[test]
fn commands_beyond_the_tick_horizon_are_not_applied() {
    let log = [(100, Command::SetPaused { paused: true })];
    let out = replay(1, &log, 10);
    assert_eq!(out.applied, 0);
    assert!(!out.state.clock.paused);
}

#[test]
fn authority_order_decides_who_wins() {
    let mut state = EnvironmentState::new(7);
    let script = Command::Override {
        channel: Channel::Coverage as u8,
        value: 20_000,
        source: ClaimSource::Script,
        priority: ClaimSource::Script as u8,
        ttl_ticks: 0,
    };
    let server = Command::Override {
        channel: Channel::Coverage as u8,
        value: 40_000,
        source: ClaimSource::Server,
        priority: ClaimSource::Server as u8,
        ttl_ticks: 0,
    };
    let gameplay = Command::Override {
        channel: Channel::Coverage as u8,
        value: 1_000,
        source: ClaimSource::Gameplay,
        priority: ClaimSource::Gameplay as u8,
        ttl_ticks: 0,
    };
    apply(&mut state, script).expect("script claim");
    assert_eq!(state.weather.coverage, 20_000);
    apply(&mut state, server).expect("server outranks script");
    assert_eq!(state.weather.coverage, 40_000);
    assert_eq!(apply(&mut state, gameplay), Err(ApplyError::Denied));
    assert_eq!(state.weather.coverage, 40_000, "denied must not mutate");
}

#[test]
fn same_priority_writes_are_last_writer_wins() {
    let mut state = EnvironmentState::new(3);
    for value in [1_000, 2_000, 3_000u16] {
        let cmd = Command::Override {
            channel: Channel::Precip as u8,
            value: i32::from(value),
            source: ClaimSource::Gameplay,
            priority: ClaimSource::Gameplay as u8,
            ttl_ticks: 0,
        };
        apply(&mut state, cmd).expect("same-priority rewrite is allowed");
    }
    assert_eq!(state.weather.precip, 3_000);
    assert!(state.claim(Channel::Precip.index()).is_some());
}

#[test]
fn ttl_expiry_releases_the_channel_and_blocks_nothing_afterwards() {
    let mut state = EnvironmentState::new(9);
    let cmd = Command::Override {
        channel: Channel::Fog as u8,
        value: 50_000,
        source: ClaimSource::Script,
        priority: ClaimSource::Script as u8,
        ttl_ticks: 5,
    };
    apply(&mut state, cmd).expect("claim");
    assert_eq!(state.media.fog, 50_000);
    for _ in 0..5 {
        state.tick();
    }
    assert!(state.claim(Channel::Fog.index()).is_none());
    assert_eq!(state.claim_priority(Channel::Fog.index()), 0);
    // A gameplay write is accepted again once the claim is gone.
    let gameplay = Command::Override {
        channel: Channel::Fog as u8,
        value: 7,
        source: ClaimSource::Gameplay,
        priority: ClaimSource::Gameplay as u8,
        ttl_ticks: 0,
    };
    assert!(apply(&mut state, gameplay).is_ok());
    assert_eq!(state.media.fog, 7);
}

#[test]
fn clear_override_only_clears_the_matching_source() {
    let mut state = EnvironmentState::new(4);
    let script = Command::Override {
        channel: Channel::Exposure as u8,
        value: 128,
        source: ClaimSource::Script,
        priority: ClaimSource::Script as u8,
        ttl_ticks: 0,
    };
    apply(&mut state, script).expect("claim");
    let wrong = Command::ClearOverride {
        channel: Channel::Exposure as u8,
        source: ClaimSource::Server,
    };
    apply(&mut state, wrong).expect("no-op is not an error");
    assert!(
        state.claim(Channel::Exposure.index()).is_some(),
        "server must not clear a script claim"
    );
    let right = Command::ClearOverride {
        channel: Channel::Exposure as u8,
        source: ClaimSource::Script,
    };
    apply(&mut state, right).expect("clear");
    assert!(state.claim(Channel::Exposure.index()).is_none());
}

#[test]
fn rejected_commands_do_not_advance_the_command_counter() {
    let mut state = EnvironmentState::new(1);
    let before = state.cmd_seq;
    let bad_time = Command::SetTimeOfDay {
        day: 0,
        tod_ms: DAY_MS,
        scale_q8: 256,
    };
    assert_eq!(apply(&mut state, bad_time), Err(ApplyError::BadTimeOfDay));
    let bad_blend = Command::blend_to(3, MIN_BLEND_MS - 1, 0).expect("storm");
    assert_eq!(
        apply(&mut state, bad_blend),
        Err(ApplyError::BadBlendDuration)
    );
    let bad_channel = Command::Override {
        channel: 99,
        value: 1,
        source: ClaimSource::Script,
        priority: 1,
        ttl_ticks: 0,
    };
    assert_eq!(apply(&mut state, bad_channel), Err(ApplyError::BadChannel));
    assert_eq!(state.cmd_seq, before);
    assert_eq!(
        state_digest(&state),
        state_digest(&EnvironmentState::new(1))
    );
}

#[test]
fn reset_to_rolls_back_state_but_not_time() {
    let mut state = EnvironmentState::new(11);
    for _ in 0..20 {
        state.tick();
    }
    let snapshot = state;
    apply(
        &mut state,
        Command::SetWeather {
            coverage: 60_000,
            precip: 60_000,
        },
    )
    .expect("mutate");
    for _ in 0..5 {
        state.tick();
    }
    let step_before = state.step;
    reset_to(&mut state, &snapshot).expect("same seed");
    assert_eq!(
        state.step, step_before,
        "reset must not rewind the timeline"
    );
    assert_eq!(state.weather.coverage, snapshot.weather.coverage);
    assert_eq!(state.surface, snapshot.surface);
    let other = EnvironmentState::new(12);
    assert_eq!(
        reset_to(&mut state, &other),
        Err(ApplyError::ForeignSnapshot)
    );
}

#[test]
fn reset_via_command_requires_a_snapshot() {
    let mut state = EnvironmentState::new(2);
    assert_eq!(
        apply(&mut state, Command::ResetToLastGood),
        Err(ApplyError::NoSnapshot)
    );
    let snapshot = state;
    assert!(apply_with_snapshot(&mut state, Command::ResetToLastGood, Some(&snapshot)).is_ok());
}

#[test]
fn divergence_is_located_at_the_first_wrong_tick() {
    let log = [(
        0u64,
        Command::SetWeather {
            coverage: 30_000,
            precip: 10_000,
        },
    )];
    let mut trace = [0u64; 64];
    let written = digest_trace(5, &log, &mut trace);
    assert_eq!(written, 64);
    let mut broken = trace;
    broken[41] ^= 0xDEAD_BEEF;
    assert_eq!(first_divergence(&trace, &broken), Some(41));
    assert_eq!(first_divergence(&trace, &trace), None);
}

#[test]
fn ten_thousand_ticks_are_bit_stable() {
    let log = [
        (
            0u64,
            Command::SetWeather {
                coverage: 45_000,
                precip: 30_000,
            },
        ),
        (500, Command::SetPaused { paused: true }),
        (600, Command::SetPaused { paused: false }),
        (700, Command::blend_to(2, 30_000, 1).expect("rain")),
    ];
    let first = replay(0xABCD_EF01, &log, 10_000);
    let second = replay(0xABCD_EF01, &log, 10_000);
    assert_eq!(first.digest, second.digest);
    assert_eq!(first.applied, 4);
    assert_ne!(first.digest, 0);
    assert!(validate_state(&first.state).is_ok());
    assert_eq!(first.state.step, 10_000);
}

#[test]
fn validate_rejects_values_the_state_type_cannot_forbid() {
    let mut state = EnvironmentState::new(0);
    assert!(validate_state(&state).is_ok());

    let mut bad = state;
    bad.clock.tod_ms = DAY_MS;
    assert_eq!(validate_state(&bad), Err(Violation::TimeOfDay));

    let mut bad = state;
    bad.surface.wetness_milli = 1_001;
    assert_eq!(validate_state(&bad), Err(Violation::SurfaceRange));

    let mut bad = state;
    bad.regions[3].weight = 100;
    assert_eq!(
        validate_state(&bad),
        Err(Violation::RegionRadius { slot: 3 })
    );

    let mut bad = state;
    bad.claims[2] = Claim {
        active: true,
        priority: 9,
        source: ClaimSource::Script as u8,
        expires_tick: 0,
        seq: 1,
    };
    assert_eq!(
        validate_state(&bad),
        Err(Violation::ClaimPriority { channel: 2 })
    );

    let mut bad = state;
    bad.transition.duration_ms = MAX_BLEND_MS + 1;
    assert_eq!(validate_state(&bad), Err(Violation::BlendDuration));

    state.claims[0] = Claim::default();
    assert!(validate_state(&state).is_ok());
}

#[test]
fn trace_digest_is_order_sensitive() {
    let a = [1u64, 2, 3];
    let b = [2u64, 1, 3];
    assert_ne!(trace_digest(&a), trace_digest(&b));
    let mut h = Digest64::new();
    h.write_u64(1);
    assert_ne!(h.finish(), 0);
}

#[test]
fn logs_must_be_sorted() {
    let sorted = [
        (0u64, Command::SetPaused { paused: true }),
        (5, Command::SetPaused { paused: false }),
    ];
    assert!(is_sorted(&sorted));
    let unsorted = [
        (5u64, Command::SetPaused { paused: true }),
        (0, Command::SetPaused { paused: false }),
    ];
    assert!(!is_sorted(&unsorted));
}

#[test]
fn precipitation_kind_follows_temperature() {
    assert_eq!(precip_kind(0, 20 << 16), 0);
    assert_eq!(precip_kind(10_000, -1 << 16), 2);
    assert_eq!(precip_kind(10_000, 1 << 16), 3);
    assert_eq!(precip_kind(10_000, 10 << 16), 1);
}

#[test]
fn channel_indices_cover_every_claim_slot() {
    let mut seen = [false; CHANNEL_MAX];
    for channel in [
        Channel::Coverage,
        Channel::Precip,
        Channel::Wind,
        Channel::Temperature,
        Channel::Fog,
        Channel::Exposure,
        Channel::TimeScale,
        Channel::Paused,
    ] {
        assert!(!seen[channel.index()], "duplicate index");
        seen[channel.index()] = true;
        assert_eq!(Channel::from_u8(channel as u8), Some(channel));
    }
    assert!(seen.iter().all(|v| *v));
    assert_eq!(Channel::from_u8(8), None);
}

#[test]
fn wind_packs_two_components_and_temp_updates_precip_kind() {
    let mut state = EnvironmentState::new(0);
    let east = 300i32; // 1.17 m/s
    let north = -200i32;
    let packed = east | (north << 16);
    apply(
        &mut state,
        Command::Override {
            channel: Channel::Wind as u8,
            value: packed,
            source: ClaimSource::Server,
            priority: ClaimSource::Server as u8,
            ttl_ticks: 0,
        },
    )
    .expect("wind");
    assert_eq!(state.weather.wind, [300, -200]);

    apply(
        &mut state,
        Command::Override {
            channel: Channel::Temperature as u8,
            value: -5 << 16,
            source: ClaimSource::Server,
            priority: ClaimSource::Server as u8,
            ttl_ticks: 0,
        },
    )
    .expect("temp");
    apply(
        &mut state,
        Command::SetWeather {
            coverage: 50_000,
            precip: 30_000,
        },
    )
    .expect("rain becomes snow when it is cold");
    assert_eq!(state.weather.precip_kind, 2);
}

#[test]
fn the_digest_covers_the_resolved_blend_target() {
    // Two truths can agree on everything the view sees *right now* and still be
    // heading for different weather. If the digest ignored the target, replay
    // would compare equal while the two branches diverge on the next ticks.
    let a = EnvironmentState::new(5);
    let mut b = a;
    let mut target = *crate::profile::builtin(crate::profile::PROFILE_RAIN).expect("rain");
    target.precip = target.precip.wrapping_add(1);
    b.transition.target = target;
    assert_eq!(a.weather, b.weather);
    assert_ne!(state_digest(&a), state_digest(&b));
}
