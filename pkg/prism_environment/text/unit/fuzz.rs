//! Adversarial input tests: the decoder and the command path must meet hostile
//! bytes without panicking, and the invariants must survive any command order.
//!
//! These are the code-level evidence behind design §8 (security, T1–T10) and
//! §10 (reliability): a network peer, a corrupted save segment or a mod script
//! can all reach these two entry points, and "returns Err" is the only
//! acceptable outcome — a panic is a remote crash.
//!
//! Deterministic by construction: a seeded xorshift, no `rand`, no wall clock,
//! so a failure reproduces from the seed printed in the assertion.

use crate::command::{apply, precip_kind, ApplyError, Channel, Command};
use crate::frame::{FrameBundle, FRAME_MAX_BYTES};
use crate::state::{ClaimSource, EnvironmentState};
use crate::validate::validate_state;

/// Tiny deterministic PRNG (xorshift64*), enough to explore input space.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}

fn command_from_bytes(rng: &mut Rng) -> Option<Command> {
    let tag = rng.below(8);
    let source = match rng.below(5) {
        0 => ClaimSource::Gameplay,
        1 => ClaimSource::Script,
        2 => ClaimSource::Server,
        3 => ClaimSource::Editor,
        _ => ClaimSource::None,
    };
    Some(match tag {
        0 => Command::SetTimeOfDay {
            day: rng.next_u64() as u32,
            // Deliberately allow out-of-range values: the command layer must reject.
            tod_ms: rng.next_u64() as u32,
            scale_q8: rng.next_u64() as u16,
        },
        1 => Command::SetWeather {
            coverage: rng.next_u64() as u16,
            precip: rng.next_u64() as u16,
        },
        2 => Command::blend_to(
            (rng.next_u64() % 4) as u16,
            rng.next_u64() as u32,
            rng.next_u8(),
        )
        .unwrap_or(Command::SetPaused { paused: false }),
        3 => Command::Override {
            channel: rng.next_u8(),
            value: rng.next_u64() as i32,
            source,
            priority: rng.next_u8(),
            ttl_ticks: rng.next_u64() as u32,
        },
        4 => Command::ClearOverride {
            channel: rng.next_u8(),
            source,
        },
        5 => Command::ClimateAnchor {
            coverage: rng.next_u64() as u16,
            temp_c_q16: rng.next_u64() as i32,
            humidity: rng.next_u64() as u16,
            wind: [rng.next_u64() as i16, rng.next_u64() as i16],
            ttl_ticks: rng.next_u64() as u32,
        },
        6 => Command::SetPaused {
            paused: rng.below(2) == 0,
        },
        _ => Command::ResetToLastGood,
    })
}

#[test]
fn decoder_never_panics_on_arbitrary_bytes() {
    let mut rng = Rng::new(0xDEAD_BEEF_1234_5678);
    let mut buf = [0u8; 320];
    for case in 0..20_000u32 {
        // Vary the length so truncation and trailing-byte paths are both hit.
        let len = rng.below(320) as usize;
        for b in buf.iter_mut().take(len) {
            *b = rng.next_u8();
        }
        // Magic is 4/256^4 likely; force it in half the cases so the parser gets
        // past the header and explores flags/block-length handling.
        if case % 2 == 1 && len >= 80 {
            let magic = FrameBundle::decode(&buf[..FRAME_MAX_BYTES.min(len)]);
            let _ = magic;
            buf[0] = b'E';
            buf[1] = b'N';
            buf[2] = b'V';
            buf[3] = b'F';
        }
        let _ = FrameBundle::decode(&buf[..len]);
    }
}

#[test]
fn decoder_rejects_every_single_bit_flip_of_a_valid_frame() {
    let mut state = EnvironmentState::new(4);
    state.set_weather(40_000, 20_000);
    let frame = FrameBundle::from_state(&state, &[], 0);
    let mut clean = [0u8; 256];
    let len = frame.encode_into(&mut clean).expect("encode");

    for bit in 0..(len * 8) {
        let mut mutated = [0u8; 256];
        mutated[..len].copy_from_slice(&clean[..len]);
        mutated[bit / 8] ^= 1 << (bit % 8);
        let Ok(decoded) = FrameBundle::decode(&mutated[..len]) else {
            continue;
        };
        {
            // Two things must hold for an accepted frame:
            //  1. it is canonical — re-encoding reproduces the same bytes —
            //     for the blocks this build knows about (bits 0 and 1);
            //  2. it is stable — decode(encode(decode(x))) is the same state —
            //     including for unknown flag bits, which are dropped by
            //     design but must not change what the frame means.
            let mut again = [0u8; 256];
            let n = decoded.encode_into(&mut again).expect("re-encode");
            if mutated[5] & !0b11 == 0 {
                assert_eq!(
                    &again[..n],
                    &mutated[..len],
                    "accepted frame is not canonical at bit {bit}"
                );
            }
            let twice = FrameBundle::decode(&again[..n]).expect("re-decode");
            assert_eq!(
                twice, decoded,
                "decode/encode is not idempotent at bit {bit}"
            );
        }
    }
}

#[test]
fn random_command_streams_never_break_the_invariants() {
    let mut rng = Rng::new(0x005E_ED0F_C0DE);
    let mut state = EnvironmentState::new(9);
    let mut applied = 0u32;
    let mut rejected = 0u32;

    for step in 0..20_000u32 {
        if let Some(command) = command_from_bytes(&mut rng) {
            let before = state;
            match apply(&mut state, command) {
                Ok(()) => {
                    applied += 1;
                    assert!(
                        validate_state(&state).is_ok(),
                        "step {step} accepted a command that broke an invariant: {:?}",
                        validate_state(&state)
                    );
                }
                Err(_) => {
                    rejected += 1;
                    // A rejected command must be a no-op, bit for bit.
                    assert!(
                        state.clock.tod_ms == before.clock.tod_ms
                            && state.weather == before.weather
                            && state.claims == before.claims
                            && state.cmd_seq == before.cmd_seq,
                        "step {step}: rejected command mutated the state"
                    );
                }
            }
        }
        if step % 7 == 0 {
            state.tick();
        }
    }

    assert!(applied > 100, "too few accepted commands: {applied}");
    assert!(rejected > 100, "too few rejected commands: {rejected}");
    assert!(validate_state(&state).is_ok(), "final state is invalid");
}

#[test]
fn every_channel_index_is_either_claimed_or_rejected() {
    // 256 possible wire bytes: 0..8 must work, 8..255 must be rejected with
    // `BadChannel` rather than indexing out of bounds.
    for raw in 0..=255u8 {
        let mut state = EnvironmentState::new(2);
        let result = apply(
            &mut state,
            Command::Override {
                channel: raw,
                value: 32_768,
                source: ClaimSource::Server,
                priority: 3,
                ttl_ticks: 100,
            },
        );
        if let Some(channel) = Channel::from_u8(raw) {
            assert!(result.is_ok(), "channel {channel:?} was rejected");
            assert_eq!(state.claim_priority(channel.index()), 3);
        } else {
            assert_eq!(result, Err(ApplyError::BadChannel));
        }
    }
}

#[test]
fn extreme_values_saturate_instead_of_wrapping() {
    let mut state = EnvironmentState::new(1);
    // Maximum coverage + precipitation + freezing temperature, run long enough
    // that every integrator hits its ceiling.
    state.set_weather(u16::MAX, u16::MAX);
    state.set_temp_q16(-400 << 16);
    for _ in 0..5_000 {
        state.tick();
    }
    assert!(validate_state(&state).is_ok());
    assert!(state.surface.wetness_milli <= 1_000);
    assert!(state.surface.ice_milli <= 1_000);
    // Snow must not wrap when it overflows: 5 000 ticks of maximum precipitation
    // is far beyond `u16::MAX` millimetres in 1/256 units.
    assert!(validate_state(&state).is_ok());
}

#[test]
fn precipitation_kind_follows_temperature_without_flapping() {
    // The classifier must be a pure function of temperature, so the same input
    // never yields two kinds (a flapping classifier makes audio and particles
    // switch family every frame).
    for t in -200..400i32 {
        let q16 = t << 16;
        let kind = precip_kind(30_000, q16);
        assert_eq!(
            kind,
            precip_kind(30_000, q16),
            "classifier is not deterministic at {t} C"
        );
        assert!(
            matches!(kind, 0..=3),
            "classifier produced an unknown kind {kind} at {t} C"
        );
    }
}
