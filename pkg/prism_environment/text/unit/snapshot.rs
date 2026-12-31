//! Save/load: the archive format must round-trip exactly and fail closed.

use crate::hash::state_digest;
use crate::machine::WeatherMachine;
use crate::snapshot::{
    crc32, SnapshotError, SNAPSHOT_BYTES, SNAPSHOT_MAGIC, SNAPSHOT_V1_BYTES, SNAPSHOT_VERSION,
};
use crate::state::{ClaimSource, EnvironmentState, RegionState};
use core::mem::size_of;

fn busy_state() -> EnvironmentState {
    let mut state = EnvironmentState::new(0xDEAD_BEEF);
    let mut machine = WeatherMachine::new(7);
    for _ in 0..5_000 {
        if let Some(cmd) = machine.tick(&state) {
            crate::command::apply(&mut state, cmd).expect("proposal");
        }
        state.tick();
    }
    state.set_region(
        2,
        RegionState {
            center_cell: [40, -7i16 as u16],
            radius_m: 900,
            blend_m: 250,
            coverage: 58_000,
            precip: 31_000,
            temp_offset_q8: -12,
            flags: 1,
            weight: 40_000,
        },
    );
    state
}

#[test]
fn a_snapshot_round_trips_bit_exactly() {
    let state = busy_state();
    let mut buf = [0u8; SNAPSHOT_BYTES];
    let n = state.snapshot_into(&mut buf).expect("encode");
    assert_eq!(n, SNAPSHOT_BYTES);
    let back = EnvironmentState::snapshot_from(&buf[..n]).expect("decode");
    assert_eq!(back, state);
    assert_eq!(state_digest(&back), state_digest(&state));
}

#[test]
fn the_snapshot_is_not_the_raw_struct() {
    // If this ever became a memcpy of `repr(C)`, padding bytes and endianness
    // would silently become part of the save format. The blob is a bit larger
    // than the state because every field is written explicitly (and the CRC
    // adds 4 bytes), which is the cheapest possible proof that it is not.
    // 335 B of explicit fields vs 352 B of `repr(C)` struct: the blob is
    // *smaller* because the struct carries alignment padding (`step: u64`
    // forces align 8) that the serialized form does not. A memcpy would have
    // produced exactly `size_of`, so the sizes differing is the proof.
    assert_eq!(SNAPSHOT_BYTES, 335);
    assert_eq!(SNAPSHOT_V1_BYTES, 315);
    assert_ne!(SNAPSHOT_BYTES, size_of::<EnvironmentState>());
}

#[test]
fn every_single_bit_flip_is_rejected_or_round_trips_identically() {
    let state = busy_state();
    let mut buf = [0u8; SNAPSHOT_BYTES];
    let n = state.snapshot_into(&mut buf).expect("encode");
    for bit in 0..n * 8 {
        let mut bad = buf;
        bad[bit / 8] ^= 1 << (bit % 8);
        match EnvironmentState::snapshot_from(&bad[..n]) {
            Err(_) => {}
            Ok(decoded) => {
                // Only the unused high bits of a `paused`/`active` byte could
                // ever survive; there are none, so an accepted flip must still
                // be a legal state and re-encode to the same bytes.
                let mut again = [0u8; SNAPSHOT_BYTES];
                let m = decoded.snapshot_into(&mut again).expect("re-encode");
                assert_eq!(
                    &again[..m],
                    &bad[..n],
                    "accepted flip at bit {bit} is not canonical"
                );
            }
        }
    }
}

#[test]
fn truncation_and_trailing_bytes_are_rejected() {
    let state = busy_state();
    let mut buf = [0u8; SNAPSHOT_BYTES];
    let n = state.snapshot_into(&mut buf).expect("encode");
    assert_eq!(
        EnvironmentState::snapshot_from(&buf[..n - 1]),
        Err(SnapshotError::BadLength)
    );
    let mut longer = [0u8; SNAPSHOT_BYTES + 1];
    longer[..n].copy_from_slice(&buf[..n]);
    assert_eq!(
        EnvironmentState::snapshot_from(&longer[..n + 1]),
        Err(SnapshotError::BadLength)
    );
}

#[test]
fn a_future_version_is_refused_before_its_payload_is_read() {
    let state = busy_state();
    let mut buf = [0u8; SNAPSHOT_BYTES];
    state.snapshot_into(&mut buf).expect("encode");
    buf[4] = SNAPSHOT_VERSION + 1;
    assert_eq!(
        EnvironmentState::snapshot_from(&buf[..SNAPSHOT_BYTES]),
        Err(SnapshotError::TooNew)
    );
}

#[test]
fn a_foreign_magic_is_refused() {
    let mut buf = [0u8; SNAPSHOT_BYTES];
    buf[..4].copy_from_slice(b"PWP1");
    assert_eq!(
        EnvironmentState::snapshot_from(&buf[..SNAPSHOT_BYTES]),
        Err(SnapshotError::BadMagic)
    );
    assert_eq!(SNAPSHOT_MAGIC, *b"ENVS");
}

#[test]
fn a_snapshot_with_an_illegal_field_is_refused_even_with_a_valid_checksum() {
    // Encode a state that validation forbids (band wider than radius), then fix
    // the CRC so only the range check can catch it. This is the difference
    // between "the checksum passed" and "the save is trustworthy".
    let mut broken = busy_state();
    broken.regions[2].radius_m = 10;
    broken.regions[2].blend_m = 900; // illegal: blend > radius
    let mut blob = [0u8; SNAPSHOT_BYTES];
    broken.snapshot_into(&mut blob).expect("encode illegal");
    let body = SNAPSHOT_BYTES - 4;
    let sum = crc32(&blob[..body]);
    blob[body..].copy_from_slice(&sum.to_le_bytes());
    assert_eq!(
        EnvironmentState::snapshot_from(&blob[..SNAPSHOT_BYTES]),
        Err(SnapshotError::OutOfRange)
    );
}

#[test]
fn a_v1_snapshot_is_migrated_and_settles_the_blend() {
    // v1 has no blend target. Rather than invent one, the migration settles at
    // the current weather: the blend is dropped, nothing about what the player
    // sees changes, and the state is immediately canonical again.
    let state = busy_state();
    let mut v2 = [0u8; SNAPSHOT_BYTES];
    state.snapshot_into(&mut v2).expect("encode");

    // Splice the target block (20 bytes at 61..81) out and re-seal as v1.
    let mut v1 = [0u8; SNAPSHOT_V1_BYTES];
    v1[..61].copy_from_slice(&v2[..61]);
    v1[61..SNAPSHOT_V1_BYTES - 4].copy_from_slice(&v2[81..SNAPSHOT_BYTES - 4]);
    v1[4] = 1;
    let body = SNAPSHOT_V1_BYTES - 4;
    let sum = crc32(&v1[..body]);
    v1[body..].copy_from_slice(&sum.to_le_bytes());

    let migrated = EnvironmentState::snapshot_from(&v1[..SNAPSHOT_V1_BYTES]).expect("v1 read");
    assert!(
        !migrated.transition.is_active(),
        "v1 blend cannot be resumed"
    );
    assert_eq!(
        migrated.transition.target.coverage,
        migrated.weather.coverage
    );
    assert_eq!(migrated.weather, state.weather);
    // And the migrated state is a legal v2 state in its own right.
    let mut again = [0u8; SNAPSHOT_BYTES];
    migrated.snapshot_into(&mut again).expect("re-encode");
    assert_eq!(again[4], SNAPSHOT_VERSION);
}

#[test]
fn claims_survive_the_round_trip() {
    let mut state = EnvironmentState::new(3);
    state.tick();
    state.set_claim(
        1,
        crate::state::Claim {
            active: true,
            priority: ClaimSource::Server as u8,
            source: ClaimSource::Server as u8,
            expires_tick: 9_000,
            seq: 1,
        },
    );
    let mut buf = [0u8; SNAPSHOT_BYTES];
    state.snapshot_into(&mut buf).expect("encode");
    let back = EnvironmentState::snapshot_from(&buf[..SNAPSHOT_BYTES]).expect("decode");
    let claim = back.claim(1).expect("claim survives");
    assert_eq!(claim.source, ClaimSource::Server as u8);
    assert_eq!(claim.priority, ClaimSource::Server as u8);
    assert_eq!(claim.expires_tick, 9_000);
}
