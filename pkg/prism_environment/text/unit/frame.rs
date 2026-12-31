//! Executable evidence for the frame codec: it must round-trip exactly and
//! reject every shape of corruption instead of decoding a plausible lie.

use super::*;

fn sample_bundle() -> FrameBundle {
    let mut state = EnvironmentState::new(7);
    state.set_weather(40_000, 20_000);
    state.surface.wetness_milli = 412;
    state.surface.snow_mm = 37 * 256; // 37 mm in the internal 1/256 mm unit
    state.surface.ice_milli = 96;
    state.surface.puddle_milli = 56;
    state.regions[1] = RegionState {
        center_cell: [10, 20],
        radius_m: 256,
        blend_m: 0,
        coverage: 52_000,
        precip: 44_000,
        temp_offset_q8: 0,
        flags: 0,
        weight: 60_000,
    };
    let flashes = [
        FlashFrame {
            t_offset_ms: 17,
            intensity_q16: 44_000,
            strike_x_m: -1200,
            strike_z_m: 800,
        },
        FlashFrame {
            t_offset_ms: 33,
            intensity_q16: 12_000,
            strike_x_m: 400,
            strike_z_m: -100,
        },
    ];
    FrameBundle::from_state(&state, &flashes, 2)
}

#[test]
fn bundle_round_trips_byte_exactly() {
    let bundle = sample_bundle();
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let len = bundle.encode_into(&mut buf).expect("encode");
    assert_eq!(len, FRAME_MAX_BYTES);
    assert_eq!(&buf[0..4], b"ENVF");
    assert_eq!(buf[4], FRAME_VERSION);
    assert_eq!(buf[5], FLAG_REGIONS | FLAG_FLASH);

    let back = FrameBundle::decode(&buf[..len]).expect("decode");
    assert_eq!(back, bundle);
    assert_eq!(back.region_count, 1);
    assert_eq!(back.flash_count, 2);
}

#[test]
fn body_only_frame_is_the_smallest_legal_frame() {
    let state = EnvironmentState::new(1);
    let bundle = FrameBundle::from_state(&state, &[], 0);
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let len = bundle.encode_into(&mut buf).expect("encode");
    assert_eq!(len, FRAME_BODY_BYTES);
    assert_eq!(buf[5], 0);
    assert_eq!(FrameBundle::decode(&buf[..len]).expect("decode"), bundle);
}

#[test]
fn bad_magic_version_and_length_are_rejected() {
    let bundle = sample_bundle();
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let len = bundle.encode_into(&mut buf).expect("encode");

    let mut bad_magic = buf;
    bad_magic[0] = b'X';
    assert_eq!(
        FrameBundle::decode(&bad_magic[..len]).unwrap_err(),
        DecodeError::BadMagic
    );

    let mut bad_version = buf;
    bad_version[4] = 9;
    assert_eq!(
        FrameBundle::decode(&bad_version[..len]).unwrap_err(),
        DecodeError::UnsupportedVersion
    );

    assert_eq!(
        FrameBundle::decode(&buf[..FRAME_BODY_BYTES - 1]).unwrap_err(),
        DecodeError::Truncated
    );
}

#[test]
fn trailing_bytes_after_the_last_block_are_rejected() {
    let bundle = sample_bundle();
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let len = bundle.encode_into(&mut buf).expect("encode");
    let mut extended = [0u8; MAX_FRAME_BYTES];
    extended[..len].copy_from_slice(&buf[..len]);
    extended[len] = 0xAB;
    assert_eq!(
        FrameBundle::decode(&extended[..=len]).unwrap_err(),
        DecodeError::TrailingBytes
    );
}

#[test]
fn a_lying_block_length_is_rejected() {
    let bundle = sample_bundle();
    let mut buf = [0u8; MAX_FRAME_BYTES];
    bundle.encode_into(&mut buf).expect("encode");
    // The region block prefix sits right after the body. A region block that
    // claims a different size than its kind must be rejected as a lying block,
    // not accepted because the bytes happen to fit.
    buf[FRAME_BODY_BYTES..FRAME_BODY_BYTES + 2].copy_from_slice(&(98u16 + 4).to_le_bytes());
    assert_eq!(
        FrameBundle::decode(&buf[..FRAME_MAX_BYTES]).unwrap_err(),
        DecodeError::BadBlockLength
    );

    // A block whose length runs past the buffer is truncation, not a bad kind.
    buf[FRAME_BODY_BYTES..FRAME_BODY_BYTES + 2].copy_from_slice(&(u16::MAX).to_le_bytes());
    assert_eq!(
        FrameBundle::decode(&buf[..FRAME_MAX_BYTES]).unwrap_err(),
        DecodeError::Truncated
    );
}

#[test]
fn unknown_flag_bits_are_skipped_not_fatal() {
    let bundle = sample_bundle();
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let len = bundle.encode_into(&mut buf).expect("encode");
    // Add a forward-compatibility block: flag bit 3 with a 6-byte payload.
    let mut extended = [0u8; MAX_FRAME_BYTES];
    extended[..len].copy_from_slice(&buf[..len]);
    extended[5] |= 1 << 3;
    extended[len..len + 2].copy_from_slice(&8u16.to_le_bytes());
    extended[len + 2..len + 8].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    let decoded = FrameBundle::decode(&extended[..len + 8]).expect("newer block is skippable");
    assert_eq!(decoded.region_count, 1);
    assert_eq!(decoded.flash_count, 2);
}

#[test]
fn time_validation_rejects_an_impossible_day() {
    let mut state = EnvironmentState::new(2);
    state.clock.tod_ms = DAY_MS;
    let frame = EnvironmentFrame::from_state(&state);
    assert_eq!(
        validate_time(&frame).unwrap_err(),
        DecodeError::BadBlockLength
    );
    state.clock.tod_ms = DAY_MS - 1;
    assert!(validate_time(&EnvironmentFrame::from_state(&state)).is_ok());
}
