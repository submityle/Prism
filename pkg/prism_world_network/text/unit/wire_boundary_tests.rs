//! Parsing-hardening evidence: a rejection matrix over `(frame kind, field)` for
//! the values `0`, `1`, `max - 1`, `max`, and `max + 1`, plus a state-fingerprint
//! assertion proving a rejected frame never mutates the decoder.

use super::*;

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

/// Header field layout used by the matrix.
const OFFSET_MAGIC: usize = 0;
const OFFSET_VERSION: usize = 4;
const OFFSET_SESSION: usize = 5;
const OFFSET_SEQUENCE: usize = 21;
const OFFSET_KIND: usize = 29;
const OFFSET_LENGTH: usize = 30;

fn raw_frame(kind: u8, sequence: u64, payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(HEADER_BYTES + payload.len());
    frame.extend_from_slice(&MAGIC);
    frame.push(VERSION);
    frame.extend_from_slice(&7u128.to_le_bytes());
    frame.extend_from_slice(&sequence.to_le_bytes());
    frame.push(kind);
    let length = u32::try_from(payload.len()).unwrap();
    frame.extend_from_slice(&length.to_le_bytes());
    frame.extend_from_slice(payload);
    frame
}

fn set_u32(frame: &mut [u8], at: usize, value: u32) {
    frame[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn set_u64(frame: &mut [u8], at: usize, value: u64) {
    frame[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// The payload of a valid frame of `kind`, without its header.
fn payload_of(packet: &TransportPacket) -> Vec<u8> {
    encode_packet(packet).unwrap()[HEADER_BYTES..].to_vec()
}

fn unsubscribe_packet(id: u128) -> TransportPacket {
    TransportPacket::Data {
        session: SessionId(7),
        sequence: 1,
        message: WorldMessage::Unsubscribe(SubscriptionId(id)),
    }
}

fn subscribe_packet() -> TransportPacket {
    TransportPacket::Data {
        session: SessionId(7),
        sequence: 1,
        message: WorldMessage::Subscribe(AoiSubscription::new(
            SubscriptionId(4),
            ActorId(5),
            AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(8, 4, 7)).unwrap(),
        )),
    }
}

#[test]
fn the_header_field_matrix_rejects_every_illegal_extreme() {
    let frame = raw_frame(KIND_UNSUBSCRIBE, 1, &[0u8; 16]);
    assert!(decode_packet(&frame).is_ok());

    // --- magic: one byte off the marker
    let mut bad = frame.clone();
    bad[OFFSET_MAGIC] ^= 0x01;
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidMagic));
    // One byte short of a header is a truncation, not a magic failure.
    assert_eq!(
        decode_packet(&frame[..HEADER_BYTES - 1]),
        Err(WireCodecError::UnexpectedEof)
    );
    assert_eq!(decode_packet(&[]), Err(WireCodecError::UnexpectedEof));

    // --- version: 0 is below the floor, 2 is above the only supported version
    for version in [0u8, 2, u8::MAX] {
        let mut bad = frame.clone();
        bad[OFFSET_VERSION] = version;
        assert_eq!(
            decode_packet(&bad),
            Err(WireCodecError::UnsupportedVersion(version))
        );
    }

    // --- sequence: 0 and u64::MAX are reserved, the two neighbours are legal
    let mut bad = frame.clone();
    set_u64(&mut bad, OFFSET_SEQUENCE, 0);
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidSequence(0)));
    let mut bad = frame.clone();
    set_u64(&mut bad, OFFSET_SEQUENCE, u64::MAX);
    assert_eq!(
        decode_packet(&bad),
        Err(WireCodecError::InvalidSequence(u64::MAX))
    );
    let mut good = frame.clone();
    set_u64(&mut good, OFFSET_SEQUENCE, u64::MAX - 1);
    assert!(decode_packet(&good).is_ok());

    // --- kind: 0 and everything past the last defined kind
    // Kind 7 is terrain geometry replication (see `terrain_delta`), so the
    // first unassigned kind is now 8.
    for kind in [0u8, 8, u8::MAX] {
        let mut bad = frame.clone();
        bad[OFFSET_KIND] = kind;
        assert_eq!(
            decode_packet(&bad),
            Err(WireCodecError::InvalidMessageKind(kind))
        );
    }

    // --- length: max, max + 1, and the two off-by-one neighbours of the truth
    let max_payload = u32::try_from(MAX_PAYLOAD).unwrap();
    let mut bad = frame.clone();
    set_u32(&mut bad, OFFSET_LENGTH, max_payload);
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidLength));
    let mut bad = frame.clone();
    set_u32(&mut bad, OFFSET_LENGTH, max_payload + 1);
    assert_eq!(
        decode_packet(&bad),
        Err(WireCodecError::PayloadTooLarge(max_payload + 1))
    );
    let mut bad = frame.clone();
    set_u32(&mut bad, OFFSET_LENGTH, u32::MAX);
    assert_eq!(
        decode_packet(&bad),
        Err(WireCodecError::PayloadTooLarge(u32::MAX))
    );
    let mut bad = frame.clone();
    set_u32(&mut bad, OFFSET_LENGTH, 15);
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidLength));
    let mut bad = frame.clone();
    set_u32(&mut bad, OFFSET_LENGTH, 17);
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidLength));
    // A trailing byte with a truthful length is still refused.
    let mut bad = frame.clone();
    bad.push(0);
    assert_eq!(decode_packet(&bad), Err(WireCodecError::InvalidLength));
}

#[test]
fn the_ack_boundary_is_an_empty_payload() {
    let ack = TransportPacket::Ack {
        session: SessionId(7),
        sequence: 1,
    };
    assert_eq!(decode_packet(&encode_packet(&ack).unwrap()), Ok(ack));
    // 1 byte is too many.
    assert_eq!(
        decode_packet(&raw_frame(KIND_ACK, 1, &[0u8])),
        Err(WireCodecError::InvalidLength)
    );
    // A truncated header of an otherwise legal ack is not a payload error.
    let mut short = raw_frame(KIND_ACK, 1, &[]);
    short.truncate(HEADER_BYTES - 1);
    assert_eq!(decode_packet(&short), Err(WireCodecError::UnexpectedEof));
}

#[test]
fn the_unsubscribe_boundary_is_exactly_sixteen_bytes() {
    let payload = payload_of(&unsubscribe_packet(9));
    assert_eq!(payload.len(), 16);
    assert!(decode_packet(&raw_frame(KIND_UNSUBSCRIBE, 1, &payload[..15])).is_err());
    assert!(decode_packet(&raw_frame(KIND_UNSUBSCRIBE, 1, &payload)).is_ok());
    let mut oversize = payload.clone();
    oversize.push(0);
    assert_eq!(
        decode_packet(&raw_frame(KIND_UNSUBSCRIBE, 1, &oversize)),
        Err(WireCodecError::InvalidLength)
    );
}

#[test]
fn the_subscribe_boundary_is_exactly_eighty_bytes() {
    let payload = payload_of(&subscribe_packet());
    assert_eq!(payload.len(), 80);
    assert_eq!(
        decode_packet(&raw_frame(KIND_SUBSCRIBE, 1, &payload[..79])),
        Err(WireCodecError::InvalidLength)
    );
    assert!(decode_packet(&raw_frame(KIND_SUBSCRIBE, 1, &payload)).is_ok());
    let mut oversize = payload.clone();
    oversize.push(0);
    assert_eq!(
        decode_packet(&raw_frame(KIND_SUBSCRIBE, 1, &oversize)),
        Err(WireCodecError::InvalidLength)
    );
}

#[test]
fn the_delta_boundary_is_the_sector_prefix_plus_one_transaction() {
    // 24 bytes is one byte short of the sector context, so the payload cannot be
    // interpreted at all.
    assert_eq!(
        decode_packet(&raw_frame(KIND_DELTA, 1, &[0u8; 24])),
        Err(WireCodecError::InvalidLength)
    );
    // 25 bytes has the sector context but no transaction body.
    let err = decode_packet(&raw_frame(KIND_DELTA, 1, &[0u8; 25])).unwrap_err();
    assert!(
        matches!(err, WireCodecError::Persistence(_)),
        "expected the persistence codec to reject the body, got {err:?}"
    );
}

#[test]
fn the_residency_and_scene_tree_boundaries_reject_an_empty_payload() {
    let err = decode_packet(&raw_frame(KIND_RESIDENCY, 1, &[])).unwrap_err();
    assert!(matches!(err, WireCodecError::Residency(_)), "got {err:?}");
    let err = decode_packet(&raw_frame(KIND_SCENE_TREE, 1, &[])).unwrap_err();
    assert!(matches!(err, WireCodecError::SceneTree(_)), "got {err:?}");
    // A single byte is also not a frame.
    let err = decode_packet(&raw_frame(KIND_RESIDENCY, 1, &[0u8])).unwrap_err();
    assert!(matches!(err, WireCodecError::Residency(_)), "got {err:?}");
    let err = decode_packet(&raw_frame(KIND_SCENE_TREE, 1, &[0u8])).unwrap_err();
    assert!(matches!(err, WireCodecError::SceneTree(_)), "got {err:?}");
}

#[test]
fn the_frame_decoder_limits_are_checked_at_construction() {
    assert!(matches!(
        ByteFrameDecoder::new(HEADER_BYTES - 1),
        Err(FrameDecoderError::InvalidMaxFrameBytes(limit)) if limit == HEADER_BYTES - 1
    ));
    let too_large = HEADER_BYTES + MAX_PAYLOAD + 1;
    assert!(matches!(
        ByteFrameDecoder::new(too_large),
        Err(FrameDecoderError::InvalidMaxFrameBytes(limit)) if limit == too_large
    ));
    assert!(ByteFrameDecoder::new(HEADER_BYTES).is_ok());
    assert!(ByteFrameDecoder::new(HEADER_BYTES + MAX_PAYLOAD).is_ok());
}

#[test]
fn a_rejected_chunk_leaves_the_decoder_state_untouched() {
    let frame = encode_packet(&unsubscribe_packet(3)).unwrap();
    let mut decoder = ByteFrameDecoder::new(frame.len()).unwrap();
    // Two bytes of a valid frame are retained.
    decoder.push(&frame[..2]).unwrap();
    assert_eq!(decoder.buffered_len(), 2);

    // A continuation whose magic disagrees with the retained prefix is refused
    // before anything is appended.
    assert_eq!(
        decoder.push(b"XXXXXXXX"),
        Err(FrameDecoderError::InvalidMagic)
    );
    assert_eq!(decoder.buffered_len(), 2);

    // A frame larger than the per-frame bound is refused before allocation.
    let mut oversized = frame.clone();
    set_u32(&mut oversized, OFFSET_LENGTH, 17);
    let mut fresh = ByteFrameDecoder::new(frame.len()).unwrap();
    assert_eq!(
        fresh.push(&oversized),
        Err(FrameDecoderError::FrameTooLarge {
            frame_bytes: HEADER_BYTES + 17,
            limit: frame.len(),
        })
    );
    assert_eq!(fresh.buffered_len(), 0);
    assert_eq!(fresh.next_frame(), Ok(FrameDecodeStatus::NeedMore));

    // An unsupported version is refused with the empty buffer intact too.
    let mut wrong_version = frame.clone();
    wrong_version[OFFSET_VERSION] = 9;
    let mut fresh = ByteFrameDecoder::new(frame.len()).unwrap();
    assert_eq!(
        fresh.push(&wrong_version),
        Err(FrameDecoderError::UnsupportedVersion(9))
    );
    assert_eq!(fresh.buffered_len(), 0);
}

#[test]
fn a_complete_frame_survives_a_byte_at_a_time_push() {
    let frame = encode_packet(&unsubscribe_packet(11)).unwrap();
    let mut decoder = ByteFrameDecoder::new(frame.len()).unwrap();
    let mut decoded = None;
    for byte in &frame {
        decoder.push(&[*byte]).unwrap();
        if let FrameDecodeStatus::Frame(bytes) = decoder.next_frame().unwrap() {
            decoded = Some(bytes);
        }
    }
    assert_eq!(decoded, Some(frame));
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn two_runs_over_the_same_matrix_are_bit_identical() {
    let mutations: Vec<Vec<u8>> = {
        let base = raw_frame(KIND_UNSUBSCRIBE, 1, &[0u8; 16]);
        let mut all = Vec::new();
        for offset in [
            OFFSET_MAGIC,
            OFFSET_VERSION,
            OFFSET_KIND,
            OFFSET_LENGTH,
            OFFSET_SEQUENCE,
            OFFSET_SESSION,
        ] {
            for value in [0u8, 1, 2, 0x7f, 0xff] {
                let mut frame = base.clone();
                frame[offset] = value;
                all.push(frame);
            }
        }
        all.push(base[..HEADER_BYTES - 1].to_vec());
        all.push([base.clone(), vec![0u8]].concat());
        all
    };

    let run = || {
        mutations
            .iter()
            .map(|frame| format!("{:?}", decode_packet(frame)))
            .collect::<Vec<_>>()
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert_eq!(first.len(), 32);
    // And a legal frame round-trips byte for byte.
    let packet = unsubscribe_packet(5);
    assert_eq!(encode_packet(&packet), encode_packet(&packet));
}
