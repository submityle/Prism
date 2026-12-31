//! End-to-end tests for the `PRSAC1` clip codec.
//!
//! These exercise the public API only: build a source clip, encode it at every
//! tier, decode it with tight limits, and compare the sampled result against
//! the authored motion. Malformed and mutated streams are fed to the decoder
//! to prove it fails closed instead of panicking.

use prism_anim_compress::bits::ByteWriter;
use prism_anim_compress::crc::crc32;
use prism_anim_compress::decode::{decode, decode_page_range, DecodedClip};
use prism_anim_compress::encode::encode;
use prism_anim_compress::format::{
    ChannelKind, DecodeLimits, QualityTier, FLAG_LOOPED, FORMAT_VERSION, MAGIC,
};
use prism_anim_compress::model::{SourceClip, SourceTrack, Vec3Key};
use prism_anim_compress::quantize::angle_between;
use prism_anim_compress::reduce::{measurement_ticks, quat_source_at, vec3_error, vec3_source_at};
use prism_anim_compress::synth::{checked_synthetic_clip, SynthSpec};
use prism_anim_core::{QuatKey, Tick};
use prism_math::{Quat, Vec3};

/// Every tier, tightest first.
const TIERS: [QualityTier; 3] = [QualityTier::Q0, QualityTier::Q1, QualityTier::Q2];

fn sample_ticks() -> Vec<Tick> {
    (0..=40).map(|index| Tick::new(index * 50_000)).collect()
}

/// Replays the decoded clip against the source polyline.
fn assert_roundtrip(source: &SourceClip, decoded: &DecodedClip, tier: QualityTier) {
    let ticks: Vec<Tick> = sample_ticks();
    for track in &source.tracks {
        match track {
            SourceTrack::Translation { joint, keys } | SourceTrack::Scale { joint, keys } => {
                let kind = track.kind();
                let total: Vec<Tick> = {
                    let mut all = keys.iter().map(|key| key.tick).collect::<Vec<_>>();
                    all.extend(measurement_ticks(
                        &keys.iter().map(|key| key.tick).collect::<Vec<_>>(),
                        false,
                        source.duration,
                    ));
                    all
                };
                let budget = tier.error_budget(kind);
                for tick in total.iter().chain(ticks.iter()) {
                    let expected = vec3_source_at(keys, *tick, false, source.duration);
                    let actual = match (kind, decoded.track(*joint, kind)) {
                        (ChannelKind::Translation, Some(_)) => decoded
                            .sample_translation(*joint, *tick)
                            .expect("translation curve"),
                        (ChannelKind::Scale, Some(_)) => {
                            decoded.sample_scale(*joint, *tick).expect("scale curve")
                        }
                        _ => panic!("missing {kind:?} channel for joint {joint}"),
                    };
                    let error = vec3_error(expected, actual);
                    assert!(
                        error <= budget,
                        "{kind:?} joint={joint} tick={} error={error} budget={budget}",
                        tick.raw()
                    );
                }
            }
            SourceTrack::Rotation { joint, keys } => {
                let budget = tier.max_rotation_radians();
                let total: Vec<Tick> = {
                    let mut all = keys.iter().map(|key| key.tick).collect::<Vec<_>>();
                    all.extend(measurement_ticks(
                        &keys.iter().map(|key| key.tick).collect::<Vec<_>>(),
                        false,
                        source.duration,
                    ));
                    all
                };
                for tick in total.iter().chain(ticks.iter()) {
                    let expected = quat_source_at(keys, *tick, false, source.duration);
                    let actual = decoded
                        .sample_rotation(*joint, *tick)
                        .expect("rotation curve");
                    let error = angle_between(expected, actual);
                    assert!(
                        error <= budget,
                        "rotation joint={joint} tick={} error={error} budget={budget}",
                        tick.raw()
                    );
                }
            }
        }
    }
}

#[test]
fn sixty_joint_clip_roundtrips_inside_every_tier_budget() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    for tier in TIERS {
        let encoded = encode(&source, tier).expect("encode");
        assert!(
            encoded.report.within_budget(),
            "{tier:?} reported over budget"
        );
        let decoded = decode(&encoded.bytes, &DecodeLimits::default()).expect("decode");
        assert_eq!(decoded.duration, source.duration);
        assert_eq!(decoded.joint_count, source.joint_count);
        assert_eq!(decoded.tracks.len(), source.tracks.len());
        assert_roundtrip(&source, &decoded, tier);
    }
}

#[test]
fn re_encoding_is_byte_identical() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    for tier in TIERS {
        let first = encode(&source, tier).expect("encode");
        let second = encode(&source, tier).expect("encode");
        assert_eq!(first.bytes, second.bytes, "{tier:?} is not deterministic");
        assert_eq!(first.report, second.report);
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the tier table is the point of this test; it is read by humans and by CI logs"
)]
fn q1_compresses_at_least_eight_times() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    let encoded = encode(&source, QualityTier::Q1).expect("encode");
    let ratio = encoded.report.compression_ratio();
    std::eprintln!(
        "Q1: {} -> {} bytes ({ratio:.2}x), keys {} -> {} ({:.1}%), segments {}",
        encoded.report.source_bytes,
        encoded.report.bytes,
        encoded.report.keys_before,
        encoded.report.keys_after,
        encoded.report.key_ratio() * 100.0,
        encoded.report.segments,
    );
    for tier in TIERS {
        let report = encode(&source, tier).expect("encode").report;
        std::eprintln!(
            "{tier:?}: {} bytes ({:.2}x) rot {:.4}° trans {:.6} scale {:.6} keys {} -> {}",
            report.bytes,
            report.compression_ratio(),
            report.max_rotation_error_degrees,
            report.max_translation_error,
            report.max_scale_error,
            report.keys_before,
            report.keys_after,
        );
    }
    // The design document asks Q1 for 8x to 15x; the synthetic clip is
    // deliberately hard (60 joints, 30 fps, mixed channels, accent motion), so
    // the floor is the band's low end.
    assert!(
        ratio >= 8.0,
        "Q1 ratio {ratio:.2} is below 8x ({} bytes)",
        encoded.report.bytes
    );
    let limits = DecodeLimits::default();
    let decoded = decode(&encoded.bytes, &limits).expect("decode");
    assert_roundtrip(&source, &decoded, QualityTier::Q1);
}

#[test]
fn every_page_survives_a_trip_through_the_page_api() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    let encoded = encode(&source, QualityTier::Q1).expect("encode");
    let limits = DecodeLimits::default();
    let whole = decode(&encoded.bytes, &limits).expect("decode");
    let mut rebuilt = Vec::new();
    for page in 0..whole.report.pages {
        let part = decode_page_range(&encoded.bytes, &limits, page).expect("page");
        assert_eq!(part.page_count, whole.report.pages);
        assert_eq!(part.index, page);
        assert!(!part.bytes.is_empty());
        rebuilt.extend_from_slice(&part.bytes);
    }
    assert_eq!(rebuilt.len(), whole.report.payload_bytes);
    let out_of_range = decode_page_range(&encoded.bytes, &limits, whole.report.pages);
    assert!(out_of_range.is_err(), "a missing page must not decode");
}

#[test]
fn a_flipped_payload_byte_fails_the_page_crc() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    let encoded = encode(&source, QualityTier::Q1).expect("encode");
    let limits = DecodeLimits::default();
    let decoded = decode(&encoded.bytes, &limits).expect("decode");
    // The page table sits right after the fixed header; walk it to find a byte
    // that belongs to page payload rather than to the table itself.
    let mut offset = prism_anim_compress::HEADER_LEN;
    // Joint count, duration and channel count precede the page table.
    for _ in 0..3 {
        offset += varint_len(&encoded.bytes, offset);
    }
    let table = varint_at(&encoded.bytes, offset);
    offset += varint_len(&encoded.bytes, offset);
    let mut total = 0usize;
    for _ in 0..table {
        let size = varint_at(&encoded.bytes, offset);
        offset += varint_len(&encoded.bytes, offset) + 4;
        total += size;
    }
    assert_eq!(table as usize, decoded.report.pages);
    assert_eq!(total, decoded.report.payload_bytes);
    let start = offset;
    let mut corrupted = encoded.bytes.clone();
    corrupted[start + 3] ^= 0x40;
    let error = decode(&corrupted, &limits).expect_err("corrupt page must not decode");
    assert!(
        error.to_string().contains("CRC32"),
        "unexpected error: {error}"
    );
    let page = decode_page_range(&corrupted, &limits, 0).expect_err("corrupt page");
    assert!(
        page.to_string().contains("CRC32"),
        "unexpected error: {page}"
    );
}

/// Reads the varint that starts at `offset`.
fn varint_at(bytes: &[u8], offset: usize) -> usize {
    let mut value = 0usize;
    let mut shift = 0u32;
    let mut index = offset;
    loop {
        let byte = bytes[index];
        value |= ((byte & 0x7F) as usize) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
        index += 1;
    }
}

/// Length in bytes of the varint that starts at `offset`.
fn varint_len(bytes: &[u8], offset: usize) -> usize {
    let mut index = offset;
    while bytes[index] & 0x80 != 0 {
        index += 1;
    }
    index - offset + 1
}

#[test]
fn decode_is_deterministic_and_reports_its_size() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    let encoded = encode(&source, QualityTier::Q0).expect("encode");
    let limits = DecodeLimits::default();
    let first = decode(&encoded.bytes, &limits).expect("decode");
    let second = decode(&encoded.bytes, &limits).expect("decode");
    assert_eq!(first, second);
    assert_eq!(first.report.bytes, encoded.bytes.len());
    assert_eq!(first.report.tracks, source.tracks.len());
    assert_eq!(first.report.tier, QualityTier::Q0);
    assert!(first.report.keys > 0);
}

#[test]
fn cyclic_clips_wrap_inside_the_budget() {
    let mut source = checked_synthetic_clip(&SynthSpec::standard());
    // Trim the clip so the authored last key leaves room for a wrap segment,
    // and pin the first key to tick zero by construction of the generator.
    source.looped = true;
    source.duration = Tick::new(2_100_000);
    let encoded = encode(&source, QualityTier::Q1).expect("encode");
    let decoded = decode(&encoded.bytes, &DecodeLimits::default()).expect("decode");
    assert!(decoded.looped);
    let ticks: Vec<Tick> = (0..=40).map(|index| Tick::new(index * 52_500)).collect();
    let translation = source
        .tracks
        .iter()
        .find_map(|track| match track {
            SourceTrack::Translation { joint: 0, keys } => Some(keys),
            _ => None,
        })
        .expect("joint zero translation");
    for tick in ticks {
        let expected = vec3_source_at(translation, tick, true, source.duration);
        let actual = decoded
            .sample_translation(0, tick)
            .expect("translation curve");
        let error = vec3_error(expected, actual);
        assert!(
            error <= QualityTier::Q1.max_translation(),
            "tick={} error={error}",
            tick.raw()
        );
    }
}

/// Builds a stream prologue with the given counts and no channels.
fn header(joints: u64, duration: u64, tracks: u64) -> Vec<u8> {
    let mut writer = ByteWriter::new();
    writer.write_bytes(&MAGIC);
    writer.write_u16_le(FORMAT_VERSION);
    writer.write_u16_le(0);
    writer.write_u8(QualityTier::Q1.code());
    writer.write_u8(0);
    writer.write_uvarint(joints);
    writer.write_uvarint(duration);
    writer.write_uvarint(tracks);
    writer.into_inner()
}

/// Wraps a channel body in the single-page container the encoder emits.
fn stream(joints: u64, duration: u64, tracks: u64, body: Vec<u8>) -> Vec<u8> {
    let mut writer = ByteWriter::new();
    writer.write_bytes(&header(joints, duration, tracks));
    writer.write_uvarint(1);
    writer.write_uvarint(body.len() as u64);
    writer.write_u32_le(crc32(&body));
    writer.write_bytes(&body);
    writer.into_inner()
}

fn constant_vector_channel(joint: u64, value: [f32; 3]) -> Vec<u8> {
    let mut writer = ByteWriter::new();
    writer.write_u8(ChannelKind::Translation.code());
    writer.write_uvarint(joint);
    writer.write_uvarint(1);
    for component in value {
        writer.write_f32_le(component);
    }
    writer.into_inner()
}

#[test]
fn malformed_corpus_fails_closed() {
    let limits = DecodeLimits::default();

    // Magic and version gates.
    let mut bad_magic = header(1, 1_000_000, 0);
    bad_magic[0] = b'X';
    assert!(decode(&bad_magic, &limits).is_err());

    let mut bad_version = header(1, 1_000_000, 0);
    bad_version[6] = 9;
    assert!(decode(&bad_version, &limits).is_err());

    let mut bad_flags = header(1, 1_000_000, 0);
    bad_flags[8] = 0xf0;
    assert!(decode(&bad_flags, &limits).is_err());

    let mut bad_tier = header(1, 1_000_000, 0);
    bad_tier[10] = 7;
    assert!(decode(&bad_tier, &limits).is_err());

    // Truncation at every prefix length.
    let valid = stream(1, 1_000_000, 1, constant_vector_channel(0, [0.0; 3]));
    assert!(decode(&valid, &limits).is_ok());
    for length in 0..valid.len() {
        assert!(
            decode(&valid[..length], &limits).is_err(),
            "prefix of {length} bytes decoded"
        );
    }

    // Trailing garbage.
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(decode(&trailing, &limits).is_err());

    // Absurd counts.
    assert!(decode(&header(u64::MAX, 1_000_000, 0), &limits).is_err());
    assert!(decode(&header(1, 0, 0), &limits).is_err());
    assert!(decode(&header(1, 1_000_000, u64::MAX), &limits).is_err());
    assert!(decode(&header(0, 1_000_000, 0), &limits).is_err());

    // NaN and infinite payloads.
    let nan = stream(
        1,
        1_000_000,
        1,
        constant_vector_channel(0, [f32::NAN, 0.0, 0.0]),
    );
    assert!(decode(&nan, &limits).is_err());
    let infinite = stream(
        1,
        1_000_000,
        1,
        constant_vector_channel(0, [f32::INFINITY, 0.0, 0.0]),
    );
    assert!(decode(&infinite, &limits).is_err());

    // Zero-length channel.
    let mut zero_keys = ByteWriter::new();
    zero_keys.write_u8(ChannelKind::Rotation.code());
    zero_keys.write_uvarint(0);
    zero_keys.write_uvarint(0);
    let zero_keys = stream(1, 1_000_000, 1, zero_keys.into_inner());
    assert!(decode(&zero_keys, &limits).is_err());

    // Duplicate tick (a zero delta).
    let mut duplicate = ByteWriter::new();
    duplicate.write_u8(ChannelKind::Translation.code());
    duplicate.write_uvarint(0);
    duplicate.write_uvarint(3);
    duplicate.write_uvarint(0);
    duplicate.write_uvarint(10);
    duplicate.write_uvarint(0);
    let duplicate = stream(1, 1_000_000, 1, duplicate.into_inner());
    assert!(decode(&duplicate, &limits).is_err());

    // Dangling joint reference.
    let dangling = stream(1, 1_000_000, 1, constant_vector_channel(3, [0.0; 3]));
    assert!(decode(&dangling, &limits).is_err());

    // Unsupported segment length.
    let mut bad_segment = ByteWriter::new();
    bad_segment.write_u8(ChannelKind::Translation.code());
    bad_segment.write_uvarint(0);
    bad_segment.write_uvarint(2);
    bad_segment.write_uvarint(0);
    bad_segment.write_uvarint(100);
    bad_segment.write_u8(7);
    let bad_segment = stream(1, 1_000_000, 1, bad_segment.into_inner());
    assert!(decode(&bad_segment, &limits).is_err());

    // Limits smaller than the stream.
    let tight = DecodeLimits::new(8, 1024, 4096, 4096);
    assert!(decode(&valid, &tight).is_err());
    let no_joints = DecodeLimits::new(1 << 20, 0, 4096, 4096);
    assert!(decode(&valid, &no_joints).is_err());
    let no_keys = DecodeLimits::new(1 << 20, 1024, 0, 4096);
    assert!(decode(&valid, &no_keys).is_err());
}

/// Fixed-seed xorshift so the mutation corpus is reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

#[test]
fn mutated_streams_never_panic_or_over_allocate() {
    let source = checked_synthetic_clip(&SynthSpec::standard());
    let valid = encode(&source, QualityTier::Q1).expect("encode").bytes;
    let limits = DecodeLimits::new(valid.len() + 4096, 1024, 1 << 16, 1 << 14);
    let mut rng = Rng(0x5eed_1234_9abc_def0);
    let mut accepted = 0usize;
    for round in 0..2000 {
        let mut bytes = valid.clone();
        let mutations = 1 + rng.below(4);
        for _ in 0..mutations {
            match rng.below(3) {
                0 => {
                    let index = rng.below(bytes.len());
                    bytes[index] ^= 1 << rng.below(8);
                }
                1 => {
                    let index = rng.below(bytes.len());
                    bytes[index] = rng.next() as u8;
                }
                _ => {
                    let index = rng.below(bytes.len());
                    bytes.truncate(index);
                }
            }
            if bytes.is_empty() {
                break;
            }
        }
        // The decoder must return a verdict, never panic or allocate wildly.
        if let Ok(decoded) = decode(&bytes, &limits) {
            accepted += 1;
            assert_eq!(decoded.report.bytes, bytes.len(), "round {round}");
            assert!(decoded.report.keys <= 1 << 16);
            // A stream that decodes must decode identically twice.
            let again = decode(&bytes, &limits).expect("second decode");
            assert_eq!(decoded, again, "round {round}");
        }
    }
    assert!(
        accepted < 2000,
        "every mutation was accepted, the corpus is not exercising rejection"
    );
}

#[test]
fn cyclic_flag_survives_the_roundtrip() {
    let mut clip = SourceClip::new(
        Tick::new(1_000_000),
        2,
        vec![SourceTrack::Translation {
            joint: 0,
            keys: (0..=4)
                .map(|index| {
                    Vec3Key::new(
                        Tick::new(index * 200_000),
                        Vec3::new(index as f32, 0.0, 0.0),
                    )
                })
                .collect(),
        }],
    )
    .expect("clip");
    clip.looped = true;
    let encoded = encode(&clip, QualityTier::Q2).expect("encode");
    let decoded = decode(&encoded.bytes, &DecodeLimits::default()).expect("decode");
    assert!(decoded.looped);
    assert_eq!(
        FLAG_LOOPED & prism_anim_compress::encode::flags_of(&clip),
        FLAG_LOOPED
    );
    let Some(prism_anim_compress::decode::DecodedTrack::Translation { curve, .. }) =
        decoded.track(0, ChannelKind::Translation)
    else {
        panic!("missing translation curve")
    };
    assert!(curve.is_cyclic());
    // Wrap segment: sampling the duration wraps back to the first key.
    let at_zero = curve.sample(Tick::ZERO);
    let at_end = curve.sample(Tick::new(1_000_000));
    assert!(vec3_error(at_zero, at_end) < 1e-3);
}

#[test]
fn rotation_only_clip_roundtrips() {
    let keys: Vec<QuatKey> = (0..=10)
        .map(|index| {
            let angle = prism_math::ops::sin(index as f32 * 0.11) * 0.8;
            QuatKey::new(
                Tick::new(index * 100_000),
                Quat::from_axis_angle(Vec3::new(0.2, 1.0, 0.1).normalize(), angle),
            )
        })
        .collect();
    let clip = SourceClip::new(
        Tick::new(1_000_000),
        1,
        vec![SourceTrack::Rotation {
            joint: 0,
            keys: keys.clone(),
        }],
    )
    .expect("clip");
    for tier in TIERS {
        let encoded = encode(&clip, tier).expect("encode");
        let decoded = decode(&encoded.bytes, &DecodeLimits::default()).expect("decode");
        for tick in (0..=10).map(|index| Tick::new(index * 100_000)) {
            let expected = quat_source_at(&keys, tick, false, clip.duration);
            let actual = decoded.sample_rotation(0, tick).expect("curve");
            let error = angle_between(expected, actual);
            assert!(
                error <= tier.max_rotation_radians(),
                "{tier:?} tick={} error={error}",
                tick.raw()
            );
        }
    }
}
