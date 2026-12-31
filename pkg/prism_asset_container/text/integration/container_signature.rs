//! Provenance evidence for the optional trailing signature segment.
//!
//! Every test uses only the published API. The signed layout is pinned by
//! comparing a signed container against the unsigned bytes it was built from, so
//! a change that moved an entry offset or rewrote a directory record would fail
//! here instead of silently invalidating every stored container. The tamper
//! evidence is exhaustive over single-byte edits (every byte of a small fixture,
//! plus every byte of the segment) rather than a sample, because a signature that
//! misses one byte is indistinguishable from no signature at all for the reader
//! that trusts it. Error cases assert the exact `ContainerError` so a rejection
//! can never be mistaken for a different failure, and the "forged scope" case
//! deliberately shows that the hash-only mount still succeeds: detecting a
//! consistently re-hashed foreign body needs the key, not the hashes.

extern crate alloc;

use alloc::sync::Arc;

use prism_asset::StableGuid;
use prism_asset_container::{
    sign_container, sign_container_with_limits, ChunkInput, ChunkPlanner, ChunkPolicy, Codec,
    ContainerError, ContainerReader, ContainerWriter, IncrementalPatch, MemoryRangeSource,
    PatchLimits, PatchUpdate, RangeSource, SignatureKey, SignatureLimits, SIGNATURE_SEGMENT_SIZE,
};

/// Key used by the tests that must verify successfully.
fn key() -> SignatureKey {
    SignatureKey::from_bytes([0x5A; 32])
}

/// A different key, used to prove the MAC is keyed.
fn other_key() -> SignatureKey {
    SignatureKey::from_bytes([0xA5; 32])
}

fn asset_id(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

/// Deterministic non-repeating payload bytes, so no stored range matches by
/// accident and an equal-length replacement cannot collide.
fn payload(len: usize, seed: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    let mut state = seed | 1;
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 24) as u8);
    }
    bytes
}

/// Three entries with distinct lengths, built through the public writer.
fn unsigned_container() -> Vec<u8> {
    let mut writer = ContainerWriter::new();
    writer
        .add(asset_id(0x11), payload(37, 1))
        .expect("add first entry");
    writer
        .add(asset_id(0x22), payload(64, 2))
        .expect("add second entry");
    writer
        .add(asset_id(0x33), payload(9, 3))
        .expect("add third entry");
    writer.finish().expect("encode container")
}

/// A version-2 chunk-table container, so the signature is not implicitly tied to
/// the per-payload layout.
fn chunk_container() -> Vec<u8> {
    let entries = [
        (asset_id(0x41), payload(70_000, 7)),
        (asset_id(0x42), payload(1_234, 8)),
    ];
    let policy = ChunkPolicy {
        max_chunk_size: 128 * 1024,
        chunk_alignment: 4096,
        max_chunks: usize::MAX,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(entries.iter().map(|(guid, bytes)| ChunkInput {
            guid: *guid,
            size: bytes.len() as u64,
            alignment: 1,
            dependencies: Vec::new(),
            priority: 0,
        }))
        .expect("plan chunks");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(guid, bytes).expect("add entry");
    }
    // A chunk *plan* alone still emits the flat version-1 layout; only the
    // compression path writes the version-2 chunk table that patches and the mmap
    // directory view require. `Codec::Raw` keeps the payload bytes unchanged.
    writer
        .finish_with_chunk_compression(&plan, 4096, Codec::Raw)
        .expect("encode chunk container")
}

/// The little-endian `u16` value a one-byte `^ 0xFF` edit produces at `index`
/// of a field that originally held `1`.
fn flipped_word(index: usize) -> u16 {
    1 ^ (0xFF_u16 << (8 * index))
}

/// The scope a correct signature must declare for `body`, recomputed here so the
/// test does not read the expectation back out of the implementation.
fn expected_entry_digest_bytes(entry_count: u64) -> u64 {
    4 + 56 * entry_count
}

#[test]
fn signed_bytes_are_the_unsigned_bytes_plus_one_trailing_segment() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    // The segment appends; it never relocates. Every byte a v1 reader validated
    // before is still at the same offset, bit for bit.
    assert_eq!(signed.len(), body.len() + SIGNATURE_SEGMENT_SIZE);
    assert_eq!(&signed[..body.len()], &body[..]);
    assert_eq!(&signed[body.len()..body.len() + 8], b"PRSMSIGN");

    let unsigned_reader = ContainerReader::new(body.clone()).expect("mount unsigned");
    let signed_reader = ContainerReader::new(signed.clone()).expect("mount signed");
    assert!(unsigned_reader.signature().is_none());
    let signature = signed_reader.signature().expect("signature present");
    assert_eq!(signature.segment_offset, body.len() as u64);
    assert_eq!(signature.scope.covered_len, body.len() as u64);
    assert_eq!(signature.scope.container_version, 1);
    assert_eq!(signature.scope.entry_count, 3);
    assert_eq!(signature.scope.chunk_count, 0);

    // The validated logical view is identical, so the segment cannot be hiding a
    // rewritten directory.
    assert_eq!(
        unsigned_reader.guids().collect::<Vec<_>>(),
        signed_reader.guids().collect::<Vec<_>>()
    );
    for guid in unsigned_reader.guids() {
        let before = unsigned_reader.entry(guid).expect("unsigned entry");
        let after = signed_reader.entry(guid).expect("signed entry");
        assert_eq!(before, after, "entry metadata must not move when signing");
        let mut left = vec![0_u8; before.raw_len as usize];
        let mut right = vec![0_u8; after.raw_len as usize];
        unsigned_reader
            .read_range(guid, 0, &mut left)
            .expect("read unsigned");
        signed_reader
            .read_range(guid, 0, &mut right)
            .expect("read signed");
        assert_eq!(left, right, "payload bytes must be unchanged");
    }

    // Signing an already signed container is refused rather than nesting.
    assert_eq!(
        sign_container(&signed, &key()),
        Err(ContainerError::SignatureAlreadyPresent)
    );
}

#[test]
fn correct_key_verifies_and_hash_only_mount_does_not() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    let reader = ContainerReader::open_verified_signed(signed.clone(), &key())
        .expect("verified signed mount");
    let signature = reader.signature().expect("signature present");
    assert_eq!(signature.scope.covered_len, body.len() as u64);

    // The hash-only mount succeeds without any key: it never claimed to
    // authenticate, which is why the fail-closed entry point exists.
    let unauthenticated = ContainerReader::new(signed).expect("hash-only mount");
    assert!(
        unauthenticated.verify_signature(&key()).is_ok(),
        "explicit verification succeeds after a hash-only mount"
    );
    assert_eq!(
        unauthenticated.verify_signature(&other_key()),
        Err(ContainerError::SignatureVerifyFailed)
    );
}

#[test]
fn wrong_key_and_empty_secret_are_rejected() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    assert_eq!(
        ContainerReader::open_verified_signed(signed.clone(), &other_key())
            .err()
            .expect("wrong key rejected"),
        ContainerError::SignatureVerifyFailed
    );
    // A single flipped key bit is enough: the MAC has no error tolerance.
    let mut nibbled = [0x5A; 32];
    nibbled[0] ^= 1;
    assert_eq!(
        ContainerReader::open_verified_signed(signed, &SignatureKey::from_bytes(nibbled))
            .err()
            .expect("one-bit key change rejected"),
        ContainerError::SignatureVerifyFailed
    );

    assert_eq!(
        SignatureKey::from_secret(b"").err().expect("empty secret"),
        ContainerError::SignatureKeyInvalid
    );
    // Derivation is deterministic and secret-dependent.
    let derived = SignatureKey::from_secret(b"publisher secret").expect("derive key");
    assert_eq!(
        derived,
        SignatureKey::from_secret(b"publisher secret").expect("derive key again")
    );
    assert_ne!(derived, SignatureKey::from_secret(b"other secret").unwrap());
    // The key never renders its material into a log line.
    assert_eq!(format!("{derived:?}"), "SignatureKey(<redacted>)");
}

#[test]
fn every_signature_segment_byte_flip_is_rejected() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");
    let tail = body.len();
    let mut exact_variants = 0_usize;

    for offset in 0..SIGNATURE_SEGMENT_SIZE {
        let mut tampered = signed.clone();
        tampered[tail + offset] ^= 0xFF;
        let error = ContainerReader::open_verified_signed(tampered, &key())
            .err()
            .unwrap_or_else(|| panic!("segment byte {offset} was accepted"));

        // Each field must fail for its own reason, not because the whole segment
        // collapsed into "unsigned": magic, version, algorithm, flags and
        // reserved bytes are framing; scope fields are claims; the MAC is the
        // key test.
        let expected = match offset {
            0..=7 => None,
            8..=9 => Some(ContainerError::SignatureUnsupportedVersion(flipped_word(
                offset - 8,
            ))),
            10..=11 => Some(ContainerError::SignatureUnsupportedAlgorithm(flipped_word(
                offset - 10,
            ))),
            12..=15 => Some(ContainerError::SignatureCorrupt),
            16..=25 | 28..=99 => Some(ContainerError::SignatureScopeMismatch),
            26..=27 => Some(ContainerError::SignatureCorrupt),
            100..=131 => Some(ContainerError::SignatureVerifyFailed),
            _ => unreachable!("segment offsets are bounded"),
        };
        if let Some(expected) = expected {
            assert_eq!(
                error, expected,
                "segment byte {offset} produced an unexpected rejection"
            );
            exact_variants += 1;
        } else {
            // Flipping the magic removes the segment entirely, so the v1 header's
            // declared length no longer matches the file: still a hard error, and
            // never a silently unsigned mount.
            assert!(
                !matches!(
                    error,
                    ContainerError::SignatureVerifyFailed | ContainerError::SignatureScopeMismatch
                ),
                "a broken magic must fail before any signature comparison"
            );
        }
    }
    assert_eq!(exact_variants, SIGNATURE_SEGMENT_SIZE - 8);
}

#[test]
fn every_body_byte_flip_is_rejected_by_signed_open() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");
    let mut caught_by_mount = 0_usize;
    let mut caught_by_verification = 0_usize;

    for offset in 0..body.len() {
        let mut tampered = signed.clone();
        tampered[offset] ^= 0xFF;
        match ContainerReader::open_verified_signed(tampered, &key()) {
            Ok(_) => panic!("body byte {offset} was accepted by the signed mount"),
            Err(ContainerError::SignatureScopeMismatch) => caught_by_verification += 1,
            Err(_) => caught_by_mount += 1,
        }
    }

    // Every byte is rejected, which is the property a trusting reader needs. The
    // split is reported rather than assumed: for a content-addressed container a
    // single-byte edit is already caught by the declared lengths, the zeroed
    // padding and the per-entry hashes, so `caught_by_verification` is zero here.
    // That is exactly why the foreign-body case below is the test that proves the
    // signature adds something: replacing the whole body with a different but
    // internally perfect container defeats every hash check by construction.
    assert_eq!(caught_by_mount + caught_by_verification, body.len());
    assert_eq!(
        caught_by_verification, 0,
        "if a body edit starts reaching the signature comparison, this fixture's \
         damage is no longer fully covered by the existing validation"
    );
}

#[test]
fn truncated_signed_container_is_rejected() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    // Removing the whole segment leaves a valid unsigned container, so the
    // fail-closed mount must still refuse it.
    let stripped = &signed[..body.len()];
    assert_eq!(
        ContainerReader::open_verified_signed(stripped, &key())
            .err()
            .expect("stripped signature rejected"),
        ContainerError::SignatureMissing
    );
    assert!(
        ContainerReader::new(stripped).is_ok(),
        "the unsigned container itself remains readable"
    );

    // Any shorter cut either truncates the segment (no magic at the tail, so the
    // signature is missing) or truncates the body (a parse failure).
    for cut in 1..=SIGNATURE_SEGMENT_SIZE {
        let tampered = &signed[..signed.len() - cut];
        assert!(
            ContainerReader::open_verified_signed(tampered, &key()).is_err(),
            "truncating {cut} bytes must fail the signed mount"
        );
    }
    // Truncating inside the body is also refused.
    for cut in 1..=32 {
        let tampered = &signed[..body.len() - cut];
        assert!(
            ContainerReader::open_verified_signed(tampered, &key()).is_err(),
            "truncating {cut} body bytes must fail"
        );
    }
}

#[test]
fn forged_scope_is_rejected_while_hash_only_mount_succeeds() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");
    let tail = body.len();

    // Each case rewrites one authenticated claim. The MAC still covers the
    // original claim bytes, so no rewrite can be made consistent without the key.
    // `covered_len` is framing rather than a claim: a segment that does not end
    // exactly where it says it does is not a well-formed segment, so even the
    // hash-only mount refuses it. Asserting that separately keeps the two layers
    // distinguishable.
    let mut bad_range = signed.clone();
    bad_range[tail + 16] ^= 0x01;
    assert_eq!(
        ContainerReader::new(bad_range.clone())
            .err()
            .expect("malformed segment framing rejected"),
        ContainerError::SignatureScopeMismatch
    );

    let cases: [(usize, u8, &str); 4] = [
        (28, signed[tail + 28] ^ 0x01, "entry_count"),
        (32, signed[tail + 32] ^ 0x01, "chunk_count"),
        (36, signed[tail + 36] ^ 0x01, "content_hash"),
        (68, signed[tail + 68] ^ 0x01, "entry_table_digest"),
    ];
    for (offset, replacement, field) in cases {
        let mut tampered = signed.clone();
        tampered[tail + offset] = replacement;
        assert_eq!(
            ContainerReader::open_verified_signed(tampered.clone(), &key())
                .err()
                .unwrap_or_else(|| panic!("forged {field} was accepted")),
            ContainerError::SignatureScopeMismatch,
            "forged {field} must report a scope mismatch"
        );
        // The hash-only mount still succeeds: the body was not touched, so this
        // is exactly the case that hashes cannot decide and a key can.
        assert!(
            ContainerReader::new(tampered).is_ok(),
            "forging {field} must not be caught by hashes alone, or the test proves nothing"
        );
    }
}

#[test]
fn replacement_with_a_valid_foreign_body_is_rejected() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    // A second container that is internally perfect but built from different
    // payload bytes and with the same entry count and lengths.
    let mut foreign_writer = ContainerWriter::new();
    foreign_writer
        .add(asset_id(0x11), payload(37, 0x71))
        .expect("foreign first");
    foreign_writer
        .add(asset_id(0x22), payload(64, 0x72))
        .expect("foreign second");
    foreign_writer
        .add(asset_id(0x33), payload(9, 0x73))
        .expect("foreign third");
    let foreign = foreign_writer.finish().expect("foreign container");
    assert_eq!(foreign.len(), body.len());
    // The replacement body passes every integrity check on its own.
    assert!(ContainerReader::new(foreign.clone()).is_ok());

    // Splice the trusted signature onto the foreign body.
    let mut spliced = foreign.clone();
    spliced.extend_from_slice(&signed[body.len()..]);
    assert_eq!(
        ContainerReader::open_verified_signed(spliced.clone(), &key())
            .err()
            .expect("spliced container rejected"),
        ContainerError::SignatureScopeMismatch
    );

    // Replacing only the entry table digest leaves the body hash matching, so the
    // two claims independently cover the container: this case pins the entry
    // summary, which the content hash alone would not distinguish from an
    // equally sized body whose entries were reordered or re-hashed.
    let mut digest_only = signed.clone();
    let entry_digest_offset = body.len() + 68;
    digest_only[entry_digest_offset] ^= 0x01;
    assert_eq!(
        ContainerReader::open_verified_signed(digest_only, &key())
            .err()
            .expect("entry digest forged"),
        ContainerError::SignatureScopeMismatch
    );
}

#[test]
fn signature_limits_reject_one_byte_below_the_requirement() {
    let body = unsigned_container();
    let entry_bytes = expected_entry_digest_bytes(3);
    let exact = SignatureLimits {
        max_covered_bytes: body.len() as u64,
        max_segment_bytes: SIGNATURE_SEGMENT_SIZE as u64,
        max_entry_digest_bytes: entry_bytes,
    };
    let signed = sign_container_with_limits(&body, &key(), exact).expect("sign at the limit");

    // Exactly at every limit is accepted.
    ContainerReader::open_verified_signed(signed.clone(), &key()).expect("mount");
    let reader = ContainerReader::new(signed).expect("mount");
    reader
        .verify_signature_with_limits(&key(), exact)
        .expect("verify at the limit");

    // One byte below each limit is refused, and each refusal names its resource.
    let signing_cases = [
        (
            SignatureLimits {
                max_covered_bytes: body.len() as u64 - 1,
                ..exact
            },
            "signature covered bytes",
        ),
        (
            SignatureLimits {
                max_segment_bytes: SIGNATURE_SEGMENT_SIZE as u64 - 1,
                ..exact
            },
            "signature segment bytes",
        ),
        (
            SignatureLimits {
                max_entry_digest_bytes: entry_bytes - 1,
                ..exact
            },
            "signature entry digest bytes",
        ),
    ];
    for (limits, resource) in signing_cases {
        match sign_container_with_limits(&body, &key(), limits) {
            Err(ContainerError::ResourceLimit {
                resource: reached, ..
            }) => assert_eq!(reached, resource),
            other => panic!("expected a resource limit for {resource}, got {other:?}"),
        }
    }

    let signed = sign_container(&body, &key()).expect("sign container");
    let reader = ContainerReader::new(signed).expect("mount");
    for (limits, resource) in signing_cases {
        match reader.verify_signature_with_limits(&key(), limits) {
            Err(ContainerError::ResourceLimit {
                resource: reached, ..
            }) => assert_eq!(reached, resource),
            other => panic!("expected a resource limit for {resource}, got {other:?}"),
        }
    }
}

#[test]
fn signing_twice_is_byte_identical() {
    let body = unsigned_container();
    let first = sign_container(&body, &key()).expect("sign once");
    let second = sign_container(&body, &key()).expect("sign twice");
    assert_eq!(first, second, "the writer is deterministic byte for byte");

    // The same signed bytes verify every time: no state is carried in the writer.
    for _ in 0..2 {
        ContainerReader::open_verified_signed(first.clone(), &key()).expect("verify");
    }

    // A different key changes only the MAC field, not the claims.
    let other = sign_container(&body, &other_key()).expect("sign with other key");
    assert_eq!(other.len(), first.len());
    let claims = body.len();
    assert_eq!(&other[..claims], &first[..claims]);
    assert_eq!(&other[claims..claims + 100], &first[claims..claims + 100]);
    assert_ne!(&other[claims + 100..], &first[claims + 100..]);
}

#[test]
fn signed_patched_container_covers_the_patch_bytes() {
    // Incremental patches target the version-2 chunk layout, so the base is a
    // chunk-table container; signing must cover the appended patch bytes too.
    let base = chunk_container();
    let base_entry_count = ContainerReader::new(base.clone())
        .expect("mount base")
        .info()
        .entry_count;
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");
    assert_eq!(
        base_reader.info().version,
        2,
        "patch base must be version 2"
    );
    let patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert(asset_id(0x41), &payload(23, 0xEE))],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");
    assert!(patched.len() > base.len());

    let signed = sign_container(&patched, &key()).expect("sign patched container");
    let reader =
        ContainerReader::open_verified_signed(signed.clone(), &key()).expect("verify patched");
    assert!(reader.has_incremental_patch());
    let signature = reader.signature().expect("signature present");
    // The covered range is the whole patched file, not just the base container:
    // an appended patch is not outside the signature.
    assert_eq!(signature.scope.covered_len, patched.len() as u64);
    assert!(signature.scope.covered_len > base.len() as u64);
    // An upsert of an existing guid keeps the logical entry count unchanged, so
    // the count alone cannot witness the patch: the covered range must.
    assert_eq!(signature.scope.entry_count, base_entry_count);

    // Editing a byte inside the patch region is refused by the signed mount.
    assert!(
        ContainerReader::open_verified_signed(
            {
                let mut tampered = signed.clone();
                tampered[base.len() + 112] ^= 0xFF;
                tampered
            },
            &key()
        )
        .is_err(),
        "a patch byte edit must be rejected"
    );
}

#[test]
fn stale_signature_after_appending_a_patch_is_rejected() {
    let base = chunk_container();
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");
    let first_patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert(asset_id(0x41), &payload(11, 0x31))],
        PatchLimits::default(),
    )
    .expect("build first patch");
    let once = first_patch.apply(&base_reader).expect("apply first patch");
    let signed = sign_container(&once, &key()).expect("sign once-patched container");

    // Appending a second patch after the segment is refused. The refusal comes
    // from the base parser rather than the signature probe: a patch may only
    // follow a container body, and the trailing segment is not one, so the file
    // is not "an older container with a newer patch" but simply malformed.
    let once_reader = ContainerReader::new(signed.clone()).expect("mount signed");
    let second_patch = IncrementalPatch::build(
        &once_reader,
        &[PatchUpdate::upsert(asset_id(0x42), &payload(5, 0x32))],
        PatchLimits::default(),
    )
    .expect("build second patch");
    let mut appended = signed.clone();
    appended.extend_from_slice(second_patch.segment());
    assert_eq!(
        ContainerReader::open_verified_signed(appended.clone(), &key())
            .err()
            .expect("patch appended after the segment rejected"),
        ContainerError::InvalidHeader
    );
    // The hash-only mount refuses it for the same reason: no reader can attach a
    // patch to a body that has a segment in between.
    assert!(ContainerReader::new(appended).is_err());

    // Splicing the old segment back onto the end of the twice-patched file is the
    // "stale but intact segment" attack: framing parses, and the declared range
    // no longer matches the range the segment occupies.
    let twice = second_patch
        .apply(&once_reader)
        .expect("apply second patch");
    let mut stale = twice;
    stale.extend_from_slice(&signed[once.len()..]);
    assert_eq!(
        ContainerReader::open_verified_signed(stale, &key())
            .err()
            .expect("stale signature rejected"),
        ContainerError::SignatureScopeMismatch
    );
}

#[test]
fn chunk_layout_container_signs_and_verifies() {
    let body = chunk_container();
    let unsigned = ContainerReader::new(body.clone()).expect("mount chunk container");
    assert_eq!(unsigned.info().version, 2);
    assert!(unsigned.info().chunk_count > 0);

    let signed = sign_container(&body, &key()).expect("sign chunk container");
    let reader = ContainerReader::open_verified_signed(signed, &key()).expect("verify chunk");
    let signature = reader.signature().expect("signature present");
    assert_eq!(signature.scope.container_version, 2);
    assert_eq!(signature.scope.chunk_count, unsigned.info().chunk_count);
    assert_eq!(signature.scope.covered_len, body.len() as u64);
    for guid in unsigned.guids() {
        // Compare through the entry metadata and one decoded read per entry,
        // which exercises the chunk path without copying the whole 70 KiB entry
        // into the test heap for a comparison that hashes would already cover.
        assert_eq!(
            unsigned.entry(guid),
            reader.entry(guid),
            "chunk-layout entry metadata must be unchanged"
        );
        let info = unsigned.entry(guid).expect("entry");
        let mut bytes = vec![0_u8; info.raw_len as usize];
        reader
            .read_range(guid, 0, &mut bytes)
            .expect("decode chunked entry through the signed mount");
        assert_eq!(
            blake3::hash(&bytes),
            blake3::Hash::from_bytes(info.hash),
            "decoded chunked payload must still match its recorded hash"
        );
    }
}

#[test]
fn range_source_mount_verifies_signature() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    let source: Arc<dyn RangeSource> = Arc::new(MemoryRangeSource::new(signed.clone()));
    let reader = ContainerReader::from_range_source_verified_signed(source, &key())
        .expect("verified range mount");
    let signature = reader.signature().expect("signature present");
    assert_eq!(signature.scope.covered_len, body.len() as u64);
    let guid = reader.guids().next().expect("an entry");
    let mut bytes = vec![0_u8; reader.entry(guid).expect("entry").raw_len as usize];
    reader
        .read_range(guid, 0, &mut bytes)
        .expect("read through range source");
    assert_eq!(bytes, payload(37, 1));

    let source: Arc<dyn RangeSource> = Arc::new(MemoryRangeSource::new(signed));
    assert_eq!(
        ContainerReader::from_range_source_verified_signed(source, &other_key())
            .err()
            .expect("wrong key on the range path"),
        ContainerError::SignatureVerifyFailed
    );

    // The unsigned path keeps working unchanged through the same entry point.
    let source: Arc<dyn RangeSource> = Arc::new(MemoryRangeSource::new(body));
    assert!(ContainerReader::from_shared_range_source(source).is_ok());
}

#[test]
fn signing_does_not_move_any_entry_offset() {
    let body = unsigned_container();
    let signed = sign_container(&body, &key()).expect("sign container");
    let unsigned = ContainerReader::new(body.clone()).expect("mount unsigned");
    let signed_reader = ContainerReader::new(signed).expect("mount signed");

    for guid in unsigned.guids() {
        let before = unsigned.entry(guid).expect("unsigned entry");
        let after = signed_reader.entry(guid).expect("signed entry");
        assert_eq!(before.offset, after.offset);
        assert_eq!(before.stored_len, after.stored_len);
        assert_eq!(before.raw_offset, after.raw_offset);
        assert_eq!(before.hash, after.hash);
        // The signed file is longer, so a trust anchor cannot be a whole-file
        // length check; the signature declares its own covered range instead.
        assert!(after.offset < body.len() as u64);
    }
    assert_eq!(unsigned.info().total_len + SIGNATURE_SEGMENT_SIZE as u64, {
        let total = signed_reader.info().total_len;
        total + SIGNATURE_SEGMENT_SIZE as u64
    });
    // The declared container length is the base length, not the file length.
    assert_eq!(signed_reader.info().total_len, body.len() as u64);
}

#[test]
fn signing_rejects_bodies_that_do_not_mount() {
    let body = unsigned_container();
    // A body the reader would refuse can never be signed, because signing mounts
    // it first: a writer cannot emit a signature over bytes no reader accepts.
    assert_eq!(
        sign_container(&body[..body.len() - 1], &key()),
        Err(ContainerError::Truncated)
    );
    assert!(sign_container(&[], &key()).is_err());

    // A short buffer cannot hold a segment, so the probe never fires and the
    // failure is the ordinary parse error rather than a signature error.
    let short = [0_u8; 64];
    assert_eq!(
        ContainerReader::open_verified_signed(&short[..], &key())
            .err()
            .expect("short buffer"),
        ContainerError::BadMagic
    );
}
