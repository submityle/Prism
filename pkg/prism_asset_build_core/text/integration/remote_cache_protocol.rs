//! Evidence for the remote build-artifact cache protocol layer.
//!
//! The contract under test is not "the cache is fast" but "the cache cannot
//! silently corrupt or half-apply a build". Concretely:
//!
//! - every accepted frame is canonical: decoding and re-encoding it yields the
//!   exact bytes it came from, and any mutation of those bytes is refused;
//! - a body that contradicts its own listing is representable (a peer must be
//!   able to send it) but never accepted, so a poisoned reply cannot reach the
//!   local content-addressed store;
//! - every degradation is reported under exactly one cause and falls back to a
//!   local build;
//! - a refused request leaves both the peer and the local sink bit-for-bit
//!   unchanged, including every budget dimension at its boundary minus one;
//! - planning and reporting are pure functions of their inputs, so two runs over
//!   the same batch produce identical values.

use prism_asset_build_core::cas::ContentAddressedStore;
use prism_asset_build_core::remote_cache::{
    download_exchange_cost, probe_exchange_cost, ArtifactListing, ArtifactSink, BudgetLedger,
    CasSink, CommittedArtifactView, CommittedArtifacts, FetchOutcome, Frame, FrameError,
    FramePayload, LocalArtifact, MemoryArtifactSink, MemoryTransport, RefusalCause,
    RemoteCacheBudget, RemoteCacheSession, TransportError, UploadOutcome, FRAME_HEADER_BYTES,
    FRAME_MAGIC, FRAME_OVERHEAD_BYTES, FRAME_TRAILER_BYTES, FRAME_VERSION,
};
use prism_asset_build_core::types::{
    ArtifactDescriptor, ArtifactKey, ArtifactStorageClass, AssetId, BuildRevision, Manifest,
    ManifestEntry,
};

type Test<T> = Result<T, Box<dyn std::error::Error>>;

/// The checksum domain, duplicated on purpose: a test that recomputed trailers
/// through the production helper could not detect a change to the wire format.
const CHECKSUM_CONTEXT: &str = "Prism.AssetBuild.RemoteCache.Frame.v1";

/// An artifact key whose bytes are all `byte`, so keys are readable in failures.
fn key_of(byte: u8) -> ArtifactKey {
    ArtifactKey([byte; 32])
}

/// The BLAKE3 frame trailer over header plus payload.
fn trailer(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(CHECKSUM_CONTEXT);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Recomputes the trailer so a hand-built mutation is otherwise canonical.
///
/// This is how the "a canonical frame carrying a bad payload" cases are built:
/// only a *well-formed* frame can reach the payload parser, so a broken trailer
/// would prove nothing about payload validation.
fn reseal(bytes: &mut [u8]) {
    let signed = bytes.len().saturating_sub(FRAME_TRAILER_BYTES);
    let (signed_bytes, trailer_bytes) = bytes.split_at_mut(signed);
    let fresh = trailer(signed_bytes);
    trailer_bytes.copy_from_slice(&fresh);
}

/// A committed index holding one key with the listing of `bytes`.
fn committed_one(key: ArtifactKey, bytes: &[u8]) -> CommittedArtifacts {
    CommittedArtifacts::new([(key, ArtifactListing::of(bytes))])
}

/// One canonical frame of each message class, for round-trip coverage.
fn sample_frames(bytes: &[u8]) -> Test<Vec<Frame>> {
    let key = key_of(0x11);
    let listing = ArtifactListing::of(bytes);
    Ok(vec![
        Frame::probe_request(key),
        Frame::probe_response(key, None),
        Frame::probe_response(key, Some(listing)),
        Frame::upload_request(key, listing, bytes.to_vec())?,
        Frame::upload_response(
            key,
            prism_asset_build_core::remote_cache::UploadStatus::Stored,
        ),
        Frame::download_request(key),
        Frame::download_response(key, listing, bytes.to_vec())?,
    ])
}

// ---------------------------------------------------------------------------
// Canonical framing
// ---------------------------------------------------------------------------

/// Every message class survives encode -> decode -> encode byte-for-byte.
#[test]
fn every_message_class_round_trips_to_identical_bytes() -> Test<()> {
    for frame in sample_frames(&[0xAB; 40])? {
        let encoded = frame.encode()?;
        let decoded = Frame::decode(&encoded)?;
        assert_eq!(decoded, frame, "decoded frame differs from its source");
        assert_eq!(
            decoded.encode()?,
            encoded,
            "re-encode differs from the wire"
        );
        assert_eq!(encoded.len(), frame.wire_len());
        assert_eq!(encoded.len(), FRAME_OVERHEAD_BYTES + frame.payload_len());
        assert_eq!(&encoded[..FRAME_MAGIC.len()], &FRAME_MAGIC[..]);
        assert_eq!(
            u16::from_le_bytes([encoded[8], encoded[9]]),
            FRAME_VERSION,
            "version field is not the current version"
        );
    }
    Ok(())
}

/// Parity bits inside a key are content, not padding: two frames that differ in
/// one bit are different messages and must survive as such.
#[test]
fn bytes_differing_in_one_payload_bit_decode_differently() -> Test<()> {
    let key = key_of(0x22);
    let listing = ArtifactListing::of(b"payload");
    let frame = Frame::download_response(key, listing, b"payload".to_vec())?;
    let encoded = frame.encode()?;
    let mut other = encoded.clone();
    // Flip a blob bit, then reseal so the frame is otherwise canonical.
    let blob_at = FRAME_HEADER_BYTES + 32 + 32 + 8;
    other[blob_at] ^= 0x01;
    reseal(&mut other);
    let decoded = Frame::decode(&other)?;
    assert_ne!(
        decoded, frame,
        "a changed blob bit must belong to a different message"
    );
    Ok(())
}

/// Any single-bit mutation of a canonical frame is refused. This covers the
/// magic, version, kind, role, reserved word, length, payload, and trailer: the
/// trailer makes "accept a changed bit anywhere" impossible by construction.
#[test]
fn every_single_bit_mutation_is_refused() -> Test<()> {
    let frame = Frame::download_response(
        key_of(0x33),
        ArtifactListing::of(&[0x5A; 24]),
        vec![0x5A; 24],
    )?;
    let encoded = frame.encode()?;
    for byte_at in 0..encoded.len() {
        for bit in 0..8 {
            let mut mutated = encoded.clone();
            mutated[byte_at] ^= 1 << bit;
            assert!(
                Frame::decode(&mutated).is_err(),
                "mutation of byte {byte_at} bit {bit} was accepted"
            );
        }
    }
    Ok(())
}

/// Every proper prefix is refused, so a truncated or partially delivered frame
/// can never be read as a shorter valid one.
#[test]
fn every_truncated_prefix_is_refused() -> Test<()> {
    let frame = Frame::upload_request(
        key_of(0x44),
        ArtifactListing::of(&[0x01; 33]),
        vec![0x01; 33],
    )?;
    let encoded = frame.encode()?;
    for prefix in 0..encoded.len() {
        assert!(
            Frame::decode(&encoded[..prefix]).is_err(),
            "prefix of {prefix} bytes was accepted"
        );
    }
    Ok(())
}

/// A version this decoder does not speak is named explicitly rather than being
/// treated as a corrupt frame, so a peer rolls forward visibly.
#[test]
fn unknown_version_is_refused_explicitly() -> Test<()> {
    let mut encoded = Frame::probe_request(key_of(0x55)).encode()?;
    encoded[8] = 2;
    reseal(&mut encoded);
    assert_eq!(
        Frame::decode(&encoded),
        Err(FrameError::UnsupportedVersion { found: 2 })
    );
    Ok(())
}

/// The reserved word must be zero: an unknown field is refused, never ignored,
/// so a future extension cannot be silently dropped by an old peer.
#[test]
fn nonzero_reserved_word_is_refused() -> Test<()> {
    let mut encoded = Frame::probe_request(key_of(0x66)).encode()?;
    encoded[12] = 1;
    reseal(&mut encoded);
    assert_eq!(
        Frame::decode(&encoded),
        Err(FrameError::ReservedNotZero { found: 1 })
    );
    Ok(())
}

/// Unknown kind and role codes are refused by name, before any payload is read.
#[test]
fn unknown_kind_and_role_are_refused() -> Test<()> {
    let base = Frame::probe_request(key_of(0x77)).encode()?;

    let mut bad_kind = base.clone();
    bad_kind[10] = 9;
    reseal(&mut bad_kind);
    assert!(matches!(
        Frame::decode(&bad_kind),
        Err(FrameError::UnknownKind { found: 9 })
    ));

    let mut bad_role = base;
    bad_role[11] = 7;
    reseal(&mut bad_role);
    assert!(matches!(
        Frame::decode(&bad_role),
        Err(FrameError::UnknownRole { found: 7 })
    ));
    Ok(())
}

/// A declared length that disagrees with the bytes present is refused, in both
/// directions: a short stream cannot borrow bytes from a longer frame, and extra
/// trailing bytes cannot ride along unread.
#[test]
fn declared_length_must_equal_bytes_present() -> Test<()> {
    let encoded = Frame::probe_request(key_of(0x88)).encode()?;

    let mut too_long = encoded.clone();
    too_long[16] = too_long[16].saturating_add(1);
    reseal(&mut too_long);
    assert!(matches!(
        Frame::decode(&too_long),
        Err(FrameError::LengthMismatch { .. })
    ));

    let mut extra = encoded;
    extra.push(0x00);
    assert!(matches!(
        Frame::decode(&extra),
        Err(FrameError::LengthMismatch { .. })
    ));
    Ok(())
}

/// A declared payload beyond the admission cap is refused before allocation, so
/// a hostile length field cannot make the decoder reserve gigabytes.
#[test]
fn payload_length_beyond_cap_is_refused() -> Test<()> {
    let mut encoded = Frame::probe_request(key_of(0x99)).encode()?;
    let over_cap =
        u32::try_from(prism_asset_build_core::remote_cache::FRAME_MAX_PAYLOAD_BYTES + 1)?;
    encoded[16..20].copy_from_slice(&over_cap.to_le_bytes());
    reseal(&mut encoded);
    assert!(matches!(
        Frame::decode(&encoded),
        Err(FrameError::PayloadTooLarge { .. })
    ));
    Ok(())
}

/// A canonical frame whose payload violates its own domain is refused. These are
/// the cases a checksum cannot catch, so the parser must: an out-of-range
/// presence flag, an unknown upload status, and a blob whose length contradicts
/// the listing it carries.
#[test]
fn canonical_frames_with_malformed_payloads_are_refused() -> Test<()> {
    // Presence byte outside {absent, present}.
    let mut probe =
        Frame::probe_response(key_of(0xAA), Some(ArtifactListing::of(b"x"))).encode()?;
    probe[FRAME_HEADER_BYTES + 32] = 2;
    reseal(&mut probe);
    assert!(matches!(
        Frame::decode(&probe),
        Err(FrameError::MalformedPayload(_))
    ));

    // Upload status outside {stored, duplicate}.
    let mut upload = Frame::upload_response(
        key_of(0xBB),
        prism_asset_build_core::remote_cache::UploadStatus::Duplicate,
    )
    .encode()?;
    upload[FRAME_HEADER_BYTES + 32] = 9;
    reseal(&mut upload);
    assert!(matches!(
        Frame::decode(&upload),
        Err(FrameError::UnknownUploadStatus { found: 9 })
    ));

    // Blob length claims one byte more than the blob carries.
    let mut download =
        Frame::download_response(key_of(0xCC), ArtifactListing::of(b"four"), b"four".to_vec())?
            .encode()?;
    let claimed = 5_u64;
    let length_at = FRAME_HEADER_BYTES + 32 + 32;
    download[length_at..length_at + 8].copy_from_slice(&claimed.to_le_bytes());
    reseal(&mut download);
    assert!(matches!(
        Frame::decode(&download),
        Err(FrameError::MalformedPayload(_))
    ));
    Ok(())
}

// ---------------------------------------------------------------------------
// Content addressing
// ---------------------------------------------------------------------------

/// A peer whose bytes contradict its own listing is refused on integrity
/// grounds, and neither the local sink nor anything else is written. The frame
/// decoder accepts the reply — that is what makes this a client-side check.
#[test]
fn one_bit_tampered_download_is_refused_and_writes_nothing() -> Test<()> {
    let good = b"canonical artifact bytes";
    let key = key_of(0x01);
    let committed = committed_one(key, good);

    let mut peer = MemoryTransport::new();
    // Advertise the correct listing while serving one flipped bit.
    let mut tampered = good.to_vec();
    tampered[0] ^= 0x01;
    peer.insert_poisoned(key, ArtifactListing::of(good), tampered);

    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

    assert_eq!(
        report.outcome(key),
        Some(&FetchOutcome::Refused(RefusalCause::IntegrityFailure))
    );
    assert_eq!(report.stats.refusals_of(RefusalCause::IntegrityFailure), 1);
    assert!(sink.is_empty(), "tampered bytes reached the local sink");
    assert_eq!(report.stats.stored, 0);
    assert!(!report.all_cached());
    Ok(())
}

/// Length is part of integrity: a peer whose stored blob is shorter than the
/// listing it advertises cannot even frame the reply, so the fetch is refused and
/// the local sink stays empty. The client re-measures the length as well, but a
/// conforming transport cannot deliver a length/listing disagreement past the
/// decoder, which is why this case is observed at the peer boundary.
#[test]
fn body_shorter_than_its_listing_is_refused_without_writing() -> Test<()> {
    let good = b"0123456789";
    let key = key_of(0x02);
    let committed = committed_one(key, good);

    let mut peer = MemoryTransport::new();
    peer.insert_poisoned(key, ArtifactListing::of(good), b"012345678".to_vec());

    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

    assert_eq!(
        report.outcome(key),
        Some(&FetchOutcome::Refused(RefusalCause::RemoteDeclined))
    );
    assert_eq!(report.stats.refusals_total(), 1);
    assert!(sink.is_empty(), "unframable bytes reached the local sink");
    assert!(!report.all_cached());
    Ok(())
}

/// Verified bytes land in the existing content-addressed store under their
/// digest, so the cache and the local build share one blob namespace.
#[test]
fn verified_download_is_written_to_the_content_addressed_store() -> Test<()> {
    let dir = tempfile::tempdir()?;
    let store = ContentAddressedStore::open(dir.path())?;
    let good = b"shared blob payload";
    let key = key_of(0x03);
    let listing = ArtifactListing::of(good);
    let committed = committed_one(key, good);

    let mut peer = MemoryTransport::new();
    peer.insert(key, good);
    let mut sink = CasSink::new(&store);
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

    assert_eq!(report.outcome(key), Some(&FetchOutcome::Stored(listing)));
    assert_eq!(store.read(listing.content_hash)?, good);
    assert_eq!(store.verify(listing.content_hash)?, good.len() as u64);
    Ok(())
}

/// The sink is a second line of defence: handing it bytes that do not match the
/// listing is refused even when the client would have accepted them.
#[test]
fn sink_rechecks_the_listing_it_is_given() -> Test<()> {
    let mut sink = MemoryArtifactSink::new();
    let result = sink.put_verified(key_of(0x04), ArtifactListing::of(b"right"), b"wrong");
    assert!(result.is_err());
    assert!(sink.is_empty());
    Ok(())
}

// ---------------------------------------------------------------------------
// Local fallback and classification
// ---------------------------------------------------------------------------

/// Every transport fault degrades to a local build under its own cause, and the
/// batch stops instead of hammering an unusable peer.
#[test]
fn transport_faults_fall_back_with_classified_causes() -> Test<()> {
    let good = b"artifact";
    let key = key_of(0x05);
    let committed = committed_one(key, good);

    let cases = [
        (TransportError::Unavailable, RefusalCause::RemoteUnavailable),
        (TransportError::Timeout, RefusalCause::Timeout),
        (TransportError::Throttled, RefusalCause::Throttled),
        (
            TransportError::Rejected("peer refuses"),
            RefusalCause::RemoteDeclined,
        ),
    ];

    for (fault, expected) in cases {
        let mut peer = MemoryTransport::new();
        peer.insert(key, good);
        peer.set_fault(key, fault);
        let mut sink = MemoryArtifactSink::new();
        let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
        let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

        assert_eq!(
            report.outcome(key),
            Some(&FetchOutcome::Refused(expected)),
            "fault {fault:?} was not classified as {expected:?}"
        );
        assert_eq!(report.stats.refusals_of(expected), 1);
        // Only "the peer is unusable" causes stop the batch; a declined request
        // is per-artifact, so the batch reports no abort.
        if expected.aborts_batch() {
            assert_eq!(report.aborted, Some(expected));
        } else {
            assert_eq!(report.aborted, None);
        }
        assert!(sink.is_empty());
    }
    Ok(())
}

/// A peer that answers with bytes that fail the frame checksum is classified as
/// an integrity failure rather than as a transport error: the peer was reachable,
/// its answer was corrupt.
#[test]
fn corrupted_reply_bytes_are_classified_as_integrity() -> Test<()> {
    let good = b"artifact bytes";
    let key = key_of(0x06);
    let committed = committed_one(key, good);

    let mut peer = MemoryTransport::new();
    peer.insert(key, good);
    peer.corrupt_replies_for(key);

    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

    assert_eq!(report.stats.refusals_of(RefusalCause::IntegrityFailure), 1);
    assert!(sink.is_empty());
    Ok(())
}

/// A miss is not an error: the peer legitimately does not hold the artifact, the
/// item says so, and the build produces it locally.
#[test]
fn remote_miss_is_reported_as_a_miss_not_a_failure() -> Test<()> {
    let good = b"artifact";
    let key = key_of(0x07);
    let committed = committed_one(key, good);
    let mut peer = MemoryTransport::new();
    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;

    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);
    assert_eq!(report.outcome(key), Some(&FetchOutcome::RemoteMiss));
    assert_eq!(report.stats.remote_misses, 1);
    assert_eq!(report.stats.refusals_total(), 0);
    assert!(!report.all_cached());
    Ok(())
}

/// A peer that advertises a listing other than the committed one is refused: the
/// committed manifest, not the peer, decides what the artifact must be.
#[test]
fn peer_listing_that_contradicts_the_manifest_is_refused() -> Test<()> {
    let good = b"committed bytes";
    let key = key_of(0x08);
    let committed = committed_one(key, good);

    let mut peer = MemoryTransport::new();
    peer.insert_poisoned(
        key,
        ArtifactListing::of(b"other bytes!"),
        b"other bytes!".to_vec(),
    );

    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let report = session.fetch(&[key], &committed, &mut peer, &mut sink);

    assert_eq!(
        report.outcome(key),
        Some(&FetchOutcome::Refused(RefusalCause::DescriptorMismatch))
    );
    assert!(sink.is_empty());
    Ok(())
}

/// An artifact that is not part of a committed revision is refused before any
/// exchange, in both directions, and counted — never silently attempted.
#[test]
fn uncommitted_artifacts_are_refused_and_counted() -> Test<()> {
    let key = key_of(0x09);
    let peer_state = MemoryTransport::new();
    let empty = CommittedArtifacts::default();

    let mut peer = peer_state.clone();
    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
    let fetch = session.fetch(&[key], &empty, &mut peer, &mut sink);
    assert_eq!(
        fetch.outcome(key),
        Some(&FetchOutcome::Refused(RefusalCause::NotCommitted))
    );
    assert_eq!(fetch.stats.refusals_of(RefusalCause::NotCommitted), 1);
    assert_eq!(
        fetch.stats.requests, 0,
        "an uncommitted key reached the wire"
    );
    assert_eq!(peer.exchanges(), 0);
    assert!(sink.is_empty());

    let mut peer = peer_state;
    let upload = session.upload(
        &[LocalArtifact::new(key, b"half-written".to_vec())],
        &empty,
        &mut peer,
    );
    assert_eq!(
        upload.outcome(key),
        Some(&UploadOutcome::Refused(RefusalCause::NotCommitted))
    );
    assert_eq!(upload.stats.refusals_of(RefusalCause::NotCommitted), 1);
    assert_eq!(peer.exchanges(), 0);
    assert!(peer.is_empty());
    Ok(())
}

/// A locally built artifact whose bytes disagree with the committed listing is
/// never published: the manifest is the authority on what the artifact must be.
#[test]
fn upload_of_bytes_that_contradict_the_manifest_is_refused() -> Test<()> {
    let key = key_of(0x0A);
    let committed = committed_one(key, b"committed bytes");
    let mut peer = MemoryTransport::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;

    let report = session.upload(
        &[LocalArtifact::new(key, b"different bytes".to_vec())],
        &committed,
        &mut peer,
    );
    assert_eq!(
        report.outcome(key),
        Some(&UploadOutcome::Refused(RefusalCause::DescriptorMismatch))
    );
    assert_eq!(peer.exchanges(), 0);
    assert!(peer.is_empty());
    Ok(())
}

/// Publishing the same committed artifact twice is reported as a duplicate, and
/// the peer's stored bytes are unchanged the second time.
#[test]
fn upload_reports_duplicates_without_changing_the_peer() -> Test<()> {
    let good = b"publishable bytes";
    let key = key_of(0x0B);
    let committed = committed_one(key, good);
    let mut peer = MemoryTransport::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;

    let first = session.upload(
        &[LocalArtifact::new(key, good.to_vec())],
        &committed,
        &mut peer,
    );
    assert_eq!(first.outcome(key), Some(&UploadOutcome::Stored));
    assert_eq!(first.stats.uploaded, 1);
    let after_first = peer.snapshot();

    let second = session.upload(
        &[LocalArtifact::new(key, good.to_vec())],
        &committed,
        &mut peer,
    );
    assert_eq!(second.outcome(key), Some(&UploadOutcome::Duplicate));
    assert_eq!(second.stats.duplicates, 1);
    assert_eq!(peer.snapshot(), after_first, "a duplicate rewrote the peer");
    Ok(())
}

/// The same key offered twice in one batch is ambiguous, so the whole batch is
/// refused before any exchange instead of publishing one of the two at random.
#[test]
fn duplicate_keys_in_one_upload_batch_are_refused() -> Test<()> {
    let good = b"bytes";
    let key = key_of(0x0C);
    let committed = committed_one(key, good);
    let mut peer = MemoryTransport::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;

    let report = session.upload(
        &[
            LocalArtifact::new(key, good.to_vec()),
            LocalArtifact::new(key, b"alternate".to_vec()),
        ],
        &committed,
        &mut peer,
    );
    assert_eq!(report.aborted, Some(RefusalCause::AmbiguousInput));
    assert_eq!(report.stats.refusals_of(RefusalCause::AmbiguousInput), 1);
    assert_eq!(peer.exchanges(), 0);
    assert!(peer.is_empty());
    Ok(())
}

// ---------------------------------------------------------------------------
// Budget and backpressure
// ---------------------------------------------------------------------------

/// Comfortably wide budget used as the base for the boundary tests.
const WIDE: RemoteCacheBudget = RemoteCacheBudget {
    max_in_flight: 64,
    max_bytes: 1 << 20,
    max_requests: 64,
    max_total_bytes: 1 << 20,
};

/// Each of the four dimensions refuses at exactly its boundary minus one, and
/// every refusal is observable with the peer and the sink bit-for-bit unchanged.
/// Accepting the same work at exactly the boundary proves the refusal is the
/// boundary and not an unrelated misconfiguration.
#[test]
fn each_budget_dimension_refuses_at_boundary_minus_one() -> Test<()> {
    let good = b"budgeted artifact";
    let key = key_of(0x0D);
    let listing = ArtifactListing::of(good);
    let committed = committed_one(key, good);

    // A fetch of one committed key plans a probe and a download.
    let probe = probe_exchange_cost();
    let download = download_exchange_cost(listing);
    let plan_cost = probe.wire_bytes() + download.wire_bytes();
    let peak = probe.peak_bytes().max(download.peak_bytes());

    let dimensions: [(&str, RemoteCacheBudget, RemoteCacheBudget); 4] = [
        (
            "max_in_flight",
            RemoteCacheBudget {
                max_in_flight: 2,
                ..WIDE
            },
            RemoteCacheBudget {
                max_in_flight: 1,
                ..WIDE
            },
        ),
        (
            "max_bytes",
            RemoteCacheBudget {
                max_bytes: peak,
                ..WIDE
            },
            RemoteCacheBudget {
                max_bytes: peak - 1,
                ..WIDE
            },
        ),
        (
            "max_requests",
            RemoteCacheBudget {
                max_requests: 2,
                ..WIDE
            },
            RemoteCacheBudget {
                max_requests: 1,
                ..WIDE
            },
        ),
        (
            "max_total_bytes",
            RemoteCacheBudget {
                max_total_bytes: plan_cost,
                ..WIDE
            },
            RemoteCacheBudget {
                max_total_bytes: plan_cost - 1,
                ..WIDE
            },
        ),
    ];

    for (name, enough, one_short) in dimensions {
        // At the boundary the work is admitted and performed.
        let mut peer = MemoryTransport::new();
        peer.insert(key, good);
        let mut sink = MemoryArtifactSink::new();
        let mut session = RemoteCacheSession::new(enough)?;
        let accepted = session.fetch(&[key], &committed, &mut peer, &mut sink);
        assert_eq!(
            accepted.outcome(key),
            Some(&FetchOutcome::Stored(listing)),
            "{name} at its boundary should admit the fetch"
        );
        assert_eq!(
            accepted.stats.requests, 2,
            "{name}: unexpected exchange count"
        );

        // One less is refused before anything observable happens.
        let mut peer = MemoryTransport::new();
        peer.insert(key, good);
        let peer_before = peer.snapshot();
        let mut sink = MemoryArtifactSink::new();
        let mut session = RemoteCacheSession::new(one_short)?;
        let refused = session.fetch(&[key], &committed, &mut peer, &mut sink);

        assert_eq!(
            refused.aborted,
            Some(RefusalCause::BudgetExceeded),
            "{name} one short was not refused"
        );
        assert_eq!(refused.stats.refusals_of(RefusalCause::BudgetExceeded), 1);
        assert_eq!(refused.outcome(key), Some(&FetchOutcome::NotAttempted));
        assert_eq!(peer.exchanges(), 0, "{name}: a refused batch used the peer");
        assert_eq!(peer.snapshot(), peer_before, "{name}: peer state changed");
        assert!(sink.is_empty(), "{name}: a refused batch wrote to the sink");
        assert_eq!(
            session.usage().requests,
            0,
            "{name}: a refused batch was charged"
        );
        assert_eq!(session.usage().bytes, 0);
    }
    Ok(())
}

/// A zeroed dimension is a configuration error, not "no limit": forgetting a
/// limit must not silently produce an unbounded session.
#[test]
fn zeroed_budget_dimensions_are_configuration_errors() -> Test<()> {
    for budget in [
        RemoteCacheBudget {
            max_in_flight: 0,
            ..WIDE
        },
        RemoteCacheBudget {
            max_bytes: 0,
            ..WIDE
        },
        RemoteCacheBudget {
            max_requests: 0,
            ..WIDE
        },
        RemoteCacheBudget {
            max_total_bytes: 0,
            ..WIDE
        },
    ] {
        assert!(RemoteCacheSession::new(budget).is_err());
        assert!(BudgetLedger::new(budget).is_err());
    }
    Ok(())
}

/// A session's allowance is spent, not per-batch: two batches that each fit are
/// refused once their sum does not.
#[test]
fn session_budget_accumulates_across_batches() -> Test<()> {
    let good = b"artifact";
    let key = key_of(0x0E);
    let committed = committed_one(key, good);
    let budget = RemoteCacheBudget {
        max_requests: 3,
        ..WIDE
    };
    let mut peer = MemoryTransport::new();
    peer.insert(key, good);
    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(budget)?;

    // First batch spends two exchanges; a second batch of two would exceed three.
    let first = session.fetch(&[key], &committed, &mut peer, &mut sink);
    assert_eq!(first.stats.requests, 2);
    assert_eq!(session.usage().requests, 2);

    let second = session.fetch(&[key], &committed, &mut peer, &mut sink);
    assert_eq!(second.aborted, Some(RefusalCause::BudgetExceeded));
    assert_eq!(peer.exchanges(), 2, "the second batch reached the peer");
    Ok(())
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

/// Plan and report are pure functions of their inputs: two independent runs over
/// the same batch produce field-identical plans, canonical bytes, and reports,
/// regardless of the order the caller listed the keys in.
#[test]
fn planning_and_fetching_twice_is_field_identical() -> Test<()> {
    let artifacts = [
        (key_of(0x10), b"first".to_vec()),
        (key_of(0x20), b"second".to_vec()),
        (key_of(0x30), b"third".to_vec()),
    ];
    let committed = CommittedArtifacts::new(
        artifacts
            .iter()
            .map(|(key, bytes)| (*key, ArtifactListing::of(bytes))),
    );
    let mut keys: Vec<ArtifactKey> = artifacts.iter().map(|(key, _)| *key).collect();
    keys.reverse();

    let mut session_a = RemoteCacheSession::new(WIDE)?;
    let plan_a = session_a.plan_fetch(&keys, &committed)?;
    let again = session_a.plan_fetch(&keys, &committed)?;
    assert_eq!(plan_a, again, "two plans over the same batch differ");
    assert_eq!(plan_a.canonical_bytes(), again.canonical_bytes());
    assert_eq!(plan_a.len(), artifacts.len() * 2);
    assert!(!plan_a.is_empty());

    // A separate session with the same budget agrees field for field.
    let mut session_b = RemoteCacheSession::new(WIDE)?;
    assert_eq!(plan_a, session_b.plan_fetch(&keys, &committed)?);

    let mut peer_a = MemoryTransport::new();
    let mut sink_a = MemoryArtifactSink::new();
    for (key, bytes) in &artifacts {
        peer_a.insert(*key, bytes.clone());
    }
    let report_a = session_a.fetch(&keys, &committed, &mut peer_a, &mut sink_a);

    let mut peer_b = peer_a.clone();
    let mut sink_b = MemoryArtifactSink::new();
    let report_b = session_b.fetch(&keys, &committed, &mut peer_b, &mut sink_b);

    assert_eq!(
        report_a, report_b,
        "two equivalent runs reported differently"
    );
    assert_eq!(sink_a.snapshot(), sink_b.snapshot());
    assert_eq!(peer_a.snapshot(), peer_b.snapshot());
    // Reports are ordered by key, so they can be zipped against a build plan.
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(
        report_a
            .items
            .iter()
            .map(|item| item.key)
            .collect::<Vec<_>>(),
        sorted
    );
    Ok(())
}

/// The committed index is order-insensitive and keeps the first listing for a
/// key, so two manifests that differ only in asset order produce equal indexes.
#[test]
fn committed_index_is_independent_of_manifest_order() -> Test<()> {
    let shared = key_of(0x40);
    let bytes = b"shared artifact";
    let listing = ArtifactListing::of(bytes);

    let descriptor = ArtifactDescriptor {
        key: shared,
        kind: 1,
        schema: 1,
        storage_class: ArtifactStorageClass::Shared,
        content_hash: listing.content_hash,
        byte_len: listing.byte_len,
        alignment: 1,
        dependencies: Vec::new(),
    };
    let entry = |asset: u128| ManifestEntry {
        asset: AssetId(asset),
        descriptor: descriptor.clone(),
    };

    let forward = Manifest::new(BuildRevision(7), [entry(1), entry(2)])?;
    let backward = Manifest::new(BuildRevision(7), [entry(2), entry(1)])?;

    let first = CommittedArtifacts::from_manifest(&forward);
    let second = CommittedArtifacts::from_manifest(&backward);
    assert_eq!(first, second);
    assert_eq!(first.len(), 1, "one key must collapse to one entry");
    assert_eq!(first.committed(shared), Some(listing));
    assert!(first.committed(key_of(0x41)).is_none());
    Ok(())
}

/// Reading a committed manifest that does not exist is an error rather than an
/// empty index: "no committed revision" must never look like "nothing committed".
#[test]
fn reading_a_missing_committed_revision_is_an_error() -> Test<()> {
    let dir = tempfile::tempdir()?;
    let result = CommittedArtifacts::read_committed(dir.path(), BuildRevision(9));
    assert!(result.is_err());
    Ok(())
}

/// The committed view is a trait object: a caller can narrow the manifest to one
/// artifact without the client knowing how the decision was made.
#[test]
fn a_narrowed_committed_view_is_honoured() -> Test<()> {
    let visible = key_of(0x50);
    let hidden = key_of(0x51);
    let bytes = b"visible bytes";
    let full = CommittedArtifacts::new([
        (visible, ArtifactListing::of(bytes)),
        (hidden, ArtifactListing::of(b"hidden bytes")),
    ]);

    struct OnlyOne<'a> {
        key: ArtifactKey,
        inner: &'a CommittedArtifacts,
    }
    impl CommittedArtifactView for OnlyOne<'_> {
        fn committed(&self, key: ArtifactKey) -> Option<ArtifactListing> {
            if key == self.key {
                self.inner.committed(key)
            } else {
                None
            }
        }
    }
    let narrowed = OnlyOne {
        key: visible,
        inner: &full,
    };

    let mut peer = MemoryTransport::new();
    peer.insert(visible, bytes);
    peer.insert(hidden, b"hidden bytes");
    let mut sink = MemoryArtifactSink::new();
    let mut session = RemoteCacheSession::new(WIDE)?;
    let report = session.fetch(&[visible, hidden], &narrowed, &mut peer, &mut sink);

    assert_eq!(
        report.outcome(visible),
        Some(&FetchOutcome::Stored(ArtifactListing::of(bytes)))
    );
    assert_eq!(
        report.outcome(hidden),
        Some(&FetchOutcome::Refused(RefusalCause::NotCommitted))
    );
    Ok(())
}

/// A payload the frame cannot carry is refused as unencodable, before the peer
/// sees anything, instead of being truncated or sent as a partial frame.
#[test]
fn an_artifact_larger_than_a_frame_is_refused() -> Test<()> {
    let huge = vec![0u8; prism_asset_build_core::remote_cache::FRAME_MAX_PAYLOAD_BYTES + 1];
    let key = key_of(0x60);
    let committed = committed_one(key, &huge);
    let mut peer = MemoryTransport::new();
    let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;

    let report = session.upload(&[LocalArtifact::new(key, huge)], &committed, &mut peer);
    assert_eq!(
        report.outcome(key),
        Some(&UploadOutcome::Refused(RefusalCause::Unencodable))
    );
    assert_eq!(peer.exchanges(), 0);
    Ok(())
}

/// `FramePayload` exposes the key it names, and the client's echo checks rely on
/// it: a reply about another artifact is a descriptor mismatch, not a hit.
#[test]
fn payload_key_accessor_is_the_one_the_wire_carries() -> Test<()> {
    let key = key_of(0x70);
    let frame = Frame::probe_response(key, None);
    assert_eq!(frame.payload().key(), key);
    assert!(matches!(
        frame.payload(),
        FramePayload::ProbeResponse { listing: None, .. }
    ));
    Ok(())
}
