//! Incremental update evidence for the `PAP1` patch segment.
//!
//! Every test exercises the published API: a base container, a built patch
//! segment, and a reader mounted over the concatenation. The reuse proof
//! compares stored byte intervals rather than decoded payloads, so a re-encoded
//! or relocated entry would fail even if its value survived decoding. The
//! compaction proof rebuilds the expected container independently from the
//! writer and chunk planner and compares every byte, including directory and
//! chunk-table order. Budget, tampering, and error cases assert the exact
//! `ContainerError` so a rejection can never be mistaken for a lazy success.

extern crate alloc;

use alloc::sync::Arc;

use prism_asset::StableGuid;
use prism_asset_container::{
    canonical_container, compact, ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerError,
    ContainerReadBudget, ContainerReader, ContainerWriter, IncrementalPatch, MemoryRangeSource,
    PatchKind, PatchLimits, PatchUpdate, RangeBatchPolicy, RangeRequest,
};

/// Largest chunk the canonical compacted layout produces.
const CANONICAL_MAX_CHUNK_SIZE: u64 = 64 * 1024 * 1024;
/// Alignment of every chunk in the canonical compacted layout.
const CANONICAL_CHUNK_ALIGNMENT: u64 = 4096;

fn asset_id(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

/// Deterministic non-repeating bytes, so a stored byte range cannot match by
/// accident and a re-encoded payload cannot pass the interval comparison.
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

/// Rebuilds the canonical container for `entries` without using `compact`.
///
/// This repeats the published layout policy inside the test, so a compaction
/// that gathered, ordered, or aligned entries differently cannot match.
fn rebuild(entries: &[(StableGuid, Vec<u8>)]) -> Vec<u8> {
    let policy = ChunkPolicy {
        max_chunk_size: CANONICAL_MAX_CHUNK_SIZE,
        chunk_alignment: CANONICAL_CHUNK_ALIGNMENT,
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
        .expect("canonical chunk plan");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer
            .add(*guid, bytes.clone())
            .expect("unique canonical entry");
    }
    writer
        .finish_with_chunk_compression(&plan, CANONICAL_CHUNK_ALIGNMENT, Codec::Raw)
        .expect("canonical container")
}

/// The stored byte interval an entry's chunk occupies in `reader`'s container.
fn stored_interval(reader: &ContainerReader, guid: StableGuid) -> std::ops::Range<usize> {
    let entry = reader.entry(guid).expect("entry");
    let chunk = reader.chunk(entry.chunk_id).expect("chunk");
    let start = usize::try_from(chunk.offset).expect("offset fits");
    start..start + usize::try_from(chunk.stored_len).expect("len fits")
}

fn base_entries() -> Vec<(StableGuid, Vec<u8>)> {
    vec![
        (asset_id(0x11), payload(4096, 0xA1)),
        (asset_id(0x22), payload(17, 0xB2)),
        (asset_id(0x33), payload(70_000, 0xC3)),
        (asset_id(0x44), payload(1, 0xD4)),
    ]
}

#[test]
fn unchanged_entries_reuse_base_bytes_and_offsets() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");

    let updated = payload(23, 0xEE);
    let patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert(asset_id(0x22), &updated)],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");

    // The base container is untouched: every byte up to its declared length is
    // identical and the prefix is the complete original container.
    assert_eq!(&patched[..base.len()], &base[..]);
    assert_eq!(patched.len(), base.len() + patch.segment().len());

    let reader = ContainerReader::new(patched.clone()).expect("mount patched");
    assert!(reader.has_incremental_patch());

    for (guid, expected) in &entries {
        if *guid == asset_id(0x22) {
            continue;
        }
        let before = base_reader.entry(*guid).expect("base entry");
        let after = reader.entry(*guid).expect("patched entry");
        assert_eq!(before.offset, after.offset, "offset moved for {guid:?}");
        assert_eq!(before.stored_len, after.stored_len);
        assert_eq!(before.chunk_id, after.chunk_id);
        let interval = stored_interval(&base_reader, *guid);
        assert_eq!(
            &patched[interval.clone()],
            &base[interval.clone()],
            "stored bytes changed for {guid:?}"
        );
        assert_eq!(reader.read_all(*guid).expect("read"), *expected);
    }

    assert_eq!(
        reader.read_all(asset_id(0x22)).expect("updated read"),
        updated
    );
    assert_eq!(reader.info().total_len, base_reader.info().total_len);
    assert_eq!(reader.info().content_hash, base_reader.info().content_hash);
    assert_eq!(reader.info().entry_count, base_reader.info().entry_count);
}

#[test]
fn patched_view_delivers_expected_bytes_and_deleted_guids_are_missing() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base).expect("mount base");

    let updated = payload(512, 0x77);
    let added = payload(33, 0x88);
    let patch = IncrementalPatch::build(
        &base_reader,
        &[
            PatchUpdate::upsert(asset_id(0x11), &updated),
            PatchUpdate::upsert(asset_id(0x55), &added),
            PatchUpdate::delete(asset_id(0x33)),
        ],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");
    let reader = ContainerReader::new(patched).expect("mount patched");

    assert_eq!(reader.read_all(asset_id(0x11)).expect("updated"), updated);
    assert_eq!(reader.read_all(asset_id(0x55)).expect("added"), added);
    assert_eq!(
        reader.read_all(asset_id(0x44)).expect("untouched"),
        entries[3].1
    );

    let missing = reader.read_all(asset_id(0x33));
    assert!(matches!(missing, Err(ContainerError::MissingAsset(_))));
    let mut out = [0u8; 4];
    assert!(matches!(
        reader.read_range(asset_id(0x33), 0, &mut out),
        Err(ContainerError::MissingAsset(_))
    ));
    assert!(matches!(
        reader.entry_payload(asset_id(0x33)),
        Err(ContainerError::MissingAsset(_))
    ));
    assert!(!reader.contains(asset_id(0x33)));
    assert!(reader.entry(asset_id(0x33)).is_none());

    let guids: Vec<StableGuid> = reader.guids().collect();
    assert_eq!(
        guids,
        vec![
            asset_id(0x11),
            asset_id(0x22),
            asset_id(0x44),
            asset_id(0x55)
        ],
        "logical view order"
    );
    assert_eq!(
        reader
            .entry(asset_id(0x11))
            .expect("updated entry")
            .chunk_id,
        prism_asset_container::PATCH_CHUNK_ID
    );
    assert!(matches!(
        reader.patch().expect("patch view").kind(asset_id(0x33)),
        Some(PatchKind::Delete)
    ));
}

#[test]
fn compact_is_byte_identical_to_a_direct_rebuild() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base).expect("mount base");

    let first = payload(100, 0x01);
    let anchor = IncrementalPatch::build(
        &base_reader,
        &[
            PatchUpdate::upsert(asset_id(0x22), &first),
            PatchUpdate::delete(asset_id(0x44)),
        ],
        PatchLimits::default(),
    )
    .expect("first patch");
    let once = anchor.apply(&base_reader).expect("apply first");
    let once_reader = ContainerReader::new(once).expect("mount once");

    let second = payload(90_000, 0x02);
    let chained = IncrementalPatch::build(
        &once_reader,
        &[
            PatchUpdate::upsert(asset_id(0x11), &second),
            PatchUpdate::upsert(asset_id(0x99), &payload(7, 0x03)),
        ],
        PatchLimits::default(),
    )
    .expect("second patch");
    let twice = chained.apply(&once_reader).expect("apply second");
    let both = ContainerReader::new(twice).expect("mount both");
    assert_eq!(both.patch().expect("view").segments().len(), 2);
    assert_eq!(
        both.read_all(asset_id(0x11)).expect("second update"),
        second
    );

    let compacted = compact(&base_reader, &[anchor, chained], PatchLimits::default())
        .expect("compact both patches");

    let expected = rebuild(&[
        (asset_id(0x11), second.clone()),
        (asset_id(0x22), first.clone()),
        (asset_id(0x33), entries[2].1.clone()),
        (asset_id(0x99), payload(7, 0x03)),
    ]);
    assert_eq!(compacted, expected, "compact must equal the direct rebuild");

    let reader = ContainerReader::new(compacted.clone()).expect("mount compacted");
    assert!(
        !reader.has_incremental_patch(),
        "compaction removes segments"
    );
    assert_eq!(reader.info().total_len, compacted.len() as u64);
    assert_eq!(
        reader.guids().collect::<Vec<_>>(),
        vec![
            asset_id(0x11),
            asset_id(0x22),
            asset_id(0x33),
            asset_id(0x99)
        ]
    );
    assert_eq!(reader.read_all(asset_id(0x11)).expect("read"), second);
    assert_eq!(reader.read_all(asset_id(0x22)).expect("read"), first);
    assert!(matches!(
        reader.read_all(asset_id(0x44)),
        Err(ContainerError::MissingAsset(_))
    ));
}

#[test]
fn tampered_patch_segment_is_rejected() {
    let base = canonical_container(base_entries()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");
    let patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert(asset_id(0x11), &payload(64, 0x09))],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");
    let segment = base.len();

    let mut header_bit = patched.clone();
    header_bit[segment + 8] ^= 1;
    assert!(matches!(
        ContainerReader::new(header_bit),
        Err(ContainerError::PatchHashMismatch)
    ));

    let mut record_bit = patched.clone();
    record_bit[segment + 96 + 40] ^= 1;
    assert!(matches!(
        ContainerReader::new(record_bit),
        Err(ContainerError::PatchHashMismatch)
    ));

    let mut payload_bit = patched.clone();
    let last = patched.len() - 1;
    payload_bit[last] ^= 1;
    assert!(matches!(
        ContainerReader::new(payload_bit),
        Err(ContainerError::PatchHashMismatch)
    ));

    let mut truncated = patched;
    truncated.truncate(truncated.len() - 1);
    assert!(matches!(
        ContainerReader::new(truncated),
        Err(ContainerError::Truncated)
    ));
}

#[test]
fn patch_limits_reject_one_unit_short_without_partial_output() {
    let base = canonical_container(base_entries()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");
    let first = payload(300, 0x11);
    let second = payload(40, 0x55);
    let updates = [
        PatchUpdate::upsert(asset_id(0x11), &first),
        PatchUpdate::upsert(asset_id(0x55), &second),
        PatchUpdate::delete(asset_id(0x44)),
    ];
    let patch = IncrementalPatch::build(&base_reader, &updates, PatchLimits::default())
        .expect("build patch");

    let record_count = u64::from(patch.record_count());
    let segment_bytes = patch.segment_len();
    let base_bytes = base.len() as u64;
    let work_bytes = segment_bytes
        + patch
            .records()
            .iter()
            .map(|entry| entry.record.raw_len)
            .sum::<u64>();
    assert_eq!(record_count, 3);

    let defaults = PatchLimits::default();
    let accepted = [
        PatchLimits {
            max_record_count: 3,
            ..defaults
        },
        PatchLimits {
            max_segment_bytes: segment_bytes,
            ..defaults
        },
        PatchLimits {
            max_base_bytes: base_bytes,
            ..defaults
        },
        PatchLimits {
            max_work_bytes: work_bytes,
            ..defaults
        },
    ];
    let rejected = [
        PatchLimits {
            max_record_count: 2,
            ..defaults
        },
        PatchLimits {
            max_segment_bytes: segment_bytes - 1,
            ..defaults
        },
        PatchLimits {
            max_base_bytes: base_bytes - 1,
            ..defaults
        },
        PatchLimits {
            max_work_bytes: work_bytes - 1,
            ..defaults
        },
    ];
    let names = [
        "patch record count",
        "patch segment bytes",
        "patch base bytes",
        "patch work bytes",
    ];
    let requested = [record_count, segment_bytes, base_bytes, work_bytes];

    for index in 0..names.len() {
        IncrementalPatch::build(&base_reader, &updates, accepted[index])
            .expect("the exact limit is accepted");

        match IncrementalPatch::build(&base_reader, &updates, rejected[index]) {
            Err(ContainerError::ResourceLimit {
                resource,
                requested: got,
                limit,
            }) => {
                assert_eq!(resource, names[index]);
                assert_eq!(got, requested[index]);
                assert_eq!(limit, requested[index] - 1);
            }
            other => panic!("expected a write rejection, got {other:?}"),
        }
    }

    // Mounting enforces the same policy, and a rejected mount produces no
    // reader at all rather than a partially applied view.
    let patched = patch.apply(&base_reader).expect("apply patch");
    for index in 0..names.len() {
        ContainerReader::new_with_patch_limits(patched.clone(), accepted[index])
            .expect("the exact limit mounts");

        match ContainerReader::new_with_patch_limits(patched.clone(), rejected[index]) {
            Err(ContainerError::ResourceLimit {
                resource,
                requested: got,
                limit,
            }) => {
                assert_eq!(resource, names[index]);
                assert_eq!(got, requested[index]);
                assert_eq!(limit, requested[index] - 1);
            }
            other => panic!("expected a mount rejection, got {other:?}"),
        }
    }
}

#[test]
fn range_backed_mount_parses_the_patch_segment() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");
    let updated = payload(2048, 0x5A);
    let patch = IncrementalPatch::build(
        &base_reader,
        &[
            PatchUpdate::upsert(asset_id(0x33), &updated),
            PatchUpdate::delete(asset_id(0x22)),
        ],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");

    let source = Arc::new(MemoryRangeSource::new(patched));
    let reader = ContainerReader::from_range_source_with_patch_limits(
        source,
        ContainerReadBudget::default(),
        PatchLimits::default(),
    )
    .expect("mount range-backed patched container");

    assert!(reader.has_incremental_patch());
    assert_eq!(reader.info().total_len, base.len() as u64);
    assert_eq!(
        reader.read_all(asset_id(0x33)).expect("patched read"),
        updated
    );
    assert_eq!(
        reader.read_all(asset_id(0x11)).expect("base read"),
        entries[0].1
    );
    assert!(matches!(
        reader.read_all(asset_id(0x22)),
        Err(ContainerError::MissingAsset(_))
    ));
}

#[test]
fn batch_reads_serve_patch_and_base_entries() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base).expect("mount base");
    let updated = payload(1200, 0x6C);
    let patch = IncrementalPatch::build(
        &base_reader,
        &[
            PatchUpdate::upsert(asset_id(0x22), &updated),
            PatchUpdate::upsert(asset_id(0x77), &payload(9, 0x7D)),
        ],
        PatchLimits::default(),
    )
    .expect("build patch");
    let patched = patch.apply(&base_reader).expect("apply patch");
    let reader = ContainerReader::new(patched).expect("mount patched");

    let requests = [
        RangeRequest::new(asset_id(0x22), 10, 32),
        RangeRequest::new(asset_id(0x11), 5, 6),
        RangeRequest::new(asset_id(0x77), 0, 9),
    ];
    let policy = RangeBatchPolicy::default();
    let outputs = reader.read_ranges(&requests, policy).expect("batch read");
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0], updated[10..42]);
    assert_eq!(outputs[1], entries[0].1[5..11]);
    assert_eq!(outputs[2], payload_segment(&reader, asset_id(0x77), 0, 9));

    let mut buffer = vec![0u8; 47];
    reader
        .read_ranges_into(&requests, policy, &mut buffer)
        .expect("batch read into");
    assert_eq!(&buffer[0..32], outputs[0].as_slice());
    assert_eq!(&buffer[32..38], &outputs[1]);
    assert_eq!(&buffer[38..47], &outputs[2]);
}

/// Reads one range through the patched reader, for expected-value comparisons.
fn payload_segment(reader: &ContainerReader, guid: StableGuid, offset: u64, len: u64) -> Vec<u8> {
    let mut out = vec![0u8; len as usize];
    reader.read_range(guid, offset, &mut out).expect("range");
    out
}

#[test]
fn deflate_patch_records_deliver_decoded_bytes() {
    let entries = base_entries();
    let base = canonical_container(entries.clone()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");

    // A compressible payload proves the record really stores DEFLATE bytes.
    let updated = vec![0x5Au8; 16 * 1024];
    let patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert_deflate(asset_id(0x22), &updated)],
        PatchLimits::default(),
    )
    .expect("build deflate patch");
    let record = patch
        .records()
        .iter()
        .find(|entry| entry.record.guid == asset_id(0x22))
        .expect("record");
    assert_eq!(record.record.codec, Codec::Deflate);
    assert!(record.record.stored_len < record.record.raw_len);
    assert_eq!(record.record.raw_len, 16 * 1024);

    let patched = patch.apply(&base_reader).expect("apply patch");
    assert_eq!(&patched[..base.len()], &base[..]);
    let reader = ContainerReader::new(patched.clone()).expect("mount patched");
    assert_eq!(
        reader.read_all(asset_id(0x22)).expect("decoded read"),
        updated
    );
    assert_eq!(
        reader.read_all(asset_id(0x11)).expect("base read"),
        entries[0].1
    );

    // Any single-bit change in the compressed bytes breaks validation.
    let mut tampered = patched;
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    assert!(ContainerReader::new(tampered).is_err());
}

#[test]
fn patch_errors_are_explicit() {
    let base = canonical_container(base_entries()).expect("base container");
    let base_reader = ContainerReader::new(base.clone()).expect("mount base");

    let missing_delete = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::delete(asset_id(0xFEED))],
        PatchLimits::default(),
    );
    assert!(matches!(
        missing_delete,
        Err(ContainerError::PatchDeleteMissing(_))
    ));

    let duplicated = IncrementalPatch::build(
        &base_reader,
        &[
            PatchUpdate::upsert(asset_id(0x11), &payload(4, 1)),
            PatchUpdate::delete(asset_id(0x11)),
        ],
        PatchLimits::default(),
    );
    assert!(matches!(
        duplicated,
        Err(ContainerError::PatchDuplicateGuid(_))
    ));

    let patch = IncrementalPatch::build(
        &base_reader,
        &[PatchUpdate::upsert(asset_id(0x11), &payload(4, 2))],
        PatchLimits::default(),
    )
    .expect("build patch");
    let mut foreign = canonical_container(vec![
        (asset_id(0x11), payload(4, 3)),
        (asset_id(0x22), payload(5, 4)),
    ])
    .expect("other container");
    let foreign_reader = ContainerReader::new(foreign.clone()).expect("mount other");
    assert!(matches!(
        patch.apply(&foreign_reader),
        Err(ContainerError::PatchBaseMismatch { .. })
    ));

    let mut writer = ContainerWriter::new();
    writer.add(asset_id(0x11), payload(8, 5)).expect("v1 entry");
    foreign = writer.finish().expect("v1 container");
    let v1_reader = ContainerReader::new(foreign).expect("mount v1");
    assert!(matches!(
        IncrementalPatch::build(
            &v1_reader,
            &[PatchUpdate::upsert(asset_id(0x11), &payload(4, 6))],
            PatchLimits::default(),
        ),
        Err(ContainerError::PatchBaseVersionUnsupported(1))
    ));

    let mut garbage = patch.apply(&base_reader).expect("apply patch");
    garbage.extend_from_slice(&[0u8; 96]);
    assert!(
        matches!(
            ContainerReader::new(garbage),
            Err(ContainerError::InvalidHeader)
        ),
        "a foreign tail must be reported as a wrong container length"
    );
}

#[test]
fn base_container_without_a_patch_stays_unchanged() {
    let entries = base_entries();
    let bytes = canonical_container(entries.clone()).expect("base container");
    let reader = ContainerReader::new(bytes.clone()).expect("mount base");

    assert!(!reader.has_incremental_patch());
    assert!(reader.patch().is_none());
    assert_eq!(reader.info().total_len, bytes.len() as u64);
    assert_eq!(reader.info().entry_count, 4);
    assert_eq!(
        reader.guids().collect::<Vec<_>>(),
        vec![
            asset_id(0x11),
            asset_id(0x22),
            asset_id(0x33),
            asset_id(0x44)
        ]
    );
    for (guid, expected) in &entries {
        assert_eq!(reader.read_all(*guid).expect("read"), *expected);
        assert!(reader.entry(*guid).is_some());
        assert_ne!(
            reader.entry(*guid).expect("entry").chunk_id,
            prism_asset_container::PATCH_CHUNK_ID
        );
    }
    assert_eq!(
        rebuild(&entries),
        bytes,
        "canonical layout is deterministic"
    );
}
