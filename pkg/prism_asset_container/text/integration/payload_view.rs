//! Zero-copy entry delivery over validated mmap and owned container backings.
//!
//! The mapped path is proved by behaviour the crate itself can observe: the
//! delivered bytes alias one immutable window, and a budget that denies every
//! cell-sized in-flight reservation still delivers the payload. A delivery path
//! that reassembled the entry would have to reserve those bytes first. Compressed
//! entries are covered in `chunk_payload_copy.rs`, which proves the shared-chunk
//! and block-anchored borrowing paths.

extern crate alloc;

use alloc::sync::Arc;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use prism_asset::StableGuid;
use prism_asset_container::{
    CellPayload, ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerError, ContainerReadBudget,
    ContainerReadLimits, ContainerReader, ContainerWriter, MemoryRangeSource,
};

/// Entry size large enough that a materialised copy cannot hide in the small
/// validation scratch reservation taken while the mapping is opened.
const ENTRY: usize = 8192;

/// Deterministic non-repeating payload so a copy cannot be confused with the
/// original by value alone.
fn payload(len: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    let mut state = 0x9E37_79B9u32;
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 24) as u8);
    }
    bytes
}

fn v2_container(guid: StableGuid, bytes: &[u8], codec: Codec) -> Vec<u8> {
    let policy = ChunkPolicy {
        max_chunk_size: bytes.len() as u64,
        chunk_alignment: 64,
        max_chunks: 1,
    };
    let plan = ChunkPlanner::new(policy)
        .plan([ChunkInput {
            guid,
            size: bytes.len() as u64,
            alignment: 1,
            dependencies: vec![],
            priority: 0,
        }])
        .expect("single-entry chunk plan");
    let mut writer = ContainerWriter::new();
    writer.add(guid, bytes.to_vec()).expect("raw entry");
    writer
        .finish_with_chunk_compression(&plan, policy.chunk_alignment, codec)
        .expect("v2 container")
}

/// Removes the temporary container on drop so a failed assertion cannot leak
/// files between runs.
struct TempContainer {
    path: PathBuf,
}

impl TempContainer {
    fn write(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-payload-view-{}-{}.prism",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).expect("write temporary container");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempContainer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn assert_send_sync<T: Send + Sync>() {}

/// The payload handle crosses threads and shares the mapping without locking.
#[test]
fn cell_payload_is_send_and_sync() {
    assert_send_sync::<CellPayload>();
}

/// A raw entry in a validated mapping is delivered as a borrowed window.
#[test]
fn raw_mapped_entry_is_delivered_as_a_borrowed_window() {
    let guid = StableGuid::from_path("payload/raw.bin");
    let expected = payload(ENTRY);
    let file = TempContainer::write(&v2_container(guid, &expected, Codec::Raw));
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated mapping");

    let first = reader.entry_payload(guid).expect("mapped delivery");
    assert!(first.is_mapped(), "{first:?}");
    assert_eq!(first.len(), ENTRY);
    assert!(!first.is_empty());
    assert_eq!(first.as_bytes(), expected.as_slice());
    assert_eq!(first.as_ref(), expected.as_slice());

    let second = reader.entry_payload(guid).expect("second delivery");
    assert!(second.is_mapped());
    // Two live deliveries alias the same mapping window: a copying path would
    // have to hand out two distinct heap allocations.
    assert_eq!(first.as_bytes().as_ptr(), second.as_bytes().as_ptr());
}

/// Delivering a mapped entry reserves no cell-sized buffer, so a budget that
/// denies such a reservation still succeeds while the owned read fails.
#[test]
fn mapped_delivery_needs_no_cell_sized_reservation() {
    let guid = StableGuid::from_path("payload/budget.bin");
    let expected = payload(ENTRY);
    let file = TempContainer::write(&v2_container(guid, &expected, Codec::Raw));
    let budget = ContainerReadBudget::new(ContainerReadLimits {
        max_in_flight_bytes: 1024,
        ..ContainerReadLimits::default()
    });
    let reader = ContainerReader::from_mmap_file_with_budget(file.path(), budget.clone())
        .expect("validation scratch fits the reduced budget");
    let peak_after_open = budget.peak_in_flight_bytes();
    assert!(peak_after_open > 0);

    let delivered = reader.entry_payload(guid).expect("mapped delivery");
    assert!(delivered.is_mapped());
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(
        budget.peak_in_flight_bytes(),
        peak_after_open,
        "mapped delivery must not reserve an in-flight buffer"
    );

    let owned = reader.read_all(guid);
    assert!(
        matches!(
            owned,
            Err(ContainerError::ResourceLimit { .. } | ContainerError::AllocationFailed { .. })
        ),
        "{owned:?}"
    );
    assert_eq!(budget.in_flight_bytes(), 0);
}

/// A compressed entry is inflated exactly once and delivered as one window of
/// that decoded chunk instead of another cell-sized copy.
#[test]
fn deflate_entry_is_delivered_as_a_shared_chunk_window() {
    let guid = StableGuid::from_path("payload/deflate.bin");
    let expected = payload(ENTRY);
    let file = TempContainer::write(&v2_container(guid, &expected, Codec::Deflate));
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated mapping");
    assert_eq!(
        reader.info().version,
        prism_asset_container::CHUNK_FORMAT_VERSION
    );

    let delivered = reader.entry_payload(guid).expect("shared delivery");
    assert!(!delivered.is_mapped(), "{delivered:?}");
    assert_eq!(delivered.kind(), prism_asset_container::PayloadKind::Shared);
    assert_eq!(delivered.len(), ENTRY);
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(delivered.as_bytes(), reader.read_all(guid).unwrap());
    let stats = reader
        .payload_delivery_stats()
        .expect("mapped readers report delivery counters");
    assert_eq!(stats.chunk_decodes, 1);
    assert_eq!(stats.shared_slices, 1);
}

/// A reader without a mapping falls back to one owned, verified buffer.
#[test]
fn memory_backing_falls_back_to_owned_delivery() {
    let guid = StableGuid::from_path("payload/memory.bin");
    let expected = payload(ENTRY);
    let reader = ContainerReader::from_range_source(Arc::new(MemoryRangeSource::new(
        v2_container(guid, &expected, Codec::Raw),
    )))
    .expect("validated range source");

    let delivered = reader.entry_payload(guid).expect("owned delivery");
    assert!(!delivered.is_mapped());
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(delivered.as_bytes(), reader.read_all(guid).unwrap());
}

/// An unknown GUID fails with an explicit variant instead of a panic.
#[test]
fn unknown_guid_fails_closed() {
    let guid = StableGuid::from_path("payload/present.bin");
    let expected = payload(64);
    let file = TempContainer::write(&v2_container(guid, &expected, Codec::Raw));
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated mapping");
    let missing = StableGuid::from_path("payload/absent.bin");
    let rejected = reader.entry_payload(missing);
    assert!(
        matches!(&rejected, Err(ContainerError::MissingAsset(guid)) if *guid == missing),
        "{rejected:?}"
    );
    assert!(reader.entry_payload(guid).is_ok());
}

/// A stored byte that disagrees with the directory checksum fails closed at
/// open, before any zero-copy window can expose it.
#[test]
fn corrupted_payload_fails_closed_at_open() {
    let guid = StableGuid::from_path("payload/corrupt.bin");
    let expected = payload(ENTRY);
    let mut bytes = v2_container(guid, &expected, Codec::Raw);
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    let file = TempContainer::write(&bytes);
    assert!(matches!(
        ContainerReader::from_mmap_file(file.path()),
        Err(ContainerError::HashMismatch)
    ));
}

/// A truncated container never yields a mapping that could be over-read.
#[test]
fn truncated_mapping_fails_closed_at_open() {
    let guid = StableGuid::from_path("payload/truncated.bin");
    let expected = payload(ENTRY);
    let bytes = v2_container(guid, &expected, Codec::Raw);
    let file = TempContainer::write(&bytes[..bytes.len() - 16]);
    assert!(matches!(
        ContainerReader::from_mmap_file(file.path()),
        Err(ContainerError::HashMismatch | ContainerError::Truncated)
    ));
}
