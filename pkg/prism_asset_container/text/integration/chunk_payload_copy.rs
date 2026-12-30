//! Zero-copy delivery for compressed and shared-chunk entries.
//!
//! The tests prove the classification from both sides. A borrowed delivery must
//! point exactly at its expected byte inside the mapping and must not add a
//! single `read_range` call, while an entry that genuinely needs decoding must
//! be a slice of one shared chunk: one decode, `n - 1` cache hits, and pointers
//! of peers spaced by their own raw offsets instead of by separate allocations.

extern crate alloc;

use alloc::sync::Arc;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use prism_asset::StableGuid;
use prism_asset_container::{
    CellPayload, ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerError, ContainerReadBudget,
    ContainerReadLimits, ContainerReader, ContainerWriter, CpuBlockDecodeBackend,
    EntryStreamStatus, MemoryRangeSource, MmapRangeSource, MmapV2DirectoryView, PayloadKind,
};

/// The writer's block granularity for `BlockDeflate` chunks.
const BLOCK: usize = 64 * 1024;

/// The `BlockDeflate` wire header size.
const BLOCK_HEADER: u64 = 144;

/// The `BlockDeflate` per-block index record size.
const BLOCK_RECORD: u64 = 80;

/// Deterministic non-repeating bytes, so an incompressible block really is
/// stored raw and a copy cannot be mistaken for the original by value alone.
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

/// Plans one chunk containing every entry and writes it with `codec`.
fn container(entries: &[(StableGuid, Vec<u8>)], codec: Codec, alignment: u64) -> Vec<u8> {
    let raw_len: u64 = entries.iter().map(|(_, bytes)| bytes.len() as u64).sum();
    let policy = ChunkPolicy {
        max_chunk_size: raw_len,
        chunk_alignment: 64,
        max_chunks: 1,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(entries.iter().map(|(guid, bytes)| ChunkInput {
            guid: *guid,
            size: bytes.len() as u64,
            alignment,
            dependencies: vec![],
            priority: 0,
        }))
        .expect("single-chunk plan");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(*guid, bytes.clone()).expect("raw entry");
    }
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
            "prism-chunk-payload-{}-{}.prism",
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

/// Opens the mapping and the validated directory view over the same bytes.
fn open_view(path: &std::path::Path, budget: &ContainerReadBudget) -> MmapV2DirectoryView {
    MmapV2DirectoryView::from_source(
        Arc::new(MmapRangeSource::open(path).expect("read-only mapping")),
        budget.clone(),
    )
    .expect("validated directory view")
}

/// Returns the mapping window of a borrowed payload, if it borrowed one.
fn mapped_range(payload: &CellPayload) -> Option<std::ops::Range<usize>> {
    match payload {
        CellPayload::Mapped { range, .. } => Some(range.clone()),
        CellPayload::Owned(_) | CellPayload::Shared { .. } => None,
    }
}

/// A raw chunk entry is a window of the mapping, not a copy.
#[test]
fn raw_chunk_entry_borrows_the_mapping_at_its_entry_offset() {
    let guid = StableGuid::from_path("chunk/raw.bin");
    let expected = payload(8192);
    let file = TempContainer::write(&container(&[(guid, expected.clone())], Codec::Raw, 1));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view");
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated reader");

    let entry = view.entry(guid).expect("entry metadata");
    let chunk = view.chunk(entry.chunk_id).expect("chunk metadata");
    let reads_before = source.range_read_count();
    let bytes_before = source.range_read_bytes();

    let delivered = view.entry_payload(guid).expect("mapped delivery");
    assert_eq!(delivered.kind(), PayloadKind::Mapped);
    assert!(delivered.is_mapped());
    let range = mapped_range(&delivered).expect("mapped payload");
    assert_eq!(range.start as u64, chunk.offset + entry.raw_offset);
    assert_eq!(range.len() as u64, entry.raw_len);

    let base = source.mapped_bytes().as_ptr() as usize;
    assert_eq!(
        delivered.as_bytes().as_ptr() as usize,
        base + range.start,
        "the payload must point inside the mapping at its recorded offset"
    );
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(delivered.as_bytes(), reader.read_all(guid).unwrap());

    // Borrowing performs no source read at all.
    assert_eq!(source.range_read_count(), reads_before);
    assert_eq!(source.range_read_bytes(), bytes_before);
    let stats = view.payload_delivery_stats();
    assert_eq!(stats.mapped_windows, 1);
    assert_eq!(stats.shared_slices, 0);
    assert_eq!(stats.chunk_decodes, 0);
    assert_eq!(stats.chunk_cache_hits, 0);
}

/// In a `BlockDeflate` chunk whose blocks are all stored raw, an entry is a
/// contiguous slice of the mapping: it is delivered without decoding it.
#[test]
fn incompressible_block_chunk_is_borrowed_without_decoding() {
    let guid = StableGuid::from_path("chunk/incompressible.bin");
    let expected = payload(2 * BLOCK);
    let file = TempContainer::write(&container(
        &[(guid, expected.clone())],
        Codec::BlockDeflate,
        1,
    ));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget).expect("view");
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated reader");

    let entry = view.entry(guid).expect("entry metadata");
    let chunk = view.chunk(entry.chunk_id).expect("chunk metadata");
    // Two blocks of incompressible bytes are stored verbatim after the header
    // and the two index records, so the entry starts exactly at data_offset.
    assert_eq!(chunk.raw_len, (2 * BLOCK) as u64);
    assert_eq!(
        chunk.stored_len,
        BLOCK_HEADER + 2 * BLOCK_RECORD + (2 * BLOCK) as u64
    );
    let expected_start = chunk.offset + BLOCK_HEADER + 2 * BLOCK_RECORD;

    let reads_before = source.range_read_count();
    let bytes_before = source.range_read_bytes();
    let delivered = view.entry_payload(guid).expect("borrowed delivery");
    assert_eq!(delivered.kind(), PayloadKind::Mapped);
    let range = mapped_range(&delivered).expect("mapped payload");
    assert_eq!(
        range.start as u64, expected_start,
        "raw blocks are contiguous in stored order, so the window sits at data_offset"
    );
    let base = source.mapped_bytes().as_ptr() as usize;
    assert_eq!(delivered.as_bytes().as_ptr() as usize, base + range.start);
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(delivered.as_bytes(), reader.read_all(guid).unwrap());
    // Classifying the entry reads only the block header and index, never the
    // payload bytes: 144 header + 2 * 80 index records.
    assert_eq!(source.range_read_count() - reads_before, 2);
    assert_eq!(
        source.range_read_bytes() - bytes_before,
        BLOCK_HEADER + 2 * BLOCK_RECORD
    );
    // The validated index is cached, so a repeat delivery reads nothing at all.
    let reads_after_first = source.range_read_count();
    let bytes_after_first = source.range_read_bytes();
    let repeated = view.entry_payload(guid).expect("repeated delivery");
    assert_eq!(repeated.as_bytes().as_ptr(), delivered.as_bytes().as_ptr());
    assert_eq!(source.range_read_count(), reads_after_first);
    assert_eq!(source.range_read_bytes(), bytes_after_first);
    let stats = view.payload_delivery_stats();
    assert_eq!(stats.mapped_windows, 2);
    assert_eq!(stats.chunk_decodes, 0);
    assert_eq!(stats.chunk_cache_hits, 0);
}

/// A chunk with one compressed and one raw block classifies per entry: the raw
/// block is borrowed, the compressed block is shared from one decode.
#[test]
fn mixed_block_chunk_borrows_raw_blocks_and_shares_decoded_ones() {
    let zeros_guid = StableGuid::from_path("chunk/zeros.bin");
    let random_guid = StableGuid::from_path("chunk/random.bin");
    let zeros = vec![0_u8; BLOCK];
    let random = payload(BLOCK);
    let file = TempContainer::write(&container(
        &[(zeros_guid, zeros.clone()), (random_guid, random.clone())],
        Codec::BlockDeflate,
        1,
    ));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone()).expect("view");
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated reader");

    let chunk = view.chunk(0).expect("chunk metadata");
    assert_eq!(chunk.raw_len, (2 * BLOCK) as u64);
    let random_entry = view.entry(random_guid).expect("random entry");
    assert_eq!(random_entry.raw_offset, BLOCK as u64);

    // Delivering the compressible entry first forces the one decode, so the
    // borrow of the raw block cannot be a side effect of delivery order.
    let decoded = view.entry_payload(zeros_guid).expect("shared delivery");
    assert_eq!(decoded.kind(), PayloadKind::Shared);
    assert!(!decoded.is_mapped());
    assert_eq!(decoded.as_bytes(), zeros.as_slice());
    assert_eq!(decoded.as_bytes(), reader.read_all(zeros_guid).unwrap());

    let borrowed = view.entry_payload(random_guid).expect("borrowed delivery");
    assert_eq!(borrowed.kind(), PayloadKind::Mapped);
    let range = mapped_range(&borrowed).expect("mapped payload");
    // Block 1 is the last stored range of the chunk, stored verbatim.
    let expected_start = chunk.offset + chunk.stored_len - BLOCK as u64;
    assert_eq!(range.start as u64, expected_start);
    let base = source.mapped_bytes().as_ptr() as usize;
    assert_eq!(borrowed.as_bytes().as_ptr() as usize, base + range.start);
    assert_eq!(borrowed.as_bytes(), random.as_slice());
    assert_eq!(borrowed.as_bytes(), reader.read_all(random_guid).unwrap());

    let stats = view.payload_delivery_stats();
    assert_eq!(stats.mapped_windows, 1);
    assert_eq!(stats.shared_slices, 1);
    assert_eq!(stats.chunk_decodes, 1);
    assert_eq!(stats.chunk_cache_hits, 0);
}

/// Every peer entry of a whole-chunk `Deflate` entry decodes that chunk once.
#[test]
fn deflate_chunk_decodes_once_for_all_peer_entries() {
    let guids = [
        StableGuid::from_path("chunk/peer-a.bin"),
        StableGuid::from_path("chunk/peer-b.bin"),
        StableGuid::from_path("chunk/peer-c.bin"),
    ];
    let bodies: [Vec<u8>; 3] = [payload(4096), payload(4096), payload(4096)];
    let file = TempContainer::write(&container(
        &[
            (guids[0], bodies[0].clone()),
            (guids[1], bodies[1].clone()),
            (guids[2], bodies[2].clone()),
        ],
        Codec::Deflate,
        1,
    ));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone()).expect("view");
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated reader");
    let chunk = view.chunk(0).expect("chunk metadata");
    assert_eq!(chunk.raw_len, 3 * 4096);

    let reads_before = source.range_read_count();
    let bytes_before = source.range_read_bytes();
    let mut delivered = Vec::new();
    for (index, guid) in guids.iter().enumerate() {
        let payload = view.entry_payload(*guid).expect("shared delivery");
        assert_eq!(payload.kind(), PayloadKind::Shared, "{payload:?}");
        assert_eq!(payload.as_bytes(), bodies[index].as_slice());
        assert_eq!(payload.as_bytes(), reader.read_all(*guid).unwrap());
        delivered.push(payload);
    }

    let stats = view.payload_delivery_stats();
    assert_eq!(stats.chunk_decodes, 1, "one decode serves the whole chunk");
    assert_eq!(stats.chunk_cache_hits, 2, "peers reuse that one decode");
    assert_eq!(stats.shared_slices, 3);
    assert_eq!(stats.mapped_windows, 0);

    // The whole-chunk decode copies the stored bytes exactly once, however many
    // entries it serves.
    assert_eq!(source.range_read_count() - reads_before, 1);
    assert_eq!(source.range_read_bytes() - bytes_before, chunk.stored_len);

    // Peer slices are spaced by their raw offsets inside one decoded buffer, so
    // they come from the shared chunk instead of per-entry allocations.
    let entry_a = view.entry(guids[0]).expect("entry a");
    let entry_b = view.entry(guids[1]).expect("entry b");
    let entry_c = view.entry(guids[2]).expect("entry c");
    let base = delivered[0].as_bytes().as_ptr() as usize;
    for (payload, entry) in delivered.iter().zip([entry_a, entry_b, entry_c]) {
        assert_eq!(
            payload.as_bytes().as_ptr() as usize - base,
            usize::try_from(entry.raw_offset).unwrap(),
            "the peer must sit at its raw offset inside the shared chunk"
        );
    }
}

/// A shared chunk keeps its budget reservation alive until it is released.
#[test]
fn shared_chunk_holds_one_chunk_reservation_until_cleared() {
    let guid = StableGuid::from_path("chunk/reservation.bin");
    let body = payload(8192);
    let file = TempContainer::write(&container(&[(guid, body)], Codec::Deflate, 1));
    let budget = ContainerReadBudget::new(ContainerReadLimits {
        max_in_flight_bytes: 6 * 8192,
        ..ContainerReadLimits::default()
    });
    let view = open_view(file.path(), &budget);
    let chunk = view.chunk(0).expect("chunk metadata");

    let first = view.entry_payload(guid).expect("shared delivery");
    assert_eq!(first.kind(), PayloadKind::Shared);
    assert!(
        budget.in_flight_bytes() >= chunk.raw_len,
        "the decoded chunk must be accounted for while it is live"
    );
    // A second delivery reuses the decoded chunk and reserves nothing further.
    let live = budget.in_flight_bytes();
    let second = view.entry_payload(guid).expect("shared delivery");
    assert_eq!(budget.in_flight_bytes(), live);
    drop(second);
    drop(first);
    assert!(budget.in_flight_bytes() >= chunk.raw_len);
    view.clear_payload_cache();
    assert_eq!(budget.in_flight_bytes(), 0);
}

/// A compressed entry streams block by block without materialising the entry.
#[test]
fn compressed_entry_streams_block_by_block() {
    let guid = StableGuid::from_path("chunk/stream.bin");
    let expected = vec![0_u8; 4 * BLOCK];
    let file = TempContainer::write(&container(
        &[(guid, expected.clone())],
        Codec::BlockDeflate,
        1,
    ));
    let budget = ContainerReadBudget::default();
    let view = open_view(file.path(), &budget);
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated reader");

    let mut pieces: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut peak_live = 0_u64;
    let status = view
        .stream_entry_payload(guid, &CpuBlockDecodeBackend, &mut |offset: u64,
                                                                  bytes: &[u8]|
         -> Result<
            (),
            ContainerError,
        > {
            peak_live = peak_live.max(budget.in_flight_bytes());
            assert!(
                bytes.len() <= BLOCK,
                "a streamed window must stay within one block"
            );
            pieces.push((offset, bytes.to_vec()));
            Ok(())
        })
        .expect("streamed delivery");

    assert_eq!(
        status,
        EntryStreamStatus::Streamed {
            bytes: (4 * BLOCK) as u64,
            windows: 4,
        }
    );
    let offsets: Vec<u64> = pieces.iter().map(|(offset, _)| *offset).collect();
    assert_eq!(
        offsets,
        vec![0, BLOCK as u64, 2 * BLOCK as u64, 3 * BLOCK as u64]
    );
    let streamed: Vec<u8> = pieces
        .iter()
        .flat_map(|(_, bytes)| bytes.iter().copied())
        .collect();
    assert_eq!(streamed, expected);
    assert_eq!(streamed, reader.read_all(guid).unwrap());
    assert!(
        peak_live < (4 * BLOCK) as u64,
        "streaming must not hold the whole entry live, peaked at {peak_live}"
    );
    // Streaming bypasses the shared chunk cache entirely: no decoded chunk is
    // retained, only the validated four-record block index (4 * 80 bytes).
    let stats = view.payload_delivery_stats();
    assert_eq!(stats.streamed_entries, 1);
    assert_eq!(stats.chunk_decodes, 0);
    assert_eq!(stats.shared_slices, 0);
    assert_eq!(stats.mapped_windows, 0);
    assert_eq!(budget.in_flight_bytes(), 4 * BLOCK_RECORD);
    view.clear_payload_cache();
    assert_eq!(budget.in_flight_bytes(), 0);
}

/// A reader without a mapping is the only path that owns an entry-sized buffer.
#[test]
fn memory_backing_is_the_owned_fallback() {
    let guid = StableGuid::from_path("chunk/memory.bin");
    let expected = payload(4096);
    let bytes = container(&[(guid, expected.clone())], Codec::Deflate, 1);
    let reader = ContainerReader::from_range_source(Arc::new(MemoryRangeSource::new(bytes)))
        .expect("validated range source");

    let delivered = reader.entry_payload(guid).expect("owned delivery");
    assert_eq!(delivered.kind(), PayloadKind::Owned);
    assert!(!delivered.is_mapped());
    assert_eq!(delivered.as_bytes(), expected.as_slice());
    assert_eq!(delivered.as_bytes(), reader.read_all(guid).unwrap());
    assert!(
        reader.payload_delivery_stats().is_none(),
        "a reader without a mapping has nothing to classify"
    );
}
