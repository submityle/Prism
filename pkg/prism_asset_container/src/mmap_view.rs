//! Zero-copy v2 directory lookup over a validated read-only mapping.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::mem::size_of;
use core::ops::Range;
use core::slice::ChunksExact;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use prism_asset::StableGuid;

use crate::block::{parse_index, BlockDecodeBackend, BlockIndex};
use crate::format::{
    read_u16, read_u32, read_u64, ChunkInfo, Codec, ContainerError, ContainerInfo, EntryInfo,
    CHUNK_FORMAT_VERSION, CHUNK_HEADER_SIZE, CHUNK_RECORD_SIZE, CHUNK_TABLE_RECORD_SIZE, MAGIC,
};
use crate::patch_apply::{
    PatchLimits, PatchView, INCREMENTAL_PATCH_HEADER_SIZE, INCREMENTAL_PATCH_MAGIC,
};
use crate::stream_decode::{
    classify_stream_codec, IncrementalDelivery, IncrementalPath, IncrementalReport,
    StreamDecodeStats, StreamSupport, StreamingDecoder,
};
use crate::{
    CellPayload, ContainerReadBudget, MmapRangeSource, PayloadCacheLimits, PayloadCacheStats,
    PayloadDeliveryStats, RangeSource, SharedChunk, StreamDecodeLimits,
};

use super::decode_chunk_source;

/// Read-only zero-copy index for a fully validated v2 container mapping.
///
/// Unlike [`super::ContainerReader`], this view does not retain one tree node
/// per entry. Lookups binary-search the canonical on-disk directory records.
#[derive(Clone)]
pub struct MmapV2DirectoryView {
    source: Arc<MmapRangeSource>,
    info: ContainerInfo,
    directory_offset: usize,
    entry_count: usize,
    table_offset: usize,
    chunk_count: usize,
    metadata_bytes: u64,
    budget: ContainerReadBudget,
    patch: Option<PatchView>,
    delivery: Arc<DeliveryCache>,
    stream: Arc<StreamingDecoder>,
}

/// Cumulative delivery counters, shared by every clone of a view.
///
/// Counters use atomics so the pure-mapping delivery path never takes a lock:
/// a raw entry still crosses threads exactly as before.
#[derive(Default)]
struct DeliveryCounters {
    mapped_windows: AtomicU64,
    shared_slices: AtomicU64,
    chunk_decodes: AtomicU64,
    chunk_cache_hits: AtomicU64,
    streamed_entries: AtomicU64,
}

impl DeliveryCounters {
    fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> PayloadDeliveryStats {
        PayloadDeliveryStats {
            mapped_windows: self.mapped_windows.load(Ordering::Relaxed),
            shared_slices: self.shared_slices.load(Ordering::Relaxed),
            chunk_decodes: self.chunk_decodes.load(Ordering::Relaxed),
            chunk_cache_hits: self.chunk_cache_hits.load(Ordering::Relaxed),
            streamed_entries: self.streamed_entries.load(Ordering::Relaxed),
        }
    }
}

/// Bounded multi-slot reuse cache with one decode per chunk in flight.
///
/// Slots are kept in least-recently-used order, oldest first, so serving a chunk
/// interleaved with unrelated chunks keeps every decode warm until the slot or
/// byte budget forces the oldest one out. Eviction therefore depends only on the
/// access sequence: no hash iteration, no timestamps, no thread identity.
///
/// A slot also retains the parsed `BlockDeflate` index, which keeps the
/// identity-window classification independent of delivery order: a raw block is
/// still borrowed after a peer entry forced that chunk to be decoded. Retained
/// values own their budget reservations, so the cache is released by
/// [`MmapV2DirectoryView::clear_payload_cache`], by eviction, or when the last
/// clone of the view drops.
///
/// Concurrent requests for one chunk find an [`Inflight`] entry and wait on its
/// condition variable instead of decoding a second copy. The leader publishes
/// its result before any waiter wakes, so every waiter observes exactly the
/// bytes or the error of that one decode.
struct DeliveryCache {
    limits: PayloadCacheLimits,
    state: Mutex<CacheState>,
    stats: DeliveryCounters,
}

/// Slots, accounting, and in-flight decodes, guarded by the cache mutex.
///
/// Every field is updated under the same lock as the slots it describes, so a
/// snapshot can never observe a byte count that disagrees with the slot list.
#[derive(Default)]
struct CacheState {
    slots: Vec<CacheSlot>,
    inflight: BTreeMap<u32, Arc<Inflight>>,
    cached_bytes: u64,
    evictions: u64,
    waiters: u32,
}

/// One retained chunk, either decoded, index-only, or both.
struct CacheSlot {
    chunk_id: u32,
    index: Option<Arc<BlockIndex>>,
    decoded: Option<Arc<SharedChunk>>,
}

/// One decode in progress, shared by the leader and every waiter.
struct Inflight {
    outcome: Mutex<InflightState>,
    published: Condvar,
}

/// State of an [`Inflight`] decode.
enum InflightState {
    Decoding,
    Ready(Result<Arc<SharedChunk>, ContainerError>),
}

impl Default for DeliveryCache {
    fn default() -> Self {
        Self::new(PayloadCacheLimits::default())
    }
}

impl DeliveryCache {
    fn new(limits: PayloadCacheLimits) -> Self {
        Self {
            limits,
            state: Mutex::new(CacheState::default()),
            stats: DeliveryCounters::default(),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, CacheState> {
        match self.state.lock() {
            Ok(guard) => guard,
            // A panic elsewhere cannot corrupt this state: it only ever holds
            // owned, validated buffers and counters, so recovering the guard
            // keeps every accessor panic-free.
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn snapshot(&self) -> PayloadCacheStats {
        let state = self.lock_state();
        PayloadCacheStats {
            cached_chunks: u32::try_from(state.slots.len()).unwrap_or(u32::MAX),
            cached_bytes: state.cached_bytes,
            evictions: state.evictions,
            waiters: state.waiters,
            cached_chunk_ids: state.slots.iter().map(|slot| slot.chunk_id).collect(),
        }
    }
}

impl CacheState {
    fn position(&self, chunk_id: u32) -> Option<usize> {
        self.slots.iter().position(|slot| slot.chunk_id == chunk_id)
    }

    fn cached_decoded(&self, chunk_id: u32) -> Option<Arc<SharedChunk>> {
        let position = self.position(chunk_id)?;
        self.slots
            .get(position)
            .and_then(|slot| slot.decoded.as_ref())
            .map(Arc::clone)
    }

    /// Marks the slot at `position` as most recently used.
    fn touch(&mut self, position: usize) {
        if position + 1 >= self.slots.len() {
            return;
        }
        if let Some(slot) = self.take(position) {
            self.slots.push(slot);
        }
    }

    fn take(&mut self, position: usize) -> Option<CacheSlot> {
        if position >= self.slots.len() {
            return None;
        }
        Some(self.slots.remove(position))
    }

    /// Drops the least recently used slot, charging back its decoded bytes.
    fn evict_oldest(&mut self) -> bool {
        let Some(slot) = self.take(0) else {
            return false;
        };
        self.cached_bytes = self.cached_bytes.saturating_sub(slot.decoded_bytes());
        self.evictions = self.evictions.saturating_add(1);
        true
    }
}

impl CacheSlot {
    fn decoded_bytes(&self) -> u64 {
        self.decoded.as_ref().map_or(0, |decoded| {
            u64::try_from(decoded.len()).unwrap_or(u64::MAX)
        })
    }
}

impl Inflight {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(InflightState::Decoding),
            published: Condvar::new(),
        }
    }

    fn lock_outcome(&self) -> MutexGuard<'_, InflightState> {
        match self.outcome.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Stores the decode outcome and wakes every waiter.
    fn publish(&self, decoded: Result<Arc<SharedChunk>, ContainerError>) {
        *self.lock_outcome() = InflightState::Ready(decoded);
        self.published.notify_all();
    }

    /// Blocks until the leader publishes, then shares its exact outcome.
    fn await_outcome(&self) -> Result<Arc<SharedChunk>, ContainerError> {
        let mut state = self.lock_outcome();
        loop {
            match &*state {
                InflightState::Ready(decoded) => return decoded.clone(),
                InflightState::Decoding => {
                    state = match self.published.wait(state) {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
        }
    }
}

/// How one chunk cache request was admitted.
enum CacheAdmission {
    Hit(Arc<SharedChunk>),
    Waiter(Arc<Inflight>),
    Leader(Arc<Inflight>),
}

/// How [`MmapV2DirectoryView::stream_entry_payload`] served one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryStreamStatus {
    /// Every byte was handed to the consumer in increasing raw-offset windows.
    Streamed {
        /// Total bytes handed over.
        bytes: u64,
        /// Number of windows the bytes were delivered in.
        windows: u64,
    },
    /// The chunk codec keeps no block index, so a block-granular borrow is
    /// impossible and nothing was consumed. Callers fall back to
    /// [`MmapV2DirectoryView::entry_payload`].
    NotStreamable {
        /// Codec of the chunk that owns the entry.
        codec: Codec,
    },
}

pub(crate) struct MmapGuidIter<'a> {
    records: ChunksExact<'a, u8>,
}

impl Iterator for MmapGuidIter<'_> {
    type Item = StableGuid;

    fn next(&mut self) -> Option<Self::Item> {
        self.records
            .next()
            .map(|record| read_guid(record).expect("validated fixed-width GUID record"))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.records.size_hint()
    }
}

impl ExactSizeIterator for MmapGuidIter<'_> {}

impl fmt::Debug for MmapV2DirectoryView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapV2DirectoryView")
            .field("info", &self.info)
            .field("entry_count", &self.entry_count)
            .field("chunk_count", &self.chunk_count)
            .field("metadata_bytes", &self.metadata_bytes)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
struct EntryValidation {
    guid: StableGuid,
    chunk_id: u32,
    raw_offset: u64,
    raw_len: u64,
    hash: [u8; 32],
}

impl MmapV2DirectoryView {
    /// Opens and fully validates a v2 chunk-table container using a read-only
    /// mapping. The file must remain immutable for the lifetime of this view.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, ContainerError> {
        Self::open_with_budget(path, ContainerReadBudget::default())
    }

    /// Opens a v2 container under an explicit shared read budget.
    pub fn open_with_budget(
        path: impl AsRef<std::path::Path>,
        budget: ContainerReadBudget,
    ) -> Result<Self, ContainerError> {
        let source = MmapRangeSource::open(path)
            .map_err(|error| ContainerError::Source(error.to_string()))?;
        Self::from_source(Arc::new(source), budget)
    }

    /// Fully validates an already-open immutable mapping and retains only its
    /// directory/table ranges rather than a per-entry tree.
    pub fn from_source(
        source: Arc<MmapRangeSource>,
        budget: ContainerReadBudget,
    ) -> Result<Self, ContainerError> {
        Self::from_source_with_patch_limits(source, budget, PatchLimits::default())
    }

    /// Fully validates an already-open immutable mapping under an explicit
    /// incremental patch policy.
    ///
    /// Bytes trailing the v2 container are parsed as `PAP1` segments; a segment
    /// that exceeds `patch_limits` is rejected before any payload is read.
    pub fn from_source_with_patch_limits(
        source: Arc<MmapRangeSource>,
        budget: ContainerReadBudget,
        patch_limits: PatchLimits,
    ) -> Result<Self, ContainerError> {
        let bytes = source.mapped_bytes();
        let limits = budget.limits();
        let source_len = u64::try_from(bytes.len()).map_err(|_| ContainerError::IntegerOverflow)?;
        limits.check("container bytes", source_len, limits.max_container_bytes)?;
        if source_len != source.len() {
            return Err(ContainerError::Truncated);
        }
        if bytes.len() < 12 {
            return Err(ContainerError::Truncated);
        }
        if bytes.get(..8) != Some(&MAGIC) {
            return Err(ContainerError::BadMagic);
        }
        let version = read_u16(bytes, 8)?;
        if version != CHUNK_FORMAT_VERSION {
            return Err(ContainerError::UnsupportedVersion(version));
        }
        if bytes.len() < CHUNK_HEADER_SIZE {
            return Err(ContainerError::Truncated);
        }
        let header = &bytes[..CHUNK_HEADER_SIZE];
        if usize::from(read_u16(header, 10)?) != CHUNK_HEADER_SIZE
            || read_u32(header, 12)? != 0
            || header[136..CHUNK_HEADER_SIZE].iter().any(|byte| *byte != 0)
        {
            return Err(ContainerError::InvalidHeader);
        }

        let entry_count_u32 = read_u32(header, 16)?;
        let chunk_count_u32 = read_u32(header, 20)?;
        let entry_count =
            usize::try_from(entry_count_u32).map_err(|_| ContainerError::IntegerOverflow)?;
        let chunk_count =
            usize::try_from(chunk_count_u32).map_err(|_| ContainerError::IntegerOverflow)?;
        let directory_offset_u64 = read_u64(header, 24)?;
        let directory_len = read_u64(header, 32)?;
        let table_offset_u64 = read_u64(header, 40)?;
        let table_len = read_u64(header, 48)?;
        let payload_offset = read_u64(header, 56)?;
        let total_len = read_u64(header, 64)?;
        let expected_directory_len = u64::from(entry_count_u32)
            .checked_mul(CHUNK_RECORD_SIZE as u64)
            .ok_or(ContainerError::IntegerOverflow)?;
        let expected_table_len = u64::from(chunk_count_u32)
            .checked_mul(CHUNK_TABLE_RECORD_SIZE as u64)
            .ok_or(ContainerError::IntegerOverflow)?;
        let directory_end = directory_offset_u64
            .checked_add(directory_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        let table_end = table_offset_u64
            .checked_add(table_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        if total_len > source_len {
            return Err(ContainerError::Truncated);
        }
        if total_len < source_len {
            // A trailing region must be an incremental patch segment; anything
            // else means the declared container length does not match the file.
            let tail = source_len - total_len;
            let long_enough = tail >= INCREMENTAL_PATCH_HEADER_SIZE as u64;
            let starts_with_magic = usize::try_from(total_len)
                .ok()
                .and_then(|start| bytes.get(start..))
                .is_some_and(|rest| rest.starts_with(&INCREMENTAL_PATCH_MAGIC));
            if !long_enough || !starts_with_magic {
                return Err(ContainerError::InvalidHeader);
            }
        }
        if directory_offset_u64 != CHUNK_HEADER_SIZE as u64
            || directory_len != expected_directory_len
            || table_offset_u64 < directory_end
            || table_offset_u64 % 8 != 0
            || table_len != expected_table_len
            || payload_offset < table_end
            || payload_offset > total_len
        {
            return Err(ContainerError::InvalidHeader);
        }
        limits.metadata(directory_len, table_len, entry_count_u32, chunk_count_u32)?;

        let directory_range = checked_range(directory_offset_u64, directory_len, bytes.len())?;
        let table_range = checked_range(table_offset_u64, table_len, bytes.len())?;
        let directory = &bytes[directory_range.clone()];
        let table = &bytes[table_range];
        if blake3::hash(directory).as_bytes() != &header[72..104]
            || blake3::hash(table).as_bytes() != &header[104..136]
        {
            return Err(ContainerError::HashMismatch);
        }
        validate_zero(
            bytes,
            directory_end,
            table_offset_u64,
            ContainerError::InvalidHeader,
        )?;
        validate_zero(
            bytes,
            table_end,
            payload_offset,
            ContainerError::InvalidHeader,
        )?;

        let chunk_vector_bytes = u64::from(chunk_count_u32)
            .checked_mul(size_of::<ChunkInfo>() as u64)
            .ok_or(ContainerError::IntegerOverflow)?;
        let chunk_scratch_bytes = chunk_vector_bytes
            .checked_mul(2)
            .ok_or(ContainerError::IntegerOverflow)?;
        let entry_scratch_bytes = u64::from(entry_count_u32)
            .checked_mul(size_of::<EntryValidation>() as u64)
            .ok_or(ContainerError::IntegerOverflow)?;
        let _scratch_reservation = budget.reserve(
            chunk_scratch_bytes
                .checked_add(entry_scratch_bytes)
                .ok_or(ContainerError::IntegerOverflow)?,
        )?;

        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(chunk_count)
            .map_err(|_| allocation_failed(chunk_scratch_bytes))?;
        let mut validation_decoded_bytes = 0_u64;
        for (index, record) in table.chunks_exact(CHUNK_TABLE_RECORD_SIZE).enumerate() {
            let id = u32::try_from(index).map_err(|_| ContainerError::IntegerOverflow)?;
            let chunk = parse_chunk_record(record, id)?;
            if chunk.codec == Codec::Raw && chunk.stored_len != chunk.raw_len {
                return Err(ContainerError::InvalidDirectory);
            }
            limits.unit(chunk.stored_len, chunk.raw_len)?;
            validation_decoded_bytes = validation_decoded_bytes
                .checked_add(chunk.raw_len)
                .ok_or(ContainerError::IntegerOverflow)?;
            limits.check(
                "validation decoded bytes",
                validation_decoded_bytes,
                limits.max_validation_decoded_bytes,
            )?;
            let chunk_end = chunk
                .offset
                .checked_add(chunk.stored_len)
                .ok_or(ContainerError::IntegerOverflow)?;
            if chunk.offset < payload_offset || chunk_end > total_len {
                return Err(ContainerError::OutOfBounds);
            }
            chunks.push(chunk);
        }

        let mut physical_chunks = Vec::new();
        physical_chunks
            .try_reserve_exact(chunks.len())
            .map_err(|_| allocation_failed(chunk_scratch_bytes))?;
        physical_chunks.extend_from_slice(&chunks);
        physical_chunks.sort_unstable_by_key(|chunk| (chunk.offset, chunk.id));
        let mut stored_cursor = payload_offset;
        let mut raw_cursor = payload_offset;
        for &chunk in &physical_chunks {
            if chunk.offset < stored_cursor || chunk.offset < raw_cursor {
                return Err(ContainerError::OutOfBounds);
            }
            let raw_end = chunk
                .offset
                .checked_add(chunk.raw_len)
                .ok_or(ContainerError::IntegerOverflow)?;
            validate_zero(
                bytes,
                stored_cursor,
                chunk.offset,
                ContainerError::InvalidDirectory,
            )?;
            stored_cursor = chunk
                .offset
                .checked_add(chunk.stored_len)
                .ok_or(ContainerError::IntegerOverflow)?;
            raw_cursor = raw_end;
        }
        if let Some(last) = chunks.iter().max_by_key(|chunk| chunk.offset) {
            let expected_end = last
                .offset
                .checked_add(last.raw_len.max(last.stored_len))
                .ok_or(ContainerError::IntegerOverflow)?;
            if expected_end != total_len {
                return Err(ContainerError::InvalidDirectory);
            }
        } else if payload_offset != total_len {
            return Err(ContainerError::InvalidDirectory);
        }
        validate_zero(
            bytes,
            stored_cursor,
            total_len,
            ContainerError::InvalidDirectory,
        )?;

        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_count)
            .map_err(|_| allocation_failed(entry_scratch_bytes))?;
        let mut previous_guid = None;
        for record in directory.chunks_exact(CHUNK_RECORD_SIZE) {
            let guid = read_guid(record)?;
            if previous_guid.is_some_and(|previous| previous >= guid) {
                return Err(ContainerError::InvalidDirectory);
            }
            previous_guid = Some(guid);
            let chunk_id = read_u32(record, 16)?;
            let chunk = chunks
                .get(usize::try_from(chunk_id).map_err(|_| ContainerError::IntegerOverflow)?)
                .copied()
                .ok_or(ContainerError::InvalidDirectory)?;
            let raw_offset = read_u64(record, 24)?;
            let raw_len = read_u64(record, 32)?;
            let raw_end = raw_offset
                .checked_add(raw_len)
                .ok_or(ContainerError::IntegerOverflow)?;
            if record[20..24].iter().any(|byte| *byte != 0)
                || record[76..80].iter().any(|byte| *byte != 0)
                || raw_end > chunk.raw_len
            {
                return Err(ContainerError::InvalidDirectory);
            }
            let alignment = u32::from_le_bytes(
                record[72..76]
                    .try_into()
                    .map_err(|_| ContainerError::InvalidDirectory)?,
            );
            let absolute = chunk
                .offset
                .checked_add(raw_offset)
                .ok_or(ContainerError::IntegerOverflow)?;
            if alignment == 0
                || !alignment.is_power_of_two()
                || absolute % u64::from(alignment) != 0
            {
                return Err(ContainerError::InvalidDirectory);
            }
            let hash = record[40..72]
                .try_into()
                .map_err(|_| ContainerError::InvalidDirectory)?;
            entries.push(EntryValidation {
                guid,
                chunk_id,
                raw_offset,
                raw_len,
                hash,
            });
        }
        let actual_chunk_bytes = capacity_bytes(chunks.capacity(), size_of::<ChunkInfo>())?
            .checked_add(capacity_bytes(
                physical_chunks.capacity(),
                size_of::<ChunkInfo>(),
            )?)
            .ok_or(ContainerError::IntegerOverflow)?;
        let actual_entry_bytes = capacity_bytes(entries.capacity(), size_of::<EntryValidation>())?;
        let actual_scratch_bytes = actual_chunk_bytes
            .checked_add(actual_entry_bytes)
            .ok_or(ContainerError::IntegerOverflow)?;
        let requested_scratch_bytes = chunk_scratch_bytes
            .checked_add(entry_scratch_bytes)
            .ok_or(ContainerError::IntegerOverflow)?;
        let _capacity_adjustment = if actual_scratch_bytes > requested_scratch_bytes {
            Some(budget.reserve(actual_scratch_bytes - requested_scratch_bytes)?)
        } else {
            None
        };
        entries.sort_unstable_by_key(|entry| {
            (entry.chunk_id, entry.raw_offset, entry.raw_len, entry.guid)
        });

        let mapped_source: &dyn RangeSource = source.as_ref();
        let metadata_bytes = directory_len
            .checked_add(table_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        let mut position = 0;
        for chunk_id in 0..chunk_count_u32 {
            let begin = position;
            while position < entries.len() && entries[position].chunk_id == chunk_id {
                position += 1;
            }
            if position == begin {
                return Err(ContainerError::InvalidDirectory);
            }
            let chunk_index =
                usize::try_from(chunk_id).map_err(|_| ContainerError::IntegerOverflow)?;
            let chunk = *chunks
                .get(chunk_index)
                .ok_or(ContainerError::InvalidDirectory)?;
            let decoded = if matches!(chunk.codec, Codec::Deflate | Codec::BlockDeflate) {
                let decoded = decode_chunk_source(
                    mapped_source,
                    chunk,
                    metadata_bytes,
                    &budget,
                    &crate::block::CpuBlockDecodeBackend,
                )?;
                if blake3::hash(&decoded).as_bytes() != &chunk.hash {
                    return Err(ContainerError::HashMismatch);
                }
                Some(decoded)
            } else {
                let range = checked_range(chunk.offset, chunk.raw_len, bytes.len())?;
                if blake3::hash(&bytes[range]).as_bytes() != &chunk.hash {
                    return Err(ContainerError::HashMismatch);
                }
                None
            };
            let mut raw_cursor = 0_u64;
            for entry in &entries[begin..position] {
                if entry.raw_offset < raw_cursor {
                    return Err(ContainerError::InvalidDirectory);
                }
                let entry_end = entry
                    .raw_offset
                    .checked_add(entry.raw_len)
                    .ok_or(ContainerError::IntegerOverflow)?;
                if let Some(decoded) = &decoded {
                    let gap_start =
                        usize::try_from(raw_cursor).map_err(|_| ContainerError::IntegerOverflow)?;
                    let start = usize::try_from(entry.raw_offset)
                        .map_err(|_| ContainerError::IntegerOverflow)?;
                    let end =
                        usize::try_from(entry_end).map_err(|_| ContainerError::IntegerOverflow)?;
                    if decoded[gap_start..start].iter().any(|byte| *byte != 0) {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    if blake3::hash(&decoded[start..end]).as_bytes() != &entry.hash {
                        return Err(ContainerError::HashMismatch);
                    }
                } else {
                    let gap_start = chunk
                        .offset
                        .checked_add(raw_cursor)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    let start = chunk
                        .offset
                        .checked_add(entry.raw_offset)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    let end = chunk
                        .offset
                        .checked_add(entry_end)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    let gap = checked_range(gap_start, start - gap_start, bytes.len())?;
                    if bytes[gap].iter().any(|byte| *byte != 0) {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    let payload = checked_range(start, end - start, bytes.len())?;
                    if blake3::hash(&bytes[payload]).as_bytes() != &entry.hash {
                        return Err(ContainerError::HashMismatch);
                    }
                }
                raw_cursor = entry_end;
            }
            if raw_cursor != chunk.raw_len {
                return Err(ContainerError::InvalidDirectory);
            }
        }
        if position != entries.len() {
            return Err(ContainerError::InvalidDirectory);
        }

        // The identity covers the base container only, so a patched file keeps
        // the digest of the bytes a patch was built against.
        let base_len = usize::try_from(total_len).map_err(|_| ContainerError::IntegerOverflow)?;
        let content_hash =
            *blake3::hash(bytes.get(..base_len).ok_or(ContainerError::Truncated)?).as_bytes();
        let generation = u64::from_le_bytes(
            content_hash[..8]
                .try_into()
                .map_err(|_| ContainerError::InvalidHeader)?,
        );
        let info = ContainerInfo {
            version: CHUNK_FORMAT_VERSION,
            entry_count: entry_count_u32,
            chunk_count: chunk_count_u32,
            total_len,
            content_hash,
            generation,
        };
        let directory_start =
            usize::try_from(directory_offset_u64).map_err(|_| ContainerError::IntegerOverflow)?;
        let patch = if source_len > total_len {
            let extra = source_len - total_len;
            match PatchView::parse_from_source(&*source, &info, patch_limits, &budget, &|guid| {
                directory_contains(bytes, directory_start, entry_count, guid)
            }) {
                Ok(view) => view,
                // A trailing region that cannot hold a segment header, or that
                // starts with a foreign magic, means the declared total length
                // is wrong rather than that a patch was applied.
                Err(ContainerError::NotAPatchSegment) => {
                    return Err(ContainerError::InvalidHeader);
                }
                Err(ContainerError::Truncated) if extra < INCREMENTAL_PATCH_HEADER_SIZE as u64 => {
                    return Err(ContainerError::InvalidHeader);
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        Ok(Self {
            source,
            info,
            directory_offset: directory_start,
            entry_count,
            table_offset: usize::try_from(table_offset_u64)
                .map_err(|_| ContainerError::IntegerOverflow)?,
            chunk_count,
            metadata_bytes,
            budget,
            patch,
            delivery: Arc::new(DeliveryCache::default()),
            stream: Arc::new(StreamingDecoder::new(
                StreamDecodeLimits::default(),
                PayloadCacheLimits::default(),
            )),
        })
    }

    /// Returns the validated container identity and counts.
    #[must_use]
    pub const fn info(&self) -> ContainerInfo {
        self.info
    }

    /// Returns validated directory metadata for one GUID using binary search.
    #[must_use]
    pub fn entry(&self, guid: StableGuid) -> Option<EntryInfo> {
        if let Some(patch) = &self.patch {
            if let Some(entry) = patch.entry(guid) {
                return Some(entry);
            }
            if patch.is_deleted(guid) {
                return None;
            }
        }
        let bytes = self.source.mapped_bytes();
        let mut low = 0_usize;
        let mut high = self.entry_count;
        while low < high {
            let middle = low + (high - low) / 2;
            let start = self.directory_offset + middle * CHUNK_RECORD_SIZE;
            let record = bytes.get(start..start + CHUNK_RECORD_SIZE)?;
            let current = read_guid(record).ok()?;
            match current.cmp(&guid) {
                core::cmp::Ordering::Less => low = middle + 1,
                core::cmp::Ordering::Greater => high = middle,
                core::cmp::Ordering::Equal => return self.decode_entry_record(record),
            }
        }
        None
    }

    /// Returns whether the validated directory contains `guid`.
    #[must_use]
    pub fn contains(&self, guid: StableGuid) -> bool {
        self.entry(guid).is_some()
    }

    /// Returns the validated incremental patch view, if this file carries one.
    #[must_use]
    pub fn patch(&self) -> Option<&PatchView> {
        self.patch.as_ref()
    }

    /// Delivers one validated entry as a borrowed window or an owned buffer.
    ///
    /// Classification is decided per entry from the validated layout, and each
    /// case is counted in [`Self::payload_delivery_stats`]:
    ///
    /// 1. A `Raw` chunk stores the entry verbatim, so the payload is
    ///    [`CellPayload::Mapped`] over `chunk.offset + entry.raw_offset`.
    /// 2. A `BlockDeflate` chunk borrows the same way when every block covering
    ///    the entry stores its bytes raw (see [`BlockIndex::identity_window`]):
    ///    contiguous raw blocks store exactly their decoded bytes, so the entry
    ///    is a contiguous slice of the mapping and is [`CellPayload::Mapped`]
    ///    without decoding anything. Incompressible `BlockDeflate` blocks take
    ///    this path, including blocks that follow a compressed one.
    /// 3. Any other compressed entry genuinely needs decoding. The chunk is
    ///    decoded at most once, retained in a bounded multi-slot cache, and
    ///    shared: the entry becomes [`CellPayload::Shared`], one window of that
    ///    buffer, so peers cost a slice instead of another decode or another
    ///    cell-sized copy. A concurrent request for the same chunk joins the
    ///    decode already in flight instead of starting a second one.
    ///
    /// Every path re-hashes the delivered bytes against the directory checksum,
    /// so a wrong classification can only fail closed, never hand out bad bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::MissingAsset`] for an unknown GUID,
    /// [`ContainerError::OutOfBounds`] or [`ContainerError::Truncated`] when a
    /// validated range falls outside the mapping, and
    /// [`ContainerError::HashMismatch`] when the bytes no longer match the
    /// directory checksum.
    pub fn entry_payload(&self, guid: StableGuid) -> Result<CellPayload, ContainerError> {
        self.entry_payload_with_backend(guid, &crate::block::CpuBlockDecodeBackend)
    }

    /// Delivers one validated entry using an explicit block-decode backend.
    ///
    /// This is the same zero-copy delivery as [`Self::entry_payload`], but it
    /// routes `BlockDeflate` chunks through the caller's backend instead of the
    /// CPU implementation.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`Self::entry_payload`], plus whatever the
    /// block backend reports through [`ContainerError::BlockDecodeFailed`].
    pub fn entry_payload_with_backend(
        &self,
        guid: StableGuid,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<CellPayload, ContainerError> {
        if let Some(patch) = &self.patch {
            if let Some(payload) = patch.payload(guid) {
                return Ok(CellPayload::Owned(payload.to_vec()));
            }
            if patch.is_deleted(guid) {
                return Err(ContainerError::MissingAsset(guid));
            }
        }
        let entry = self.entry(guid).ok_or(ContainerError::MissingAsset(guid))?;
        let chunk = self
            .chunk(entry.chunk_id)
            .ok_or(ContainerError::InvalidDirectory)?;
        if chunk.codec == Codec::Raw {
            let start = chunk
                .offset
                .checked_add(entry.raw_offset)
                .ok_or(ContainerError::IntegerOverflow)?;
            let range = self.mapped_window(start, &entry)?;
            DeliveryCounters::bump(&self.delivery.stats.mapped_windows);
            return Ok(CellPayload::Mapped {
                source: Arc::clone(&self.source),
                range,
            });
        }
        if chunk.codec == Codec::BlockDeflate {
            let index = self.block_index(chunk)?;
            if let Some(stored_offset) = index.identity_window(entry.raw_offset, entry.raw_len)? {
                let start = chunk
                    .offset
                    .checked_add(stored_offset)
                    .ok_or(ContainerError::IntegerOverflow)?;
                let range = self.mapped_window(start, &entry)?;
                DeliveryCounters::bump(&self.delivery.stats.mapped_windows);
                return Ok(CellPayload::Mapped {
                    source: Arc::clone(&self.source),
                    range,
                });
            }
        }
        let decoded = self.decoded_chunk(chunk, block_decode_backend)?;
        let start =
            usize::try_from(entry.raw_offset).map_err(|_| ContainerError::IntegerOverflow)?;
        let end = usize::try_from(
            entry
                .raw_offset
                .checked_add(entry.raw_len)
                .ok_or(ContainerError::IntegerOverflow)?,
        )
        .map_err(|_| ContainerError::IntegerOverflow)?;
        let slice = decoded
            .bytes()
            .get(start..end)
            .ok_or(ContainerError::OutOfBounds)?;
        if blake3::hash(slice).as_bytes() != &entry.hash {
            return Err(ContainerError::HashMismatch);
        }
        DeliveryCounters::bump(&self.delivery.stats.shared_slices);
        Ok(CellPayload::shared(decoded, start..end))
    }

    /// Streams one validated entry to `consume` without materialising it.
    ///
    /// This is the borrowing alternative to [`Self::entry_payload`] for payloads
    /// larger than the in-flight budget. Raw chunks and identity blocks are
    /// handed over as one window of the mapping. A `BlockDeflate` chunk that
    /// must be decoded is walked block by block
    /// ([`BlockIndex::for_each_decoded_block`]), so peak memory stays near one
    /// block instead of one chunk.
    ///
    /// `consume` receives each piece's offset relative to the start of the entry
    /// and never more than one block of bytes. Pieces arrive in increasing
    /// offset order and cover the entry exactly once. A whole-chunk `Deflate`
    /// chunk has no block index, so it is reported as
    /// [`EntryStreamStatus::NotStreamable`] without consuming anything.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::MissingAsset`] for an unknown GUID and
    /// propagates range, hash, budget, backend and consumer errors; the first
    /// error stops the stream.
    pub fn stream_entry_payload<F>(
        &self,
        guid: StableGuid,
        block_decode_backend: &dyn BlockDecodeBackend,
        consume: &mut F,
    ) -> Result<EntryStreamStatus, ContainerError>
    where
        F: FnMut(u64, &[u8]) -> Result<(), ContainerError>,
    {
        if let Some(patch) = &self.patch {
            if let Some(payload) = patch.payload(guid) {
                consume(0, &payload)?;
                DeliveryCounters::bump(&self.delivery.stats.streamed_entries);
                return Ok(EntryStreamStatus::Streamed {
                    bytes: payload.len() as u64,
                    windows: 1,
                });
            }
            if patch.is_deleted(guid) {
                return Err(ContainerError::MissingAsset(guid));
            }
        }
        let entry = self.entry(guid).ok_or(ContainerError::MissingAsset(guid))?;
        let chunk = self
            .chunk(entry.chunk_id)
            .ok_or(ContainerError::InvalidDirectory)?;
        match chunk.codec {
            Codec::Raw => {
                let start = chunk
                    .offset
                    .checked_add(entry.raw_offset)
                    .ok_or(ContainerError::IntegerOverflow)?;
                let range = self.mapped_window(start, &entry)?;
                let bytes = self
                    .source
                    .mapped_bytes()
                    .get(range)
                    .ok_or(ContainerError::OutOfBounds)?;
                consume(0, bytes)?;
                DeliveryCounters::bump(&self.delivery.stats.streamed_entries);
                Ok(EntryStreamStatus::Streamed {
                    bytes: entry.raw_len,
                    windows: 1,
                })
            }
            Codec::BlockDeflate => {
                let index = self.block_index(chunk)?;
                if let Some(stored_offset) =
                    index.identity_window(entry.raw_offset, entry.raw_len)?
                {
                    let start = chunk
                        .offset
                        .checked_add(stored_offset)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    let range = self.mapped_window(start, &entry)?;
                    let bytes = self
                        .source
                        .mapped_bytes()
                        .get(range)
                        .ok_or(ContainerError::OutOfBounds)?;
                    consume(0, bytes)?;
                    DeliveryCounters::bump(&self.delivery.stats.streamed_entries);
                    return Ok(EntryStreamStatus::Streamed {
                        bytes: entry.raw_len,
                        windows: 1,
                    });
                }
                let base = entry.raw_offset;
                let mut windows = 0_u64;
                let mut forward = |offset: u64, piece: &[u8]| {
                    let relative = offset
                        .checked_sub(base)
                        .ok_or(ContainerError::InvalidRange)?;
                    windows = windows.saturating_add(1);
                    consume(relative, piece)
                };
                index.for_each_decoded_block(
                    self.source.as_ref(),
                    entry.raw_offset,
                    entry.raw_len,
                    &self.budget,
                    block_decode_backend,
                    &mut forward,
                )?;
                DeliveryCounters::bump(&self.delivery.stats.streamed_entries);
                Ok(EntryStreamStatus::Streamed {
                    bytes: entry.raw_len,
                    windows,
                })
            }
            _ => Ok(EntryStreamStatus::NotStreamable { codec: chunk.codec }),
        }
    }

    /// Delivers one validated entry by decoding only the bytes it needs.
    ///
    /// This is the on-demand alternative to [`Self::entry_payload`]. A `Raw`
    /// chunk, and a `BlockDeflate` chunk whose covering blocks all store their
    /// bytes raw, still deliver a window of the mapping with no decode. Everything
    /// else is inflated for the entry's own window only:
    ///
    /// - A whole-chunk `Deflate` stream is read forward from the chunk start until
    ///   the entry's last byte, discarding the prefix and never inflating the
    ///   chunk tail, so a small entry in a large chunk costs a small decode. The
    ///   returned [`IncrementalReport::decoded_bytes`] is the number of bytes the
    ///   inflater had to produce, which is what makes that saving assertable.
    /// - A `BlockDeflate` chunk decodes only the blocks covering the entry
    ///   ([`BlockIndex::decode_range_with_backend_report`]), and the report counts
    ///   the bytes those blocks decode — the whole chunk is never decoded.
    ///
    /// Windows are retained in a bounded least-recently-used cache and deduplicated
    /// in flight, so repeating the request costs no decode. Every decode is
    /// admitted against [`StreamDecodeLimits`] first; a request over a ceiling is
    /// refused with [`ContainerError::ResourceLimit`] before any read or
    /// allocation, which is the backpressure signal
    /// [`Self::stream_decode_stats`] also exposes.
    ///
    /// The delivered bytes are checked against the directory checksum of the
    /// entry. The chunk checksum is deliberately not checked here: verifying it
    /// would require decoding the whole chunk, which is the cost this path exists
    /// to avoid. Block windows are additionally covered by per-block checksums.
    ///
    /// A codec and backend combination that cannot decode incrementally returns
    /// [`IncrementalDelivery::NotStreamable`] without decoding anything, and is
    /// counted in [`StreamDecodeStats::not_streamable`]; it never falls back to a
    /// silent whole-chunk decode.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::MissingAsset`] for an unknown GUID,
    /// [`ContainerError::OutOfBounds`] or [`ContainerError::Truncated`] when a
    /// validated range falls outside the mapping,
    /// [`ContainerError::HashMismatch`] when the bytes no longer match the
    /// directory checksum, and [`ContainerError::ResourceLimit`] when a streaming
    /// ceiling refuses the decode.
    pub fn entry_payload_incremental(
        &self,
        guid: StableGuid,
    ) -> Result<IncrementalDelivery, ContainerError> {
        self.entry_payload_incremental_with_backend(guid, &crate::block::CpuBlockDecodeBackend)
    }

    /// Delivers one validated entry incrementally using an explicit block backend.
    ///
    /// # Errors
    ///
    /// Returns the same variants as [`Self::entry_payload_incremental`], plus
    /// whatever the block backend reports.
    pub fn entry_payload_incremental_with_backend(
        &self,
        guid: StableGuid,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<IncrementalDelivery, ContainerError> {
        if let Some(patch) = &self.patch {
            if let Some(payload) = patch.payload(guid) {
                let bytes = payload.to_vec();
                let delivered =
                    u64::try_from(bytes.len()).map_err(|_| ContainerError::IntegerOverflow)?;
                return Ok(IncrementalDelivery::Delivered {
                    payload: CellPayload::Owned(bytes),
                    report: IncrementalReport {
                        path: IncrementalPath::Inline,
                        decoded_bytes: 0,
                        delivered_bytes: delivered,
                        chunk_raw_bytes: 0,
                        blocks: 0,
                    },
                });
            }
            if patch.is_deleted(guid) {
                return Err(ContainerError::MissingAsset(guid));
            }
        }
        let entry = self.entry(guid).ok_or(ContainerError::MissingAsset(guid))?;
        let chunk = self
            .chunk(entry.chunk_id)
            .ok_or(ContainerError::InvalidDirectory)?;
        if let StreamSupport::NotStreamable { codec } =
            classify_stream_codec(chunk.codec, block_decode_backend)
        {
            self.stream.count_not_streamable();
            return Ok(IncrementalDelivery::NotStreamable { codec });
        }
        if chunk.codec == Codec::Raw {
            let start = chunk
                .offset
                .checked_add(entry.raw_offset)
                .ok_or(ContainerError::IntegerOverflow)?;
            let range = self.mapped_window(start, &entry)?;
            DeliveryCounters::bump(&self.delivery.stats.mapped_windows);
            return Ok(self.mapped_incremental(range, &entry, chunk.raw_len));
        }
        let index = if chunk.codec == Codec::BlockDeflate {
            Some(self.block_index(chunk)?)
        } else {
            None
        };
        if let Some(index) = &index
            && let Some(stored_offset) = index.identity_window(entry.raw_offset, entry.raw_len)?
        {
            let start = chunk
                .offset
                .checked_add(stored_offset)
                .ok_or(ContainerError::IntegerOverflow)?;
            let range = self.mapped_window(start, &entry)?;
            DeliveryCounters::bump(&self.delivery.stats.mapped_windows);
            return Ok(self.mapped_incremental(range, &entry, chunk.raw_len));
        }
        let window = entry.raw_offset
            ..entry
                .raw_offset
                .checked_add(entry.raw_len)
                .ok_or(ContainerError::IntegerOverflow)?;
        let delivery = self.stream.window(
            self.source.as_ref(),
            &chunk,
            index.as_deref(),
            window,
            &self.budget,
            block_decode_backend,
        )?;
        let len = usize::try_from(entry.raw_len).map_err(|_| ContainerError::IntegerOverflow)?;
        if delivery.bytes.len() != len {
            return Err(ContainerError::LengthMismatch);
        }
        if blake3::hash(delivery.bytes.bytes()).as_bytes() != &entry.hash {
            return Err(ContainerError::HashMismatch);
        }
        DeliveryCounters::bump(&self.delivery.stats.streamed_entries);
        Ok(IncrementalDelivery::Delivered {
            payload: CellPayload::shared(delivery.bytes, 0..len),
            report: IncrementalReport {
                path: IncrementalPath::Windowed,
                decoded_bytes: delivery.decoded_bytes,
                delivered_bytes: entry.raw_len,
                chunk_raw_bytes: chunk.raw_len,
                blocks: delivery.blocks,
            },
        })
    }

    /// Wraps one verified mapping window as an incremental delivery report.
    fn mapped_incremental(
        &self,
        range: Range<usize>,
        entry: &EntryInfo,
        chunk_raw_len: u64,
    ) -> IncrementalDelivery {
        IncrementalDelivery::Delivered {
            payload: CellPayload::Mapped {
                source: Arc::clone(&self.source),
                range,
            },
            report: IncrementalReport {
                path: IncrementalPath::Mapped,
                decoded_bytes: 0,
                delivered_bytes: entry.raw_len,
                chunk_raw_bytes: chunk_raw_len,
                blocks: 0,
            },
        }
    }

    /// Returns the cumulative delivery counters of this view.
    ///
    /// Clones of a view share the counters, so a reader that hands out clones
    /// still reports one consistent history.
    #[must_use]
    pub fn payload_delivery_stats(&self) -> PayloadDeliveryStats {
        self.delivery.stats.snapshot()
    }

    /// Returns the cache ceilings this view enforces.
    #[must_use]
    pub fn payload_cache_limits(&self) -> PayloadCacheLimits {
        self.delivery.limits
    }

    /// Replaces the cache ceilings of a fresh view.
    ///
    /// Call this before the view delivers its first entry or hands out clones:
    /// the ceilings live in the cache that clones share, so replacing them on a
    /// view that is already in use would leave its clones on the old cache.
    #[must_use]
    pub fn with_payload_cache_limits(mut self, limits: PayloadCacheLimits) -> Self {
        let stream_limits = self.stream.limits();
        self.delivery = Arc::new(DeliveryCache::new(limits));
        self.stream = Arc::new(StreamingDecoder::new(stream_limits, limits));
        self
    }

    /// Returns the current cache occupancy and eviction history.
    ///
    /// The snapshot is consistent with concurrent deliveries and is fully
    /// reproducible: the same access sequence over a fresh view reports the same
    /// slots, bytes, and evictions.
    #[must_use]
    pub fn payload_cache_stats(&self) -> PayloadCacheStats {
        self.delivery.snapshot()
    }

    /// Drops every cached decoded chunk, parsed block index, and retained
    /// streaming window.
    ///
    /// This releases the in-flight budget reservation held on behalf of the cache
    /// slots. Payloads already delivered keep their own reference to the decoded
    /// chunk, and therefore keep its bytes alive and accounted for. A decode
    /// already in flight still completes and may retain its result afterwards.
    pub fn clear_payload_cache(&self) {
        let mut state = self.delivery.lock_state();
        state.slots.clear();
        state.cached_bytes = 0;
        drop(state);
        self.stream.clear();
    }

    /// Returns the streaming-decode ceilings this view enforces.
    #[must_use]
    pub fn stream_decode_limits(&self) -> StreamDecodeLimits {
        self.stream.limits()
    }

    /// Replaces the streaming-decode ceilings of a fresh view.
    ///
    /// Call this before the view delivers its first entry or hands out clones: the
    /// admission gate and the window cache are shared by clones, so replacing them
    /// on a view that is already in use would leave its clones on the old decoder.
    #[must_use]
    pub fn with_stream_decode_limits(mut self, limits: StreamDecodeLimits) -> Self {
        self.stream = Arc::new(StreamingDecoder::new(limits, self.delivery.limits));
        self
    }

    /// Returns the streaming-decode occupancy and counters.
    ///
    /// Clones of a view share the gate and the window cache, so they report one
    /// consistent history. `pressure` is the backpressure surface: it names the
    /// in-flight decodes, the waiters queued behind them, the requests refused so
    /// far, and the peaks of both, which lets a caller slow down before the next
    /// request is refused.
    #[must_use]
    pub fn stream_decode_stats(&self) -> StreamDecodeStats {
        self.stream.snapshot()
    }

    /// Validates and returns the mapping window for one entry.
    fn mapped_window(
        &self,
        absolute_start: u64,
        entry: &EntryInfo,
    ) -> Result<Range<usize>, ContainerError> {
        let bytes = self.source.mapped_bytes();
        let range = checked_range(absolute_start, entry.raw_len, bytes.len())?;
        let borrowed = bytes
            .get(range.clone())
            .ok_or(ContainerError::OutOfBounds)?;
        if blake3::hash(borrowed).as_bytes() != &entry.hash {
            return Err(ContainerError::HashMismatch);
        }
        Ok(range)
    }

    /// Returns the parsed `BlockDeflate` index of `chunk`, parsing it once.
    ///
    /// The index is retained in the chunk's slot, so repeated classification of
    /// one chunk reads the index record at most once even when the decoded bytes
    /// were evicted in between.
    fn block_index(&self, chunk: ChunkInfo) -> Result<Arc<BlockIndex>, ContainerError> {
        if let Some(index) = self.cached_index(chunk.id) {
            return Ok(index);
        }
        let index = parse_index(
            self.source.as_ref(),
            chunk.offset,
            chunk.stored_len,
            self.metadata_bytes,
            &self.budget,
        )?;
        if index.raw_len() != chunk.raw_len || index.wire_len() != chunk.stored_len {
            return Err(ContainerError::LengthMismatch);
        }
        let index = Arc::new(index);
        self.retain_index(chunk.id, Arc::clone(&index));
        Ok(index)
    }

    /// Returns the retained index of `chunk_id` and marks the slot as used.
    fn cached_index(&self, chunk_id: u32) -> Option<Arc<BlockIndex>> {
        let mut state = self.delivery.lock_state();
        let position = state.position(chunk_id)?;
        let index = state
            .slots
            .get(position)
            .and_then(|slot| slot.index.as_ref())
            .map(Arc::clone)?;
        state.touch(position);
        Some(index)
    }

    /// Retains `index` for `chunk_id`, evicting the oldest slot when full.
    fn retain_index(&self, chunk_id: u32, index: Arc<BlockIndex>) {
        let max_chunks = usize::try_from(self.delivery.limits.max_chunks).unwrap_or(usize::MAX);
        let mut state = self.delivery.lock_state();
        if let Some(position) = state.position(chunk_id) {
            if let Some(slot) = state.slots.get_mut(position) {
                slot.index = Some(index);
                state.touch(position);
            }
            return;
        }
        while state.slots.len() >= max_chunks {
            if !state.evict_oldest() {
                return;
            }
        }
        state.slots.push(CacheSlot {
            chunk_id,
            index: Some(index),
            decoded: None,
        });
    }

    /// Retains `decoded` for `chunk_id`, charging its bytes and evicting as needed.
    ///
    /// The byte count is adjusted by exactly what the slot gained and lost, so a
    /// slot that is replaced in place stays truthful instead of double counting.
    /// Admission already guaranteed that one chunk fits, so the eviction loop
    /// always terminates with room for the new slot.
    fn retain_decoded(&self, chunk_id: u32, decoded: Arc<SharedChunk>) {
        let limits = self.delivery.limits;
        let bytes = u64::try_from(decoded.len()).unwrap_or(u64::MAX);
        let max_chunks = usize::try_from(limits.max_chunks).unwrap_or(usize::MAX);
        let mut state = self.delivery.lock_state();
        if let Some(position) = state.position(chunk_id) {
            let previous = state
                .slots
                .get_mut(position)
                .and_then(|slot| slot.decoded.replace(Arc::clone(&decoded)));
            let previous_bytes = previous.map_or(0, |previous| {
                u64::try_from(previous.len()).unwrap_or(u64::MAX)
            });
            state.cached_bytes = state
                .cached_bytes
                .saturating_sub(previous_bytes)
                .saturating_add(bytes);
            state.touch(position);
            return;
        }
        while state.slots.len() >= max_chunks
            || state.cached_bytes.saturating_add(bytes) > limits.max_bytes
        {
            if !state.evict_oldest() {
                break;
            }
        }
        state.slots.push(CacheSlot {
            chunk_id,
            index: None,
            decoded: Some(decoded),
        });
        state.cached_bytes = state.cached_bytes.saturating_add(bytes);
    }

    /// Returns the one decoded buffer shared by every entry of `chunk`.
    ///
    /// A retained buffer is served directly. Otherwise this request either joins
    /// a decode already in flight for the same chunk, inheriting that decode's
    /// bytes or its error, or becomes the single leader that decodes and
    /// publishes. Every ceiling is checked in [`Self::admit`] before any state
    /// changes, so a refused request leaves the cache exactly as it was.
    fn decoded_chunk(
        &self,
        chunk: ChunkInfo,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<Arc<SharedChunk>, ContainerError> {
        match self.admit(chunk)? {
            CacheAdmission::Hit(decoded) => {
                DeliveryCounters::bump(&self.delivery.stats.chunk_cache_hits);
                Ok(decoded)
            }
            CacheAdmission::Waiter(inflight) => {
                let outcome = inflight.await_outcome();
                self.release_waiter();
                // A waiter is served by the decode that was already running, so
                // it counts as a cache hit exactly like a retained slot does.
                if outcome.is_ok() {
                    DeliveryCounters::bump(&self.delivery.stats.chunk_cache_hits);
                }
                outcome
            }
            CacheAdmission::Leader(inflight) => {
                self.lead_decode(chunk, block_decode_backend, inflight.as_ref())
            }
        }
    }

    /// Decodes one chunk as the leader and publishes the result to every waiter.
    ///
    /// The decode runs without holding the cache lock, so unrelated chunks keep
    /// flowing. The result is retained before the in-flight entry is retired:
    /// a request arriving in between finds the cached buffer instead of starting
    /// a second decode. `chunk_decodes` counts the attempt, so a failed decode
    /// still reports exactly one attempt for all of its waiters.
    fn lead_decode(
        &self,
        chunk: ChunkInfo,
        block_decode_backend: &dyn BlockDecodeBackend,
        inflight: &Inflight,
    ) -> Result<Arc<SharedChunk>, ContainerError> {
        DeliveryCounters::bump(&self.delivery.stats.chunk_decodes);
        let outcome = self.decode_chunk_unit(chunk, block_decode_backend);
        if let Ok(decoded) = &outcome {
            self.retain_decoded(chunk.id, Arc::clone(decoded));
        }
        self.delivery.lock_state().inflight.remove(&chunk.id);
        inflight.publish(outcome.clone());
        outcome
    }

    /// Decodes one complete chunk without touching cache bookkeeping.
    fn decode_chunk_unit(
        &self,
        chunk: ChunkInfo,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<Arc<SharedChunk>, ContainerError> {
        let decoded = match chunk.codec {
            Codec::BlockDeflate => {
                let index = self.block_index(chunk)?;
                let mut buffer = self.budget.buffer(chunk.raw_len)?;
                index.decode_range_with_backend(
                    self.source.as_ref(),
                    0,
                    &mut buffer[..],
                    &self.budget,
                    block_decode_backend,
                )?;
                buffer
            }
            _ => decode_chunk_source(
                self.source.as_ref(),
                chunk,
                self.metadata_bytes,
                &self.budget,
                block_decode_backend,
            )?,
        };
        if blake3::hash(&decoded).as_bytes() != &chunk.hash {
            return Err(ContainerError::HashMismatch);
        }
        Ok(Arc::new(SharedChunk::new(decoded)))
    }

    /// Admits one cache request against every ceiling, or refuses it untouched.
    fn admit(&self, chunk: ChunkInfo) -> Result<CacheAdmission, ContainerError> {
        let limits = self.delivery.limits;
        let mut state = self.delivery.lock_state();
        if let Some(decoded) = state.cached_decoded(chunk.id) {
            if let Some(position) = state.position(chunk.id) {
                state.touch(position);
            }
            return Ok(CacheAdmission::Hit(decoded));
        }
        let existing = state.inflight.get(&chunk.id).map(Arc::clone);
        if let Some(inflight) = existing {
            let requested = state.waiters.saturating_add(1);
            if requested > limits.max_waiters {
                return Err(ContainerError::ResourceLimit {
                    resource: "payload cache waiters",
                    requested: u64::from(requested),
                    limit: u64::from(limits.max_waiters),
                });
            }
            state.waiters = requested;
            return Ok(CacheAdmission::Waiter(inflight));
        }
        if limits.max_chunks == 0 {
            return Err(ContainerError::ResourceLimit {
                resource: "payload cache chunks",
                requested: 1,
                limit: 0,
            });
        }
        if chunk.raw_len > limits.max_bytes {
            return Err(ContainerError::ResourceLimit {
                resource: "payload cache bytes",
                requested: chunk.raw_len,
                limit: limits.max_bytes,
            });
        }
        if chunk.raw_len > limits.max_decode_bytes {
            return Err(ContainerError::ResourceLimit {
                resource: "payload decode bytes",
                requested: chunk.raw_len,
                limit: limits.max_decode_bytes,
            });
        }
        let inflight = Arc::new(Inflight::new());
        state.inflight.insert(chunk.id, Arc::clone(&inflight));
        Ok(CacheAdmission::Leader(inflight))
    }

    /// Releases one waiter slot after its decode finished.
    fn release_waiter(&self) {
        let mut state = self.delivery.lock_state();
        state.waiters = state.waiters.saturating_sub(1);
    }

    /// Returns validated chunk metadata by its canonical ordinal.
    #[must_use]
    pub fn chunk(&self, id: u32) -> Option<ChunkInfo> {
        let index = usize::try_from(id).ok()?;
        if index >= self.chunk_count {
            return None;
        }
        let start = self
            .table_offset
            .checked_add(index.checked_mul(CHUNK_TABLE_RECORD_SIZE)?)?;
        let record = self
            .source
            .mapped_bytes()
            .get(start..start.checked_add(CHUNK_TABLE_RECORD_SIZE)?)?;
        parse_chunk_record(record, id).ok()
    }

    /// Iterates GUIDs in canonical on-disk order without allocating.
    pub fn guids(&self) -> impl ExactSizeIterator<Item = StableGuid> + '_ {
        self.guid_iter()
    }

    pub(crate) fn guid_iter(&self) -> MmapGuidIter<'_> {
        MmapGuidIter {
            records: self.source.mapped_bytes()[self.directory_offset
                ..self.directory_offset + self.entry_count * CHUNK_RECORD_SIZE]
                .chunks_exact(CHUNK_RECORD_SIZE),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn source_clone(&self) -> Arc<MmapRangeSource> {
        Arc::clone(&self.source)
    }

    fn decode_entry_record(&self, record: &[u8]) -> Option<EntryInfo> {
        let guid = read_guid(record).ok()?;
        let chunk_id = read_u32(record, 16).ok()?;
        let chunk = self.chunk(chunk_id)?;
        Some(EntryInfo {
            guid,
            chunk_id,
            raw_offset: read_u64(record, 24).ok()?,
            offset: chunk.offset,
            stored_len: chunk.stored_len,
            raw_len: read_u64(record, 32).ok()?,
            codec: chunk.codec,
            hash: record[40..72].try_into().ok()?,
            alignment: read_u32(record, 72).ok()?,
        })
    }
}

fn parse_chunk_record(record: &[u8], id: u32) -> Result<ChunkInfo, ContainerError> {
    if record.len() != CHUNK_TABLE_RECORD_SIZE
        || record[25..28].iter().any(|byte| *byte != 0)
        || record[60..64].iter().any(|byte| *byte != 0)
    {
        return Err(ContainerError::InvalidDirectory);
    }
    Ok(ChunkInfo {
        id,
        offset: read_u64(record, 0)?,
        stored_len: read_u64(record, 8)?,
        raw_len: read_u64(record, 16)?,
        codec: Codec::decode(record[24])?,
        hash: record[28..60]
            .try_into()
            .map_err(|_| ContainerError::InvalidDirectory)?,
    })
}

/// Reports whether the validated base directory holds `guid`.
fn directory_contains(
    bytes: &[u8],
    directory_offset: usize,
    entry_count: usize,
    guid: StableGuid,
) -> bool {
    let Some(len) = entry_count.checked_mul(CHUNK_RECORD_SIZE) else {
        return false;
    };
    let Some(end) = directory_offset.checked_add(len) else {
        return false;
    };
    let Some(directory) = bytes.get(directory_offset..end) else {
        return false;
    };
    directory
        .chunks_exact(CHUNK_RECORD_SIZE)
        .any(|record| matches!(read_guid(record), Ok(current) if current == guid))
}

fn read_guid(record: &[u8]) -> Result<StableGuid, ContainerError> {
    let raw = record.get(..16).ok_or(ContainerError::InvalidDirectory)?;
    let bytes: [u8; 16] = raw
        .try_into()
        .map_err(|_| ContainerError::InvalidDirectory)?;
    Ok(StableGuid::from_u128(u128::from_le_bytes(bytes)))
}

fn checked_range(offset: u64, len: u64, total: usize) -> Result<Range<usize>, ContainerError> {
    let end = offset
        .checked_add(len)
        .ok_or(ContainerError::IntegerOverflow)?;
    let start = usize::try_from(offset).map_err(|_| ContainerError::IntegerOverflow)?;
    let end = usize::try_from(end).map_err(|_| ContainerError::IntegerOverflow)?;
    if end > total {
        return Err(ContainerError::Truncated);
    }
    Ok(start..end)
}

fn validate_zero(
    bytes: &[u8],
    start: u64,
    end: u64,
    error: ContainerError,
) -> Result<(), ContainerError> {
    if end < start {
        return Err(ContainerError::IntegerOverflow);
    }
    let range = checked_range(start, end - start, bytes.len())?;
    if bytes[range].iter().any(|byte| *byte != 0) {
        return Err(error);
    }
    Ok(())
}

fn allocation_failed(bytes: u64) -> ContainerError {
    ContainerError::AllocationFailed { bytes }
}

fn capacity_bytes(capacity: usize, element_size: usize) -> Result<u64, ContainerError> {
    let capacity = u64::try_from(capacity).map_err(|_| ContainerError::IntegerOverflow)?;
    let element_size = u64::try_from(element_size).map_err(|_| ContainerError::IntegerOverflow)?;
    capacity
        .checked_mul(element_size)
        .ok_or(ContainerError::IntegerOverflow)
}
