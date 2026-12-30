//! Entry-level streaming inflate with a bounded window cache.
//!
//! A compressed chunk decodes to one byte sequence, and an entry is a window of
//! it. Decoding the whole chunk to serve one small entry is honest but wasteful:
//! the bytes after the entry are inflated only to be discarded, and a chunk of
//! many entries pays that cost once per entry through the shared-chunk path.
//!
//! [`StreamingDecoder`] instead inflates exactly the prefix of the chunk that the
//! requested window ends at, keeps the window's bytes, and throws away the prefix
//! through a fixed scratch sink. The win is measurable and reported: an entry
//! that starts at offset `o` with length `n` inside a chunk of length `r` inflates
//! `o + n` bytes instead of `r`, and [`IncrementalReport::decoded_bytes`] states
//! exactly that number.
//!
//! Two codecs need different mechanics but the same contract:
//!
//! - `Deflate` covers a whole chunk with one stream, which is sequential: there
//!   is no way to start at `o`. [`inflate_window`] therefore runs one
//!   [`Decompress`] from the chunk start, feeds it stored bytes from the source
//!   in a sliding buffer as they are needed, discards the prefix before the
//!   window, and stops as soon as the window end is reached — never inflating the
//!   chunk tail.
//! - `BlockDeflate` stores an index of independently decodable blocks, so the
//!   window only needs the blocks that cover it
//!   ([`BlockIndex::decode_range_with_backend_report`]). A backend that can only
//!   decode a whole payload at once cannot serve a window at all; such a chunk is
//!   classified as [`StreamSupport::NotStreamable`] and counted, never silently
//!   decoded in full.
//!
//! Windows are cached in least-recently-used order and charged against the same
//! ceilings the decoded-chunk cache uses, so repeated requests for one window cost
//! one decode. Concurrent requests for one window join the decode in flight: the
//! waiter cap in [`crate::StreamDecodeLimits`] bounds that crowd, and a request
//! over the cap is refused with [`ContainerError::ResourceLimit`] instead of
//! parking forever.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use flate2::{Decompress, FlushDecompress, Status};

use crate::backpressure::{DecodeGate, StreamDecodeLimits, StreamPressureStats};
use crate::block::{BlockDecodeBackend, BlockIndex};
use crate::budget::{zeroed, ContainerReadBudget, ReadBuffer};
use crate::format::{ChunkInfo, Codec, ContainerError};
use crate::payload::{CellPayload, PayloadCacheLimits, SharedChunk};
use crate::range_source::RangeSource;
use crate::reader::read_from_source;

/// Stored (compressed) bytes read from the source per refill.
///
/// Small enough that a window ending early never reads far past what it needs,
/// large enough that a whole-chunk inflate does not pay one syscall per 4 KiB.
const STORED_WINDOW_BYTES: usize = 64 * 1024;

/// Fixed sink for inflated bytes that fall before the requested window.
const INFLATE_SINK_BYTES: usize = 64 * 1024;

/// Which delivery path served one incremental request.
///
/// The path is evidence, not policy: callers assert on it to prove that a raw or
/// identity-block entry was borrowed, or that an entry really was inflated on
/// demand rather than as a whole chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncrementalPath {
    /// A patch payload that was already materialised, so nothing was decoded.
    Inline,
    /// A window of the immutable mapping, with no decode at all.
    Mapped,
    /// A window inflated on demand, bounded by the requested entry.
    Windowed,
}

/// What one incremental delivery cost, in decoded and delivered bytes.
///
/// `decoded_bytes` is the work the engine did, not the work the bytes are worth:
/// for a windowed `Deflate` entry it is the number of bytes the inflater had to
/// produce to reach the end of the entry, which is smaller than
/// `chunk_raw_bytes` whenever the entry is not the last one in its chunk. A
/// request served from a cached or already in-flight window reports zero, because
/// it decoded nothing itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncrementalReport {
    /// The path that delivered the payload.
    pub path: IncrementalPath,
    /// Bytes decoded to serve this request.
    pub decoded_bytes: u64,
    /// Bytes handed to the caller.
    pub delivered_bytes: u64,
    /// Decoded length of the whole chunk, the cost of the previous behaviour.
    pub chunk_raw_bytes: u64,
    /// Blocks decoded to serve this request; zero outside `BlockDeflate`.
    pub blocks: u64,
}

/// The outcome of one incremental delivery request.
///
/// A delivered payload is byte-for-byte what the whole-chunk path delivers; a
/// `NotStreamable` outcome is not an error, it is an explicit statement that this
/// codec and backend combination cannot be decoded incrementally, so nothing was
/// decoded and nothing was delivered. The view counts every such classification,
/// which is what makes "no silent whole-chunk decode" assertable.
pub enum IncrementalDelivery {
    /// The entry was delivered, with the cost of delivering it.
    Delivered {
        /// The validated payload.
        payload: CellPayload,
        /// What the delivery decoded.
        report: IncrementalReport,
    },
    /// The entry cannot be decoded incrementally, so it was not decoded at all.
    NotStreamable {
        /// The codec that has no incremental decode for this request.
        codec: Codec,
    },
}

impl core::fmt::Debug for IncrementalDelivery {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Delivered { payload, report } => f
                .debug_struct("Delivered")
                .field("kind", &payload.kind())
                .field("len", &payload.len())
                .field("report", report)
                .finish(),
            Self::NotStreamable { codec } => f
                .debug_struct("NotStreamable")
                .field("codec", codec)
                .finish(),
        }
    }
}

/// Whether one codec can be decoded incrementally for one backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamSupport {
    /// The entry's window can be decoded on its own, without its chunk tail.
    Incremental,
    /// The combination has no incremental decode; the request must be refused
    /// explicitly instead of decoding the whole payload.
    NotStreamable {
        /// The codec that cannot be streamed with this backend.
        codec: Codec,
    },
}

/// Classifies how one codec and backend can serve an entry window.
///
/// `Raw` is always incremental because the bytes are stored verbatim. `Deflate`
/// is always incremental because a stream can be read forward to an offset.
/// `BlockDeflate` depends on the backend: a per-block decoder can decode the
/// blocks covering the window, while a backend that insists on a whole payload
/// cannot, and answering `NotStreamable` keeps that refusal visible instead of
/// hiding a whole-chunk decode behind the streaming API.
#[must_use]
pub fn classify_stream_codec(
    codec: Codec,
    block_decode_backend: &dyn BlockDecodeBackend,
) -> StreamSupport {
    match codec {
        Codec::Raw | Codec::Deflate => StreamSupport::Incremental,
        Codec::BlockDeflate => {
            if block_decode_backend.supports_incremental_windows() {
                StreamSupport::Incremental
            } else {
                StreamSupport::NotStreamable { codec }
            }
        }
    }
}

/// Streaming decode occupancy, window-cache occupancy, and classification counts.
///
/// `pressure` is the backpressure signal: it is consistent with concurrent
/// decodes at the moment of the call and is cheap enough to poll between
/// requests. The remaining fields explain where the decode work went, which is
/// what a caller needs to decide whether streaming paid off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamDecodeStats {
    /// The ceilings this view enforces.
    pub limits: StreamDecodeLimits,
    /// Live concurrency, waiting, and refusal counters.
    pub pressure: StreamPressureStats,
    /// Window decode attempts, including attempts that failed.
    pub window_decodes: u64,
    /// Requests served from a retained or already in-flight window.
    pub window_cache_hits: u64,
    /// Requests classified as unable to decode incrementally.
    pub not_streamable: u64,
    /// Cumulative bytes window decodes produced.
    pub decoded_bytes: u64,
    /// Windows retained in the window cache.
    pub cached_windows: u32,
    /// Bytes retained across all cached windows.
    pub cached_bytes: u64,
    /// Windows evicted by the capacity ceilings.
    pub evictions: u64,
    /// Requests currently waiting on an in-flight window decode.
    pub waiters: u32,
}

/// One decoded entry window, plus the work that produced it.
pub(crate) struct WindowDelivery {
    pub(crate) bytes: Arc<SharedChunk>,
    pub(crate) decoded_bytes: u64,
    pub(crate) blocks: u64,
}

/// Key of one entry window inside one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct WindowKey {
    chunk_id: u32,
    start: u64,
    end: u64,
}

/// One retained window of inflated bytes.
struct WindowSlot {
    key: WindowKey,
    bytes: Arc<SharedChunk>,
}

/// Slots, byte accounting, and in-flight window decodes.
///
/// Every field is updated under one mutex together with the slot list it
/// describes, so a snapshot can never report a byte count that disagrees with the
/// windows it accounts for.
#[derive(Default)]
struct WindowCacheState {
    slots: Vec<WindowSlot>,
    inflight: BTreeMap<WindowKey, Arc<WindowInflight>>,
    cached_bytes: u64,
    evictions: u64,
    waiters: u32,
}

impl WindowCacheState {
    /// Finds the slot holding `key`.
    fn position(&self, key: WindowKey) -> Option<usize> {
        self.slots.iter().position(|slot| slot.key == key)
    }

    /// Marks the slot at `position` as most recently used.
    fn touch(&mut self, position: usize) {
        if position + 1 >= self.slots.len() {
            return;
        }
        let slot = self.slots.remove(position);
        self.slots.push(slot);
    }

    /// Drops the least recently used window, reporting whether one was dropped.
    fn evict_oldest(&mut self) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let slot = self.slots.remove(0);
        let bytes = u64::try_from(slot.bytes.len()).unwrap_or(u64::MAX);
        self.cached_bytes = self.cached_bytes.saturating_sub(bytes);
        self.evictions = self.evictions.saturating_add(1);
        true
    }
}

/// One window decode in flight, with the outcome its waiters inherit.
struct WindowInflight {
    outcome: Mutex<WindowInflightState>,
    published: Condvar,
}

/// State of a [`WindowInflight`] decode.
enum WindowInflightState {
    Decoding,
    Ready(Result<Arc<SharedChunk>, ContainerError>),
}

impl WindowInflight {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(WindowInflightState::Decoding),
            published: Condvar::new(),
        }
    }

    /// Recovers the outcome lock instead of panicking on poison.
    fn lock_outcome(&self) -> MutexGuard<'_, WindowInflightState> {
        match self.outcome.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Publishes the decode outcome and wakes every waiter.
    fn publish(&self, outcome: Result<Arc<SharedChunk>, ContainerError>) {
        *self.lock_outcome() = WindowInflightState::Ready(outcome);
        self.published.notify_all();
    }

    /// Blocks until the decode publishes, returning its outcome.
    fn await_outcome(&self) -> Result<Arc<SharedChunk>, ContainerError> {
        let mut state = self.lock_outcome();
        loop {
            match &*state {
                WindowInflightState::Ready(outcome) => return outcome.clone(),
                WindowInflightState::Decoding => {
                    state = match self.published.wait(state) {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
        }
    }
}

/// How one window request is served.
enum WindowAdmission {
    Hit(Arc<SharedChunk>),
    Waiter(Arc<WindowInflight>),
    Leader(Arc<WindowInflight>),
}

/// Cumulative counters of the window path.
#[derive(Default)]
struct WindowCounters {
    window_decodes: AtomicU64,
    window_cache_hits: AtomicU64,
    not_streamable: AtomicU64,
    decoded_bytes: AtomicU64,
}

/// The window cache, its admission gate, and the decode counters of one view.
pub(crate) struct StreamingDecoder {
    cache_limits: PayloadCacheLimits,
    gate: DecodeGate,
    state: Mutex<WindowCacheState>,
    counters: WindowCounters,
}

impl StreamingDecoder {
    /// Creates a decoder bounded by `limits` and caching against `cache_limits`.
    ///
    /// The window cache deliberately reuses the decoded-chunk cache's capacity
    /// fields: both hold decoded bytes for the same view, so one byte ceiling
    /// describes both instead of two budgets that can disagree.
    pub(crate) fn new(limits: StreamDecodeLimits, cache_limits: PayloadCacheLimits) -> Self {
        Self {
            cache_limits,
            gate: DecodeGate::new(limits),
            state: Mutex::new(WindowCacheState::default()),
            counters: WindowCounters::default(),
        }
    }

    /// Returns the ceilings this decoder enforces.
    pub(crate) const fn limits(&self) -> StreamDecodeLimits {
        self.gate.limits()
    }

    /// Returns a consistent snapshot of occupancy, counters, and cache state.
    pub(crate) fn snapshot(&self) -> StreamDecodeStats {
        let state = self.lock_state();
        StreamDecodeStats {
            limits: self.gate.limits(),
            pressure: self.gate.snapshot(),
            window_decodes: self.counters.window_decodes.load(Ordering::Relaxed),
            window_cache_hits: self.counters.window_cache_hits.load(Ordering::Relaxed),
            not_streamable: self.counters.not_streamable.load(Ordering::Relaxed),
            decoded_bytes: self.counters.decoded_bytes.load(Ordering::Relaxed),
            cached_windows: u32::try_from(state.slots.len()).unwrap_or(u32::MAX),
            cached_bytes: state.cached_bytes,
            evictions: state.evictions,
            waiters: state.waiters,
        }
    }

    /// Drops every retained window and its byte accounting.
    pub(crate) fn clear(&self) {
        let mut state = self.lock_state();
        state.slots.clear();
        state.cached_bytes = 0;
    }

    /// Counts one classification that could not decode incrementally.
    pub(crate) fn count_not_streamable(&self) {
        self.counters.not_streamable.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns the decoded bytes of one entry window, decoding at most that far.
    ///
    /// The returned buffer holds exactly `requested.len()` bytes. A retained
    /// window is served directly, a concurrent request joins the decode already
    /// running for the same window, and otherwise this request decodes the window
    /// as the leader and publishes the result to every waiter.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::InvalidRange`] for a window outside the chunk,
    /// whatever the codec, backend, or budget reports for a refused decode, and
    /// [`ContainerError::ResourceLimit`] when a streaming ceiling is exceeded.
    pub(crate) fn window(
        &self,
        source: &dyn RangeSource,
        chunk: &ChunkInfo,
        index: Option<&BlockIndex>,
        requested: Range<u64>,
        budget: &ContainerReadBudget,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<WindowDelivery, ContainerError> {
        if requested.start > requested.end || requested.end > chunk.raw_len {
            return Err(ContainerError::InvalidRange);
        }
        let key = WindowKey {
            chunk_id: chunk.id,
            start: requested.start,
            end: requested.end,
        };
        match self.admit(key)? {
            WindowAdmission::Hit(bytes) => {
                self.counters
                    .window_cache_hits
                    .fetch_add(1, Ordering::Relaxed);
                Ok(WindowDelivery {
                    bytes,
                    decoded_bytes: 0,
                    blocks: 0,
                })
            }
            WindowAdmission::Waiter(inflight) => {
                let slot = self.gate.try_wait()?;
                self.note_waiter(true);
                let outcome = inflight.await_outcome();
                self.note_waiter(false);
                drop(slot);
                if outcome.is_ok() {
                    self.counters
                        .window_cache_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                Ok(WindowDelivery {
                    bytes: outcome?,
                    decoded_bytes: 0,
                    blocks: 0,
                })
            }
            WindowAdmission::Leader(inflight) => self.lead(
                source,
                chunk,
                index,
                key,
                budget,
                block_decode_backend,
                &inflight,
            ),
        }
    }

    /// Decodes one window as the leader and publishes the result to its waiters.
    ///
    /// The in-flight entry is registered before the decode starts, so a request
    /// arriving during the decode joins instead of starting a second one, and it
    /// is retired only after the result is retained: a request arriving in between
    /// finds the cache instead of re-decoding.
    fn lead(
        &self,
        source: &dyn RangeSource,
        chunk: &ChunkInfo,
        index: Option<&BlockIndex>,
        key: WindowKey,
        budget: &ContainerReadBudget,
        block_decode_backend: &dyn BlockDecodeBackend,
        inflight: &WindowInflight,
    ) -> Result<WindowDelivery, ContainerError> {
        self.counters.window_decodes.fetch_add(1, Ordering::Relaxed);
        let outcome = self.decode(source, chunk, index, key, budget, block_decode_backend);
        if let Ok(delivery) = &outcome {
            self.retain(key, Arc::clone(&delivery.bytes));
        }
        self.lock_state().inflight.remove(&key);
        match &outcome {
            Ok(delivery) => inflight.publish(Ok(Arc::clone(&delivery.bytes))),
            Err(error) => inflight.publish(Err(error.clone())),
        }
        outcome
    }

    /// Decodes one window without touching cache bookkeeping.
    fn decode(
        &self,
        source: &dyn RangeSource,
        chunk: &ChunkInfo,
        index: Option<&BlockIndex>,
        key: WindowKey,
        budget: &ContainerReadBudget,
        block_decode_backend: &dyn BlockDecodeBackend,
    ) -> Result<WindowDelivery, ContainerError> {
        let want = key.end.saturating_sub(key.start);
        let permit = self.gate.try_authorize(want)?;
        let decoded = match chunk.codec {
            Codec::Deflate => inflate_window(
                source,
                chunk.offset,
                chunk.stored_len,
                key.start..key.end,
                budget,
            )?,
            Codec::BlockDeflate => {
                let index = index.ok_or(ContainerError::InvalidDirectory)?;
                let mut bytes = budget.buffer(want)?;
                let summary = index.decode_range_with_backend_report(
                    source,
                    key.start,
                    &mut bytes[..],
                    budget,
                    block_decode_backend,
                )?;
                DecodedWindow {
                    bytes,
                    produced: summary.uncompressed_bytes,
                    blocks: summary.blocks,
                }
            }
            Codec::Raw => return Err(ContainerError::InvalidDirectory),
        };
        drop(permit);
        self.counters
            .decoded_bytes
            .fetch_add(decoded.produced, Ordering::Relaxed);
        Ok(WindowDelivery {
            bytes: Arc::new(SharedChunk::new(decoded.bytes)),
            decoded_bytes: decoded.produced,
            blocks: decoded.blocks,
        })
    }

    /// Admits one request as a hit, a waiter, or the leader, or refuses it.
    fn admit(&self, key: WindowKey) -> Result<WindowAdmission, ContainerError> {
        let mut state = self.lock_state();
        if let Some(position) = state.position(key) {
            let bytes = Arc::clone(&state.slots[position].bytes);
            state.touch(position);
            return Ok(WindowAdmission::Hit(bytes));
        }
        if let Some(inflight) = state.inflight.get(&key).map(Arc::clone) {
            return Ok(WindowAdmission::Waiter(inflight));
        }
        let inflight = Arc::new(WindowInflight::new());
        state.inflight.insert(key, Arc::clone(&inflight));
        Ok(WindowAdmission::Leader(inflight))
    }

    /// Retains one decoded window, evicting least recently used windows first.
    ///
    /// A zero slot ceiling disables caching but never delivery: the payload is
    /// still served, and the next request simply decodes again. Capacity is a
    /// performance knob, not an admission ceiling, so it must not fail a request.
    fn retain(&self, key: WindowKey, bytes: Arc<SharedChunk>) {
        let max_chunks = usize::try_from(self.cache_limits.max_chunks).unwrap_or(usize::MAX);
        if max_chunks == 0 {
            return;
        }
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let mut state = self.lock_state();
        if let Some(position) = state.position(key) {
            let previous = state.slots.get_mut(position).map(|slot| {
                let previous = u64::try_from(slot.bytes.len()).unwrap_or(u64::MAX);
                slot.bytes = Arc::clone(&bytes);
                previous
            });
            let previous = previous.unwrap_or(0);
            state.cached_bytes = state
                .cached_bytes
                .saturating_sub(previous)
                .saturating_add(len);
            state.touch(position);
            return;
        }
        while state.slots.len() >= max_chunks
            || state.cached_bytes.saturating_add(len) > self.cache_limits.max_bytes
        {
            if !state.evict_oldest() {
                break;
            }
        }
        state.slots.push(WindowSlot { key, bytes });
        state.cached_bytes = state.cached_bytes.saturating_add(len);
    }

    /// Records or clears one joined waiter.
    fn note_waiter(&self, joined: bool) {
        let mut state = self.lock_state();
        state.waiters = if joined {
            state.waiters.saturating_add(1)
        } else {
            state.waiters.saturating_sub(1)
        };
    }

    /// Recovers the cache lock instead of panicking on poison.
    fn lock_state(&self) -> MutexGuard<'_, WindowCacheState> {
        match self.state.lock() {
            Ok(guard) => guard,
            // The state only holds owned, validated buffers and counters, so a
            // panic elsewhere cannot corrupt it and recovering is panic-free.
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// One window's decoded bytes and the work that produced them.
struct DecodedWindow {
    bytes: ReadBuffer,
    produced: u64,
    blocks: u64,
}

/// Inflates exactly `window` of one `Deflate` chunk, reading stored bytes on demand.
///
/// The stream is sequential, so reaching `window.start` requires inflating the
/// prefix; those bytes go to a fixed sink and are discarded. Bytes inside the
/// window land in a buffer sized exactly to the window, and the loop stops as soon
/// as `window.end` is produced, so the chunk tail is never inflated.
///
/// # Errors
///
/// Returns [`ContainerError::InvalidRange`] for a window outside the chunk,
/// [`ContainerError::Truncated`] when the source is shorter than the chunk
/// declares, and [`ContainerError::CompressionFailed`] when the stream ends or
/// stalls before the window is complete.
fn inflate_window(
    source: &dyn RangeSource,
    chunk_offset: u64,
    stored_len: u64,
    window: Range<u64>,
    budget: &ContainerReadBudget,
) -> Result<DecodedWindow, ContainerError> {
    let want = window
        .end
        .checked_sub(window.start)
        .ok_or(ContainerError::InvalidRange)?;
    let mut out = budget.buffer(want)?;
    let mut stored = zeroed(stored_len.min(STORED_WINDOW_BYTES as u64))?;
    if stored.is_empty() {
        return Err(ContainerError::CompressionFailed);
    }
    let mut sink = zeroed(INFLATE_SINK_BYTES as u64)?;
    let mut decompressor = Decompress::new(false);
    let mut produced = 0_u64;
    let mut filled = 0_usize;
    let mut read = 0_u64;
    let mut position = 0_usize;
    let mut valid = 0_usize;
    while produced < window.end {
        if position == valid {
            let remaining = stored_len.saturating_sub(read);
            if remaining == 0 {
                // The stored stream ended before the window did.
                return Err(ContainerError::CompressionFailed);
            }
            let take = usize::try_from(remaining.min(stored.len() as u64))
                .map_err(|_| ContainerError::IntegerOverflow)?;
            let offset = chunk_offset
                .checked_add(read)
                .ok_or(ContainerError::IntegerOverflow)?;
            read_from_source(source, offset, &mut stored[..take])?;
            read = read.saturating_add(take as u64);
            position = 0;
            valid = take;
        }
        let direct = produced >= window.start;
        let target: &mut [u8] = if direct {
            &mut out[filled..]
        } else {
            &mut sink[..]
        };
        if target.is_empty() {
            break;
        }
        let before_in = decompressor.total_in();
        let before_out = decompressor.total_out();
        let status = decompressor
            .decompress(&stored[position..valid], target, FlushDecompress::None)
            .map_err(|_| ContainerError::CompressionFailed)?;
        let consumed = usize::try_from(decompressor.total_in().saturating_sub(before_in))
            .map_err(|_| ContainerError::IntegerOverflow)?;
        let written = usize::try_from(decompressor.total_out().saturating_sub(before_out))
            .map_err(|_| ContainerError::IntegerOverflow)?;
        position = position.saturating_add(consumed);
        let start = produced;
        let end = produced.saturating_add(written as u64);
        if direct {
            filled = filled.saturating_add(written);
        } else {
            let copy_start = start.max(window.start);
            let copy_end = end.min(window.end);
            if copy_end > copy_start {
                let from = usize::try_from(copy_start.saturating_sub(start))
                    .map_err(|_| ContainerError::IntegerOverflow)?;
                let len = usize::try_from(copy_end.saturating_sub(copy_start))
                    .map_err(|_| ContainerError::IntegerOverflow)?;
                out[filled..filled.saturating_add(len)]
                    .copy_from_slice(&sink[from..from.saturating_add(len)]);
                filled = filled.saturating_add(len);
            }
        }
        produced = end;
        if consumed == 0 && written == 0 && status == Status::StreamEnd {
            // The stream is complete but the window is not.
            return Err(ContainerError::CompressionFailed);
        }
    }
    if filled != out.len() {
        return Err(ContainerError::CompressionFailed);
    }
    Ok(DecodedWindow {
        bytes: out,
        produced,
        blocks: 0,
    })
}
