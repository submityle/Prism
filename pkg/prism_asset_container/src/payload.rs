//! Borrowed or owned delivery of validated container entries.
//!
//! [`CellPayload`] is the seam that lets a provider hand a validated entry to a
//! decoder without materialising an intermediate copy. Three delivery forms
//! cover every way a validated container can hold bytes:
//!
//! - [`CellPayload::Mapped`] borrows a window of the immutable mapping. A raw
//!   chunk, and a raw block inside a `BlockDeflate` chunk, already store the
//!   entry's decoded bytes verbatim, so nothing is copied or decoded.
//! - [`CellPayload::Shared`] borrows a window of one decoded chunk that several
//!   entries share. The chunk is decoded once and each peer entry slices that
//!   buffer instead of re-decoding or copying its own cell.
//! - [`CellPayload::Owned`] is the honest fallback for memory- or range-backed
//!   readers, which have no mapping to borrow from.
//!
//! [`PayloadDeliveryStats`] counts which form served each delivery, so callers
//! and tests can prove that a zero-copy classification was chosen deliberately
//! rather than by accident.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use crate::budget::ReadBuffer;
#[cfg(feature = "mmap")]
use crate::MmapRangeSource;

/// One decoded chunk shared by every entry it contains.
///
/// A compressed chunk decodes to a single byte sequence, and each entry inside
/// it is a window of that sequence. Holding the decoded bytes behind an [`Arc`]
/// lets every peer entry borrow its own window: one decode and one in-flight
/// reservation serve the whole chunk instead of repeated cell-sized copies.
///
/// The buffer keeps its [`crate::ContainerReadBudget`] reservation for as long
/// as this value (or a payload borrowing it) is alive, so shared delivery is
/// never under-counted as free memory.
pub struct SharedChunk {
    bytes: ReadBuffer,
}

impl SharedChunk {
    /// Adopts an already decoded, budgeted chunk buffer.
    pub(crate) fn new(bytes: ReadBuffer) -> Self {
        Self { bytes }
    }

    /// Returns the complete decoded chunk.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the decoded chunk length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns whether the decoded chunk carries no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl fmt::Debug for SharedChunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedChunk")
            .field("len", &self.len())
            .finish()
    }
}

/// Which delivery form a [`CellPayload`] uses.
///
/// This is the classification evidence for zero-copy delivery: one
/// [`PayloadDeliveryStats`] counter increments for each form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PayloadKind {
    /// Exactly-sized owned bytes.
    Owned,
    /// A validated window into an immutable read-only mapping.
    #[cfg(feature = "mmap")]
    Mapped,
    /// A window of one decoded chunk shared with every peer entry.
    Shared,
}

/// Counters describing how a reader has served entries so far.
///
/// The counters are cumulative per reader (and shared by its clones):
///
/// - `mapped_windows` counts deliveries that borrowed the mapping directly,
///   including windows inside `BlockDeflate` chunks whose covering blocks store
///   raw bytes concatenated in mapping order.
/// - `shared_slices` counts deliveries served from one shared decoded chunk.
/// - `chunk_decodes` counts full-chunk decode attempts, and `chunk_cache_hits`
///   counts the peer deliveries served from a decode that already happened. A
///   chunk with `n` entries therefore reports one decode and `n - 1` cache hits
///   instead of `n` decodes. A decode that fails is still one attempt, which
///   every concurrent waiter inherits rather than repeating.
/// - `streamed_entries` counts entries handed to a block-granular streaming
///   consumer instead of being materialised as one payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PayloadDeliveryStats {
    /// Deliveries served as a window of the mapping.
    pub mapped_windows: u64,
    /// Deliveries served as a window of a shared decoded chunk.
    pub shared_slices: u64,
    /// Full-chunk decode attempts made while serving entries.
    pub chunk_decodes: u64,
    /// Deliveries served from an already decoded chunk.
    pub chunk_cache_hits: u64,
    /// Entries streamed block by block instead of being materialised.
    pub streamed_entries: u64,
}

/// Ceilings applied to one view's shared decoded-chunk cache.
///
/// The cache holds several decoded chunks at once in least-recently-used
/// order, so interleaved access to different chunks stays warm instead of
/// throwing the previous decode away. `max_chunks` and `max_bytes` are the two
/// capacity budgets; a chunk that does not fit evicts the least recently used
/// chunk first, which makes eviction a pure function of the access sequence.
///
/// `max_decode_bytes` and `max_waiters` are admission limits rather than
/// capacity. Because eviction is least-recently-used, letting an oversized or
/// over-subscribed request in would either discard useful slots or park an
/// unbounded crowd, so such a request is refused with
/// [`ContainerError::ResourceLimit`] and leaves the cache untouched: nothing is
/// evicted, nothing is partially installed. A zero budget likewise denies the
/// resource instead of silently caching nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadCacheLimits {
    /// Maximum chunks retained at once. Zero denies caching.
    pub max_chunks: u32,
    /// Maximum decoded bytes retained across all cached chunks.
    pub max_bytes: u64,
    /// Maximum decoded length of one chunk admitted for caching.
    pub max_decode_bytes: u64,
    /// Maximum requests waiting on one in-flight decode of the same chunk.
    pub max_waiters: u32,
}

impl Default for PayloadCacheLimits {
    fn default() -> Self {
        Self {
            max_chunks: 8,
            max_bytes: 512 * 1024 * 1024,
            // Matches the default decoded-unit ceiling, so every chunk the
            // default read budget admits is also cacheable.
            max_decode_bytes: 256 * 1024 * 1024,
            max_waiters: 64,
        }
    }
}

impl PayloadCacheLimits {
    /// Creates explicit cache ceilings.
    #[must_use]
    pub const fn new(
        max_chunks: u32,
        max_bytes: u64,
        max_decode_bytes: u64,
        max_waiters: u32,
    ) -> Self {
        Self {
            max_chunks,
            max_bytes,
            max_decode_bytes,
            max_waiters,
        }
    }
}

/// Snapshot of one view's shared decoded-chunk cache.
///
/// The snapshot is taken under the cache lock, so it never reports a
/// half-installed slot or a byte count that disagrees with the retained slots.
/// Running the same access sequence over a fresh view reproduces every field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PayloadCacheStats {
    /// Chunks retained right now, decoded or index-only.
    pub cached_chunks: u32,
    /// Decoded bytes retained right now.
    pub cached_bytes: u64,
    /// Chunks evicted since the view was created.
    pub evictions: u64,
    /// Requests waiting on an in-flight decode right now.
    pub waiters: u32,
    /// Retained chunk ordinals, least recently used first.
    pub cached_chunk_ids: Vec<u32>,
}

/// One validated container entry delivered without an avoidable copy.
///
/// All forms expose identical bytes through [`CellPayload::as_bytes`], so
/// checksums, header parsing, and decoding operate on one borrowed slice. The
/// mapped and shared forms keep the underlying bytes alive for as long as the
/// payload exists.
///
/// The shared form is served by a bounded multi-slot cache: several decoded
/// chunks are retained at once, and concurrent requests for the same chunk
/// join one decode instead of each performing their own.
pub enum CellPayload {
    /// Exactly-sized owned bytes.
    Owned(Vec<u8>),
    /// A validated window into an immutable read-only mapping.
    #[cfg(feature = "mmap")]
    Mapped {
        /// Mapping that keeps the window alive for this payload's lifetime.
        source: Arc<MmapRangeSource>,
        /// Validated absolute byte range inside the mapping.
        range: Range<usize>,
    },
    /// A validated window of one decoded chunk shared by every peer entry.
    Shared {
        /// Decoded chunk that keeps the window alive for this payload's lifetime.
        chunk: Arc<SharedChunk>,
        /// Validated byte range inside the decoded chunk.
        range: Range<usize>,
    },
}

impl CellPayload {
    /// Wraps bytes that are already owned by the caller.
    #[must_use]
    pub fn owned(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Wraps a window of one decoded, shared chunk.
    pub(crate) fn shared(chunk: Arc<SharedChunk>, range: Range<usize>) -> Self {
        Self::Shared { chunk, range }
    }

    /// Returns the payload bytes without copying.
    ///
    /// A mapped payload borrows the container mapping and a shared payload
    /// borrows its decoded chunk; both slices stay valid for the lifetime of
    /// `self`.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            // Ranges are validated when the payload is built. Defending here
            // keeps this accessor infallible and panic-free even if a caller
            // constructs the variant directly.
            #[cfg(feature = "mmap")]
            Self::Mapped { source, range } => match source.mapped_bytes().get(range.clone()) {
                Some(bytes) => bytes,
                None => &[],
            },
            Self::Shared { chunk, range } => match chunk.bytes().get(range.clone()) {
                Some(bytes) => bytes,
                None => &[],
            },
        }
    }

    /// Returns the payload length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            #[cfg(feature = "mmap")]
            Self::Mapped { range, .. } => range.len(),
            Self::Shared { range, .. } => range.len(),
        }
    }

    /// Returns whether the payload carries no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns whether the payload borrows a mapping instead of owning bytes.
    ///
    /// Shared decoded chunks live outside the mapping, so they report `false`
    /// here even though they avoid the per-entry copy; use [`Self::kind`] to
    /// distinguish those two borrowed forms.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        match self {
            Self::Owned(_) | Self::Shared { .. } => false,
            #[cfg(feature = "mmap")]
            Self::Mapped { .. } => true,
        }
    }

    /// Returns which delivery form this payload uses.
    #[must_use]
    pub fn kind(&self) -> PayloadKind {
        match self {
            Self::Owned(_) => PayloadKind::Owned,
            #[cfg(feature = "mmap")]
            Self::Mapped { .. } => PayloadKind::Mapped,
            Self::Shared { .. } => PayloadKind::Shared,
        }
    }
}

impl fmt::Debug for CellPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind() {
            PayloadKind::Owned => "owned",
            #[cfg(feature = "mmap")]
            PayloadKind::Mapped => "mapped",
            PayloadKind::Shared => "shared",
        };
        f.debug_struct("CellPayload")
            .field("kind", &kind)
            .field("len", &self.len())
            .finish()
    }
}

impl AsRef<[u8]> for CellPayload {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}
