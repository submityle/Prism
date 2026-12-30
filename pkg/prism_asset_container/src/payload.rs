//! Borrowed or owned delivery of validated container entries.
//!
//! [`CellPayload`] is the seam that lets a provider hand a validated entry to a
//! decoder without materialising an intermediate copy. When the reader owns a
//! read-only mapping and the entry is stored raw and contiguous, the payload is
//! a window into that mapping. Every other case falls back to an exactly-sized
//! owned buffer, so callers never need a second code path.

#[cfg(feature = "mmap")]
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
#[cfg(feature = "mmap")]
use core::ops::Range;

#[cfg(feature = "mmap")]
use crate::MmapRangeSource;

/// One validated container entry delivered without an avoidable copy.
///
/// Both forms expose the identical bytes through [`CellPayload::as_bytes`], so
/// checksums, header parsing, and decoding operate on one borrowed slice. The
/// mapped form keeps the underlying mapping alive for as long as the payload
/// exists; the owned form is a fallback for memory- or range-backed readers and
/// for entries that live inside a compressed chunk.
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
}

impl CellPayload {
    /// Wraps bytes that are already owned by the caller.
    #[must_use]
    pub fn owned(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Returns the payload bytes without copying.
    ///
    /// A mapped payload borrows the container mapping; the slice stays valid
    /// for the lifetime of `self`.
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
        }
    }

    /// Returns the payload length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            #[cfg(feature = "mmap")]
            Self::Mapped { range, .. } => range.len(),
        }
    }

    /// Returns whether the payload carries no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns whether the payload borrows a mapping instead of owning bytes.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        match self {
            Self::Owned(_) => false,
            #[cfg(feature = "mmap")]
            Self::Mapped { .. } => true,
        }
    }
}

impl fmt::Debug for CellPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CellPayload")
            .field("kind", &if self.is_mapped() { "mapped" } else { "owned" })
            .field("len", &self.len())
            .finish()
    }
}

impl AsRef<[u8]> for CellPayload {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}
