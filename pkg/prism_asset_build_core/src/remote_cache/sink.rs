//! Where accepted bytes go after the client has verified them.
//!
//! A sink is the only place a fetch produces a side effect, and it re-checks
//! the content hash itself: the client's check and the sink's check are
//! deliberately redundant, so a future refactor of the client cannot turn the
//! sink into a "trust the caller" hole. The in-memory sink is the twin used by
//! tests; [`CasSink`] writes into the existing content-addressed store.

use crate::cas::{CasError, ContentAddressedStore};
use crate::remote_cache::frame::ArtifactListing;
use crate::types::{ArtifactKey, ContentHash};
use alloc::collections::BTreeMap;

/// Why a sink refused bytes it was handed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SinkError {
    /// The recalculated digest or length contradicts the advertised listing.
    DigestMismatch {
        /// Listing the caller claimed.
        expected: ContentHash,
        /// Digest actually computed over the bytes.
        actual: ContentHash,
    },
    /// The sink already holds different bytes for this key.
    Conflict {
        /// Key whose entry would have been overwritten.
        key: ArtifactKey,
    },
    /// The backing store refused the write for a reason the caller cannot act
    /// on; the static string keeps the sink layer free of I/O error types.
    Rejected(&'static str),
}

impl std::fmt::Display for SinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "sink received bytes hashing to {} but the listing claims {}",
                actual.to_hex(),
                expected.to_hex()
            ),
            Self::Conflict { key } => {
                write!(
                    f,
                    "sink already holds different bytes for key {}",
                    key.to_hex()
                )
            }
            Self::Rejected(why) => write!(f, "sink rejected the write: {why}"),
        }
    }
}

impl std::error::Error for SinkError {}

/// What a sink did with accepted bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SinkOutcome {
    /// The bytes were newly stored.
    Stored,
    /// Identical bytes were already present; nothing changed.
    AlreadyPresent,
}

/// Destination for verified artifact bytes.
pub trait ArtifactSink {
    /// Stores `bytes` for `key`, which claim to satisfy `listing`.
    ///
    /// Implementations must recompute the digest over `bytes` and refuse on any
    /// disagreement with `listing`; a sink that trusts its caller breaks the
    /// integrity guarantee of the whole cache.
    fn put_verified(
        &mut self,
        key: ArtifactKey,
        listing: ArtifactListing,
        bytes: &[u8],
    ) -> Result<SinkOutcome, SinkError>;
}

/// Checks that `bytes` really satisfy `listing`.
fn verify_listing(listing: ArtifactListing, bytes: &[u8]) -> Result<(), SinkError> {
    let actual = ContentHash::digest(bytes);
    if actual != listing.content_hash || bytes.len() as u64 != listing.byte_len {
        return Err(SinkError::DigestMismatch {
            expected: listing.content_hash,
            actual,
        });
    }
    Ok(())
}

/// In-memory sink twin: an ordered map of key to (listing, bytes).
///
/// Ordering by key makes the sink's observable state a function of its contents
/// alone, which is what the "rejected request changed nothing" assertions
/// compare.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MemoryArtifactSink {
    entries: BTreeMap<ArtifactKey, StoredEntry>,
}

/// One stored artifact plus the listing it was accepted under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredEntry {
    /// Listing the bytes satisfy.
    pub listing: ArtifactListing,
    /// Stored bytes.
    pub bytes: Vec<u8>,
}

impl MemoryArtifactSink {
    /// An empty sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stored bytes for `key`, if any.
    #[must_use]
    pub fn get(&self, key: ArtifactKey) -> Option<&StoredEntry> {
        self.entries.get(&key)
    }

    /// Number of stored artifacts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has been stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Canonical byte image of the sink, ascending by key.
    ///
    /// Two snapshots are equal exactly when both sinks hold the same artifacts
    /// with the same bytes, so a test can assert "no partial write" without
    /// reading private fields.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (key, entry) in &self.entries {
            out.extend_from_slice(&key.0);
            out.extend_from_slice(&entry.listing.content_hash.0);
            out.extend_from_slice(&entry.listing.byte_len.to_le_bytes());
            out.extend_from_slice(&entry.bytes);
        }
        out
    }
}

impl ArtifactSink for MemoryArtifactSink {
    fn put_verified(
        &mut self,
        key: ArtifactKey,
        listing: ArtifactListing,
        bytes: &[u8],
    ) -> Result<SinkOutcome, SinkError> {
        verify_listing(listing, bytes)?;
        if let Some(existing) = self.entries.get(&key) {
            if existing.listing == listing {
                return Ok(SinkOutcome::AlreadyPresent);
            }
            return Err(SinkError::Conflict { key });
        }
        self.entries.insert(
            key,
            StoredEntry {
                listing,
                bytes: bytes.to_vec(),
            },
        );
        Ok(SinkOutcome::Stored)
    }
}

/// Sink that writes verified bytes into a [`ContentAddressedStore`].
///
/// The CAS already de-duplicates by digest, so this sink reports
/// [`SinkOutcome::Stored`] for both new and existing blobs; the fetch report's
/// `already_present` counter is a property of the local sink, not of the remote
/// peer.
pub struct CasSink<'a> {
    store: &'a ContentAddressedStore,
}

impl<'a> CasSink<'a> {
    /// Wraps a store as a sink.
    #[must_use]
    pub fn new(store: &'a ContentAddressedStore) -> Self {
        Self { store }
    }
}

impl ArtifactSink for CasSink<'_> {
    fn put_verified(
        &mut self,
        _key: ArtifactKey,
        listing: ArtifactListing,
        bytes: &[u8],
    ) -> Result<SinkOutcome, SinkError> {
        verify_listing(listing, bytes)?;
        match self.store.put(bytes) {
            Ok(stored) if stored == listing.content_hash => Ok(SinkOutcome::Stored),
            Ok(stored) => Err(SinkError::DigestMismatch {
                expected: listing.content_hash,
                actual: stored,
            }),
            Err(CasError::Corrupt { .. }) => Err(SinkError::Rejected("CAS reported corruption")),
            Err(CasError::Io(_)) => Err(SinkError::Rejected("CAS write failed")),
        }
    }
}
