//! The injectable cache transport and its in-memory twin.
//!
//! The transport moves opaque bytes, not [`Frame`](crate::remote_cache::frame::Frame)s, so
//! the client always exercises its own decoder. A twin that accepted typed
//! frames would hide exactly the failures — truncation, a flipped bit, a
//! foreign peer — that the protocol exists to refuse.

use crate::remote_cache::frame::{ArtifactListing, Frame, FramePayload, UploadStatus};
use crate::types::ArtifactKey;
use alloc::collections::{BTreeMap, BTreeSet};

/// A transport-visible failure. Everything here is a *non-answer*: the peer
/// neither stored nor delivered bytes, so every variant is safe to downgrade
/// to a local build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransportError {
    /// The peer is unreachable or refused the connection.
    Unavailable,
    /// The exchange did not complete in its deadline.
    Timeout,
    /// The peer is shedding load; the request was not performed.
    Throttled,
    /// The peer answered, but refused the request (for example a download of a
    /// key it does not hold, or bytes that contradict their own listing).
    Rejected(&'static str),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => f.write_str("remote cache is unavailable"),
            Self::Timeout => f.write_str("remote cache exchange timed out"),
            Self::Throttled => f.write_str("remote cache is throttling requests"),
            Self::Rejected(why) => write!(f, "remote cache refused the request: {why}"),
        }
    }
}

impl std::error::Error for TransportError {}

/// One request/response exchange with a cache peer.
///
/// Implementations are injected, which keeps this crate free of network I/O and
/// makes every failure mode reachable in tests. The request bytes are the
/// canonical frame encoding; the answer is whatever the peer put on the wire,
/// decoded by the caller.
pub trait RemoteCacheTransport {
    /// Sends one canonical frame and returns the peer's raw reply bytes.
    fn exchange(&mut self, request: &[u8]) -> Result<Vec<u8>, TransportError>;
}

/// Bytes the twin holds for one artifact key plus the listing they claim.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredBlob {
    /// Listing the peer advertises for [`Self::bytes`].
    pub listing: ArtifactListing,
    /// Bytes the peer would deliver.
    pub bytes: Vec<u8>,
}

/// In-memory twin of a remote cache peer.
///
/// It is a real peer implementation of the same protocol: it decodes requests,
/// answers them, and can be told to fail, throttle, or answer with bytes that
/// do not match what it advertises. All state is ordered by artifact key, so
/// two twins fed the same sequence produce identical snapshots.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MemoryTransport {
    stored: BTreeMap<ArtifactKey, StoredBlob>,
    faults: BTreeMap<ArtifactKey, TransportError>,
    global_fault: Option<TransportError>,
    corrupt_replies: BTreeSet<ArtifactKey>,
    exchanges: u64,
    request_bytes: u64,
    response_bytes: u64,
}

impl MemoryTransport {
    /// An empty peer holding no artifacts.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores `bytes` under `key` with the listing those bytes really satisfy.
    pub fn insert(&mut self, key: ArtifactKey, bytes: impl Into<Vec<u8>>) {
        let bytes = bytes.into();
        self.stored.insert(
            key,
            StoredBlob {
                listing: ArtifactListing::of(&bytes),
                bytes,
            },
        );
    }

    /// Stores `bytes` under `key` while advertising `listing`.
    ///
    /// This models a poisoned or buggy peer: the reply is a perfectly canonical
    /// frame whose payload contradicts its own listing. Only the client's
    /// content check can catch it, which is why the frame codec must not.
    pub fn insert_poisoned(
        &mut self,
        key: ArtifactKey,
        listing: ArtifactListing,
        bytes: impl Into<Vec<u8>>,
    ) {
        self.stored.insert(
            key,
            StoredBlob {
                listing,
                bytes: bytes.into(),
            },
        );
    }

    /// Removes one key, modelling a peer that evicted the artifact.
    pub fn remove(&mut self, key: ArtifactKey) -> bool {
        self.stored.remove(&key).is_some()
    }

    /// Whether the peer currently holds bytes for `key`.
    #[must_use]
    pub fn contains(&self, key: ArtifactKey) -> bool {
        self.stored.contains_key(&key)
    }

    /// Number of artifacts the peer currently holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stored.len()
    }

    /// Whether the peer holds no artifacts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stored.is_empty()
    }

    /// Fails every exchange for `key` with `error`.
    pub fn set_fault(&mut self, key: ArtifactKey, error: TransportError) {
        self.faults.insert(key, error);
    }

    /// Fails every exchange, regardless of key.
    pub fn set_global_fault(&mut self, error: TransportError) {
        self.global_fault = Some(error);
    }

    /// Clears every injected fault, leaving stored artifacts intact.
    pub fn clear_faults(&mut self) {
        self.faults.clear();
        self.global_fault = None;
    }

    /// Corrupts replies for `key` at the wire level: the returned bytes are the
    /// peer's canonical frame with one trailer bit flipped.
    pub fn corrupt_replies_for(&mut self, key: ArtifactKey) {
        self.corrupt_replies.insert(key);
    }

    /// Number of exchanges the peer has performed.
    #[must_use]
    pub fn exchanges(&self) -> u64 {
        self.exchanges
    }

    /// Request bytes the peer has received.
    #[must_use]
    pub fn request_bytes(&self) -> u64 {
        self.request_bytes
    }

    /// Reply bytes the peer has sent.
    #[must_use]
    pub fn response_bytes(&self) -> u64 {
        self.response_bytes
    }

    /// Canonical byte image of every stored artifact, ascending by key.
    ///
    /// Callers compare two snapshots to assert that a rejected request left the
    /// peer's state bit-for-bit unchanged.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (key, blob) in &self.stored {
            out.extend_from_slice(&key.0);
            out.extend_from_slice(&blob.listing.content_hash.0);
            out.extend_from_slice(&blob.listing.byte_len.to_le_bytes());
            out.extend_from_slice(&(blob.bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&blob.bytes);
        }
        out
    }

    fn fault_for(&self, key: ArtifactKey) -> Option<TransportError> {
        if let Some(error) = self.global_fault {
            return Some(error);
        }
        self.faults.get(&key).copied()
    }

    fn answer(&mut self, payload: &FramePayload) -> Result<Frame, TransportError> {
        match payload {
            FramePayload::ProbeRequest { key } => Ok(Frame::probe_response(
                *key,
                self.stored.get(key).map(|blob| blob.listing),
            )),
            FramePayload::DownloadRequest { key } => {
                let blob = self
                    .stored
                    .get(key)
                    .ok_or(TransportError::Rejected("peer holds no bytes for that key"))?;
                Frame::download_response(*key, blob.listing, blob.bytes.clone())
                    .map_err(|_| TransportError::Rejected("peer cannot frame the blob it stores"))
            }
            FramePayload::UploadRequest {
                key,
                listing,
                bytes,
            } => {
                if ArtifactListing::of(bytes) != *listing {
                    return Err(TransportError::Rejected(
                        "uploaded bytes contradict their own listing",
                    ));
                }
                let status = if self.stored.contains_key(key) {
                    UploadStatus::Duplicate
                } else {
                    self.stored.insert(
                        *key,
                        StoredBlob {
                            listing: *listing,
                            bytes: bytes.clone(),
                        },
                    );
                    UploadStatus::Stored
                };
                Ok(Frame::upload_response(*key, status))
            }
            FramePayload::ProbeResponse { .. }
            | FramePayload::UploadResponse { .. }
            | FramePayload::DownloadResponse { .. } => Err(TransportError::Rejected(
                "peer received a frame whose role is response",
            )),
        }
    }
}

impl RemoteCacheTransport for MemoryTransport {
    fn exchange(&mut self, request: &[u8]) -> Result<Vec<u8>, TransportError> {
        self.exchanges += 1;
        self.request_bytes += request.len() as u64;
        let frame = Frame::decode(request)
            .map_err(|_| TransportError::Rejected("request is not a canonical frame"))?;
        let key = frame.payload().key();
        if let Some(error) = self.fault_for(key) {
            return Err(error);
        }
        let reply = self.answer(frame.payload())?;
        let mut encoded = reply
            .encode()
            .map_err(|_| TransportError::Rejected("peer cannot encode its reply"))?;
        if self.corrupt_replies.contains(&key) {
            // Flip the low bit of the last trailer byte: a single-bit change
            // that keeps the length intact, so only the checksum can catch it.
            if let Some(last) = encoded.last_mut() {
                *last ^= 0x01;
            }
        }
        self.response_bytes += encoded.len() as u64;
        Ok(encoded)
    }
}
