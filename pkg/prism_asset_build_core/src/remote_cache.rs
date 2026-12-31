//! Remote build-artifact cache: canonical frames, content addressing, and a
//! classified local fallback.
//!
//! This module is a protocol and its in-memory twin, not a network client. It
//! owns five concerns and no others:
//!
//! - **Framing** ([`frame`]) — one canonical byte format for probe, upload, and
//!   download messages, with a checksum trailer and a decoder that refuses
//!   anything that would not re-encode to the same bytes.
//! - **Content addressing** ([`frame::ArtifactListing`], [`sink`]) — a remote key
//!   is the artifact key, and downloaded bytes are re-hashed and re-measured
//!   before anything is written locally.
//! - **Publication gate** ([`committed`]) — only artifacts named by a committed
//!   revision may be uploaded or accepted, read through the existing
//!   [`RevisionStore`](crate::transaction::RevisionStore).
//! - **Budget** ([`budget`]) — four independent limits, each checked before the
//!   side effect it guards.
//! - **Fallback reporting** ([`report`], [`client`]) — every degradation becomes
//!   one classified [`report::RefusalCause`], so a local build always proceeds
//!   and the reason is never silently swallowed.
//!
//! Network I/O is deliberately absent: [`transport::RemoteCacheTransport`] is
//! injected, and [`transport::MemoryTransport`] is a real peer implementation of
//! the same protocol used by tests. Injecting the transport keeps every failure
//! mode reachable — unreachable peer, timeout, throttling, a malformed reply, and
//! a reply whose bytes contradict their own listing.
//!
//! ```no_run
//! use prism_asset_build_core::remote_cache::{
//!     CommittedArtifacts, MemoryArtifactSink, MemoryTransport, RemoteCacheBudget,
//!     RemoteCacheSession,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let committed = CommittedArtifacts::default();
//! let mut peer = MemoryTransport::new();
//! let mut sink = MemoryArtifactSink::new();
//! let mut session = RemoteCacheSession::new(RemoteCacheBudget::UNLIMITED)?;
//! let report = session.fetch(&[], &committed, &mut peer, &mut sink);
//! assert!(report.all_cached());
//! # Ok(())
//! # }
//! ```

mod budget;
mod client;
mod committed;
mod frame;
mod report;
mod sink;
mod transport;

pub use budget::{
    BudgetError, BudgetLedger, BudgetUsage, ExchangeCost, RemoteCacheBudget, RemoteCacheConfigError,
};
pub use client::{
    download_exchange_cost, probe_exchange_cost, upload_exchange_cost, ExchangePlan,
    ExchangePurpose, LocalArtifact, PlannedExchange, RemoteCacheSession,
};
pub use committed::{CommittedArtifactView, CommittedArtifacts};
pub use frame::{
    wire_len_of_payload, ArtifactListing, Frame, FrameError, FrameKind, FramePayload, FrameRole,
    UploadStatus, DOWNLOAD_REQUEST_PAYLOAD_BYTES, DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES,
    FRAME_HEADER_BYTES, FRAME_MAGIC, FRAME_MAX_PAYLOAD_BYTES, FRAME_OVERHEAD_BYTES,
    FRAME_TRAILER_BYTES, FRAME_VERSION, PROBE_REQUEST_PAYLOAD_BYTES,
    PROBE_RESPONSE_ABSENT_PAYLOAD_BYTES, PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES,
    UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES, UPLOAD_RESPONSE_PAYLOAD_BYTES,
};
pub use report::{
    FetchItem, FetchOutcome, FetchReport, RefusalCause, RemoteCacheStats, UploadItem,
    UploadOutcome, UploadReport,
};
pub use sink::{ArtifactSink, CasSink, MemoryArtifactSink, SinkError, SinkOutcome, StoredEntry};
pub use transport::{MemoryTransport, RemoteCacheTransport, StoredBlob, TransportError};
