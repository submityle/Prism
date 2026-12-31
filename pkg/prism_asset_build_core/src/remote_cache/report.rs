//! Classified outcomes: why the cache helped, and why it did not.
//!
//! Every degradation is counted under exactly one [`RefusalCause`]. Nothing is
//! swallowed: "the peer was unreachable" and "the peer sent bytes that fail
//! their own hash" both end in a local build, but they are different operational
//! facts, and a report that merged them could not answer whether the cache is
//! misconfigured or being tampered with. The cause table is a fixed array
//! indexed by [`RefusalCause::index`], so the counters are hash-free and print
//! in a stable order.

use crate::remote_cache::frame::ArtifactListing;
use crate::remote_cache::transport::TransportError;
use crate::types::ArtifactKey;
use core::fmt;

/// One reason a request did not produce a cached result.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RefusalCause {
    /// The peer could not be reached; local build is authoritative.
    RemoteUnavailable,
    /// The exchange exceeded its deadline.
    Timeout,
    /// The peer shed load without performing the request.
    Throttled,
    /// A reply failed framing, the content hash, or the length check.
    IntegrityFailure,
    /// The artifact is not part of a committed revision.
    NotCommitted,
    /// The peer's listing contradicts the committed listing.
    DescriptorMismatch,
    /// A budget dimension would have been exceeded.
    BudgetExceeded,
    /// The local sink refused the (already verified) bytes.
    LocalSinkFailure,
    /// The same artifact key appeared twice in one upload batch with different
    /// bytes, so there is no deterministic artifact to publish.
    AmbiguousInput,
    /// The peer answered a legal message that declines the operation.
    RemoteDeclined,
    /// The artifact cannot be represented in a frame at all (larger than the
    /// payload cap).
    Unencodable,
}

impl RefusalCause {
    /// Every cause, in a fixed order used by reports and counters.
    pub const ALL: [Self; 11] = [
        Self::RemoteUnavailable,
        Self::Timeout,
        Self::Throttled,
        Self::IntegrityFailure,
        Self::NotCommitted,
        Self::DescriptorMismatch,
        Self::BudgetExceeded,
        Self::LocalSinkFailure,
        Self::AmbiguousInput,
        Self::RemoteDeclined,
        Self::Unencodable,
    ];

    /// Number of distinct causes.
    pub const COUNT: usize = Self::ALL.len();

    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::RemoteUnavailable => 0,
            Self::Timeout => 1,
            Self::Throttled => 2,
            Self::IntegrityFailure => 3,
            Self::NotCommitted => 4,
            Self::DescriptorMismatch => 5,
            Self::BudgetExceeded => 6,
            Self::LocalSinkFailure => 7,
            Self::AmbiguousInput => 8,
            Self::RemoteDeclined => 9,
            Self::Unencodable => 10,
        }
    }

    /// Stable lower-case name used in reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RemoteUnavailable => "remote-unavailable",
            Self::Timeout => "timeout",
            Self::Throttled => "throttled",
            Self::IntegrityFailure => "integrity",
            Self::NotCommitted => "not-committed",
            Self::DescriptorMismatch => "descriptor-mismatch",
            Self::BudgetExceeded => "budget",
            Self::LocalSinkFailure => "local-sink",
            Self::AmbiguousInput => "ambiguous-input",
            Self::RemoteDeclined => "remote-declined",
            Self::Unencodable => "unencodable",
        }
    }

    /// Whether this cause means "the peer is unusable right now", in which case
    /// the rest of the batch is not attempted and the build falls back locally.
    ///
    /// A per-artifact reason (poisoned bytes, an uncommitted key) does not stop
    /// the batch: the other artifacts are still worth fetching.
    #[must_use]
    pub const fn aborts_batch(self) -> bool {
        matches!(
            self,
            Self::RemoteUnavailable | Self::Timeout | Self::Throttled | Self::BudgetExceeded
        )
    }
}

impl From<TransportError> for RefusalCause {
    fn from(error: TransportError) -> Self {
        match error {
            TransportError::Unavailable => Self::RemoteUnavailable,
            TransportError::Timeout => Self::Timeout,
            TransportError::Throttled => Self::Throttled,
            TransportError::Rejected(_) => Self::RemoteDeclined,
        }
    }
}

impl fmt::Display for RefusalCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Counters for one fetch or upload batch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RemoteCacheStats {
    /// Exchanges actually performed.
    pub requests: u64,
    /// Request bytes sent.
    pub request_bytes: u64,
    /// Reply bytes received.
    pub response_bytes: u64,
    /// Artifacts newly written to the local sink.
    pub stored: u64,
    /// Artifacts the local sink already held.
    pub already_present: u64,
    /// Keys the peer did not hold.
    pub remote_misses: u64,
    /// Artifacts the peer accepted.
    pub uploaded: u64,
    /// Artifacts the peer already had.
    pub duplicates: u64,
    /// Refusals per [`RefusalCause`], indexed by [`RefusalCause::index`].
    pub refusals: [u64; RefusalCause::COUNT],
}

impl RemoteCacheStats {
    /// Counts one refusal under its cause.
    pub fn record_refusal(&mut self, cause: RefusalCause) {
        self.refusals[cause.index()] = self.refusals[cause.index()].saturating_add(1);
    }

    /// Refusals recorded for one cause.
    #[must_use]
    pub fn refusals_of(&self, cause: RefusalCause) -> u64 {
        self.refusals[cause.index()]
    }

    /// Total refusals across all causes.
    #[must_use]
    pub fn refusals_total(&self) -> u64 {
        self.refusals.iter().sum()
    }
}

impl fmt::Display for RemoteCacheStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "remote-cache requests={} request-bytes={} response-bytes={} stored={} \
             already-present={} remote-misses={} uploaded={} duplicates={} refusals={}",
            self.requests,
            self.request_bytes,
            self.response_bytes,
            self.stored,
            self.already_present,
            self.remote_misses,
            self.uploaded,
            self.duplicates,
            self.refusals_total()
        )?;
        for cause in RefusalCause::ALL {
            write!(f, " {}={}", cause.as_str(), self.refusals_of(cause))?;
        }
        Ok(())
    }
}

/// What happened to one artifact in a fetch batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FetchOutcome {
    /// Downloaded, verified, and newly written to the local sink.
    Stored(ArtifactListing),
    /// The local sink already held identical bytes.
    AlreadyPresent(ArtifactListing),
    /// The peer does not hold the artifact.
    RemoteMiss,
    /// Refused for one classified reason; a local build covers the artifact.
    Refused(RefusalCause),
    /// Not attempted because the batch aborted or the budget refused it.
    NotAttempted,
}

impl FetchOutcome {
    /// Whether a local build must produce this artifact.
    #[must_use]
    pub const fn needs_local_build(&self) -> bool {
        !matches!(self, Self::Stored(_) | Self::AlreadyPresent(_))
    }

    /// The refusal cause, when this outcome is a refusal.
    #[must_use]
    pub const fn refusal(&self) -> Option<RefusalCause> {
        match self {
            Self::Refused(cause) => Some(*cause),
            _ => None,
        }
    }
}

/// One artifact's fetch result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FetchItem {
    /// Artifact the result belongs to.
    pub key: ArtifactKey,
    /// What happened.
    pub outcome: FetchOutcome,
}

/// The result of one fetch batch, ordered by artifact key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FetchReport {
    /// One item per distinct requested key, ascending.
    pub items: Vec<FetchItem>,
    /// The cause that stopped the batch early, when one did.
    pub aborted: Option<RefusalCause>,
    /// Classified counters for the batch.
    pub stats: RemoteCacheStats,
}

impl FetchReport {
    /// Outcome for one key, when it was part of the batch.
    #[must_use]
    pub fn outcome(&self, key: ArtifactKey) -> Option<&FetchOutcome> {
        self.items
            .iter()
            .find(|item| item.key == key)
            .map(|item| &item.outcome)
    }

    /// Whether every requested artifact is now locally available with verified
    /// bytes, so no local build is needed for this batch.
    #[must_use]
    pub fn all_cached(&self) -> bool {
        self.items
            .iter()
            .all(|item| !item.outcome.needs_local_build())
    }
}

/// What happened to one artifact in an upload batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UploadOutcome {
    /// The peer stored the bytes.
    Stored,
    /// The peer already held identical bytes.
    Duplicate,
    /// Refused for one classified reason.
    Refused(RefusalCause),
    /// Not attempted because the batch aborted or the budget refused it.
    NotAttempted,
}

impl UploadOutcome {
    /// The refusal cause, when this outcome is a refusal.
    #[must_use]
    pub const fn refusal(&self) -> Option<RefusalCause> {
        match self {
            Self::Refused(cause) => Some(*cause),
            _ => None,
        }
    }
}

/// One artifact's upload result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UploadItem {
    /// Artifact the result belongs to.
    pub key: ArtifactKey,
    /// What happened.
    pub outcome: UploadOutcome,
}

/// The result of one upload batch, ordered by artifact key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UploadReport {
    /// One item per artifact in the batch, ascending by key.
    pub items: Vec<UploadItem>,
    /// The cause that stopped the batch early, when one did.
    pub aborted: Option<RefusalCause>,
    /// Classified counters for the batch.
    pub stats: RemoteCacheStats,
}

impl UploadReport {
    /// Outcome for one key, when it was part of the batch.
    #[must_use]
    pub fn outcome(&self, key: ArtifactKey) -> Option<&UploadOutcome> {
        self.items
            .iter()
            .find(|item| item.key == key)
            .map(|item| &item.outcome)
    }
}
