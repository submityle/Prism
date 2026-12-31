//! The remote-cache session: plan, admit, exchange, verify, fall back.
//!
//! A session is the only object that mutates cache state. Every exchange passes
//! four gates in a fixed order, and each gate is cheaper than the side effect it
//! guards:
//!
//! 1. **committed-manifest gate** — an artifact that is not part of a committed
//!    revision never reaches the wire, because an uncommitted artifact may be a
//!    half-written intermediate.
//! 2. **integrity gate (outbound)** — the local bytes must match the committed
//!    listing before they are offered to a peer.
//! 3. **budget gate** — the whole batch is admitted against all four budget
//!    dimensions before the first exchange, so a refused batch leaves both the
//!    peer and the local sink bit-for-bit unchanged.
//! 4. **integrity gate (inbound)** — a downloaded body is re-hashed and
//!    re-measured, then the sink re-checks it again before writing.
//!
//! Failures never propagate to the build: they become a classified
//! [`RefusalCause`] in the report, and the artifact is covered by a local build.
//! The ordering of work is by artifact key, and the report is ordered the same
//! way, so two runs over the same inputs produce identical plans and identical
//! reports.

use crate::remote_cache::budget::{
    BudgetError, BudgetLedger, BudgetUsage, ExchangeCost, RemoteCacheBudget, RemoteCacheConfigError,
};
use crate::remote_cache::committed::CommittedArtifactView;
use crate::remote_cache::frame::{
    wire_len_of_payload, ArtifactListing, Frame, FramePayload, UploadStatus,
    DOWNLOAD_REQUEST_PAYLOAD_BYTES, DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES, FRAME_MAX_PAYLOAD_BYTES,
    PROBE_REQUEST_PAYLOAD_BYTES, PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES,
    UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES, UPLOAD_RESPONSE_PAYLOAD_BYTES,
};
use crate::remote_cache::report::{
    FetchItem, FetchOutcome, FetchReport, RefusalCause, RemoteCacheStats, UploadItem,
    UploadOutcome, UploadReport,
};
use crate::remote_cache::sink::{ArtifactSink, SinkOutcome};
use crate::remote_cache::transport::RemoteCacheTransport;
use crate::types::{ArtifactKey, ContentHash};

/// Widens a byte count without a panicking conversion.
fn as_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Wire bytes a frame with `payload_bytes` of body occupies.
fn wire_bytes_of_payload(payload_bytes: usize) -> u64 {
    as_u64(wire_len_of_payload(payload_bytes))
}

/// Cost of asking a peer whether it holds a key.
#[must_use]
pub fn probe_exchange_cost() -> ExchangeCost {
    ExchangeCost::new(
        wire_bytes_of_payload(PROBE_REQUEST_PAYLOAD_BYTES),
        // A hit is the larger answer, so the bound covers both hit and miss.
        wire_bytes_of_payload(PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES),
    )
}

/// Cost of downloading an artifact of `listing.byte_len` bytes.
#[must_use]
pub fn download_exchange_cost(listing: ArtifactListing) -> ExchangeCost {
    ExchangeCost::new(
        wire_bytes_of_payload(DOWNLOAD_REQUEST_PAYLOAD_BYTES),
        wire_bytes_of_payload(
            DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES
                + usize::try_from(listing.byte_len).unwrap_or(FRAME_MAX_PAYLOAD_BYTES),
        ),
    )
}

/// Cost of uploading an artifact of `byte_len` bytes.
#[must_use]
pub fn upload_exchange_cost(byte_len: u64) -> ExchangeCost {
    ExchangeCost::new(
        wire_bytes_of_payload(
            UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES
                + usize::try_from(byte_len).unwrap_or(FRAME_MAX_PAYLOAD_BYTES),
        ),
        wire_bytes_of_payload(UPLOAD_RESPONSE_PAYLOAD_BYTES),
    )
}

/// The message class a planned step will send.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ExchangePurpose {
    /// Probe a key.
    Probe,
    /// Download an artifact body.
    Download,
    /// Upload an artifact body.
    Upload,
}

impl ExchangePurpose {
    /// Stable tag used in a plan's canonical byte image; never derived from a
    /// derived `Debug` string.
    #[must_use]
    pub const fn to_tag(self) -> u8 {
        match self {
            Self::Probe => 1,
            Self::Download => 2,
            Self::Upload => 3,
        }
    }
}

/// One exchange a plan will perform.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedExchange {
    /// Artifact the exchange is about.
    pub key: ArtifactKey,
    /// Message class.
    pub purpose: ExchangePurpose,
    /// Admitted cost.
    pub cost: ExchangeCost,
}

/// A fully determined, budget-admitted sequence of exchanges.
///
/// The plan is a value: building it twice from the same inputs yields equal
/// plans, and [`Self::canonical_bytes`] makes that equality checkable on the
/// wire too.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExchangePlan {
    steps: Vec<PlannedExchange>,
}

impl ExchangePlan {
    /// The steps, in execution order.
    #[must_use]
    pub fn steps(&self) -> &[PlannedExchange] {
        &self.steps
    }

    /// Number of exchanges.
    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the plan performs no exchange at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Canonical byte image of the plan: purpose tag, key, and both cost
    /// directions, per step.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.steps.len() * (1 + 32 + 16));
        for step in &self.steps {
            out.push(step.purpose.to_tag());
            out.extend_from_slice(&step.key.0);
            out.extend_from_slice(&step.cost.request_bytes.to_le_bytes());
            out.extend_from_slice(&step.cost.response_bytes.to_le_bytes());
        }
        out
    }
}

/// A locally built artifact offered for publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalArtifact {
    /// Artifact key the bytes belong to.
    pub key: ArtifactKey,
    /// The bytes.
    pub bytes: Vec<u8>,
}

impl LocalArtifact {
    /// Pairs a key with its bytes.
    #[must_use]
    pub fn new(key: ArtifactKey, bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            key,
            bytes: bytes.into(),
        }
    }
}

/// Sorts keys ascending and drops repeats, so batching is order-insensitive.
fn ordered_keys(keys: &[ArtifactKey]) -> Vec<ArtifactKey> {
    let mut ordered = keys.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    ordered
}

/// One remote-cache session with its own budget ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RemoteCacheSession {
    ledger: BudgetLedger,
}

/// The verdict for one artifact after the gates that need no exchange.
enum ArtifactGate {
    /// Admitted; the listing is the committed one.
    Ready(ArtifactListing),
    /// Refused before any exchange.
    Refused(RefusalCause),
}

impl RemoteCacheSession {
    /// Opens a session with a validated budget.
    pub fn new(budget: RemoteCacheBudget) -> Result<Self, RemoteCacheConfigError> {
        Ok(Self {
            ledger: BudgetLedger::new(budget)?,
        })
    }

    /// Totals spent so far.
    #[must_use]
    pub const fn usage(&self) -> BudgetUsage {
        self.ledger.usage()
    }

    /// The budget in force.
    #[must_use]
    pub const fn budget(&self) -> RemoteCacheBudget {
        self.ledger.budget()
    }

    /// Determines every exchange a fetch would perform, and admits the batch
    /// against the budget, without touching the transport or the sink.
    ///
    /// Uncommitted keys produce no step at all: they are refused before the wire,
    /// so a plan never allocates budget for work that cannot happen.
    pub fn plan_fetch(
        &self,
        keys: &[ArtifactKey],
        committed: &dyn CommittedArtifactView,
    ) -> Result<ExchangePlan, BudgetError> {
        let mut steps = Vec::new();
        for key in ordered_keys(keys) {
            let Some(listing) = committed.committed(key) else {
                continue;
            };
            steps.push(PlannedExchange {
                key,
                purpose: ExchangePurpose::Probe,
                cost: probe_exchange_cost(),
            });
            steps.push(PlannedExchange {
                key,
                purpose: ExchangePurpose::Download,
                cost: download_exchange_cost(listing),
            });
        }
        let costs: Vec<ExchangeCost> = steps.iter().map(|step| step.cost).collect();
        self.ledger.admit_batch(&costs)?;
        Ok(ExchangePlan { steps })
    }

    /// Fetches every committed key it can, falling back locally for the rest.
    ///
    /// The returned report always has one item per distinct requested key, in
    /// ascending key order, so callers can zip it against a sorted build plan.
    pub fn fetch(
        &mut self,
        keys: &[ArtifactKey],
        committed: &dyn CommittedArtifactView,
        transport: &mut dyn RemoteCacheTransport,
        sink: &mut dyn ArtifactSink,
    ) -> FetchReport {
        let ordered = ordered_keys(keys);
        let mut stats = RemoteCacheStats::default();
        let mut items: Vec<FetchItem> = Vec::with_capacity(ordered.len());
        let mut aborted: Option<RefusalCause> = None;

        if let Err(_budget) = self.plan_fetch(keys, committed) {
            stats.record_refusal(RefusalCause::BudgetExceeded);
            for key in ordered {
                let outcome = if committed.committed(key).is_some() {
                    FetchOutcome::NotAttempted
                } else {
                    stats.record_refusal(RefusalCause::NotCommitted);
                    FetchOutcome::Refused(RefusalCause::NotCommitted)
                };
                items.push(FetchItem { key, outcome });
            }
            return FetchReport {
                items,
                aborted: Some(RefusalCause::BudgetExceeded),
                stats,
            };
        }

        for key in ordered {
            if aborted.is_some() {
                items.push(FetchItem {
                    key,
                    outcome: FetchOutcome::NotAttempted,
                });
                continue;
            }
            let Some(listing) = committed.committed(key) else {
                stats.record_refusal(RefusalCause::NotCommitted);
                items.push(FetchItem {
                    key,
                    outcome: FetchOutcome::Refused(RefusalCause::NotCommitted),
                });
                continue;
            };

            let probe = match self.exchange(
                Frame::probe_request(key),
                probe_exchange_cost(),
                transport,
                &mut stats,
            ) {
                Ok(reply) => reply,
                Err(cause) => {
                    stats.record_refusal(cause);
                    items.push(FetchItem {
                        key,
                        outcome: FetchOutcome::Refused(cause),
                    });
                    if cause.aborts_batch() {
                        aborted = Some(cause);
                    }
                    continue;
                }
            };

            match probe.payload() {
                FramePayload::ProbeResponse {
                    key: echoed,
                    listing: remote,
                } => {
                    if *echoed != key {
                        stats.record_refusal(RefusalCause::DescriptorMismatch);
                        items.push(FetchItem {
                            key,
                            outcome: FetchOutcome::Refused(RefusalCause::DescriptorMismatch),
                        });
                        continue;
                    }
                    match remote {
                        None => {
                            stats.remote_misses = stats.remote_misses.saturating_add(1);
                            items.push(FetchItem {
                                key,
                                outcome: FetchOutcome::RemoteMiss,
                            });
                            continue;
                        }
                        Some(remote_listing) if *remote_listing != listing => {
                            stats.record_refusal(RefusalCause::DescriptorMismatch);
                            items.push(FetchItem {
                                key,
                                outcome: FetchOutcome::Refused(RefusalCause::DescriptorMismatch),
                            });
                            continue;
                        }
                        Some(_) => {}
                    }
                }
                _ => {
                    stats.record_refusal(RefusalCause::IntegrityFailure);
                    items.push(FetchItem {
                        key,
                        outcome: FetchOutcome::Refused(RefusalCause::IntegrityFailure),
                    });
                    continue;
                }
            }

            let body = match self.exchange(
                Frame::download_request(key),
                download_exchange_cost(listing),
                transport,
                &mut stats,
            ) {
                Ok(reply) => reply,
                Err(cause) => {
                    stats.record_refusal(cause);
                    items.push(FetchItem {
                        key,
                        outcome: FetchOutcome::Refused(cause),
                    });
                    if cause.aborts_batch() {
                        aborted = Some(cause);
                    }
                    continue;
                }
            };

            let verified = match body.payload() {
                FramePayload::DownloadResponse {
                    key: echoed,
                    listing: remote,
                    bytes,
                } => {
                    if *echoed != key || *remote != listing {
                        Err(RefusalCause::DescriptorMismatch)
                    } else if as_u64(bytes.len()) != listing.byte_len
                        || ContentHash::digest(bytes) != listing.content_hash
                    {
                        // The peer's own bytes contradict the committed listing:
                        // this is the tamper case, and the sink is never reached.
                        Err(RefusalCause::IntegrityFailure)
                    } else {
                        Ok(bytes)
                    }
                }
                _ => Err(RefusalCause::IntegrityFailure),
            };

            match verified {
                Err(cause) => {
                    stats.record_refusal(cause);
                    items.push(FetchItem {
                        key,
                        outcome: FetchOutcome::Refused(cause),
                    });
                }
                Ok(bytes) => match sink.put_verified(key, listing, bytes) {
                    Ok(SinkOutcome::Stored) => {
                        stats.stored = stats.stored.saturating_add(1);
                        items.push(FetchItem {
                            key,
                            outcome: FetchOutcome::Stored(listing),
                        });
                    }
                    Ok(SinkOutcome::AlreadyPresent) => {
                        stats.already_present = stats.already_present.saturating_add(1);
                        items.push(FetchItem {
                            key,
                            outcome: FetchOutcome::AlreadyPresent(listing),
                        });
                    }
                    Err(_) => {
                        stats.record_refusal(RefusalCause::LocalSinkFailure);
                        items.push(FetchItem {
                            key,
                            outcome: FetchOutcome::Refused(RefusalCause::LocalSinkFailure),
                        });
                    }
                },
            }
        }

        FetchReport {
            items,
            aborted,
            stats,
        }
    }

    /// Publishes locally built artifacts that a committed revision names.
    ///
    /// The gate order is: duplicate keys, then committed-manifest membership,
    /// then the bytes' own listing, then frame encodability, and only then the
    /// budget. A batch refused at any of them performs no exchange.
    pub fn upload(
        &mut self,
        artifacts: &[LocalArtifact],
        committed: &dyn CommittedArtifactView,
        transport: &mut dyn RemoteCacheTransport,
    ) -> UploadReport {
        let mut stats = RemoteCacheStats::default();
        let mut order: Vec<usize> = (0..artifacts.len()).collect();
        order.sort_by(|left, right| {
            artifacts[*left]
                .key
                .cmp(&artifacts[*right].key)
                .then(left.cmp(right))
        });

        // A key that appears twice is ambiguous: two byte strings claim the same
        // identity, so there is no deterministic artifact to publish.
        let mut duplicate = false;
        for window in order.windows(2) {
            if artifacts[window[0]].key == artifacts[window[1]].key {
                duplicate = true;
            }
        }
        if duplicate {
            stats.record_refusal(RefusalCause::AmbiguousInput);
            return UploadReport {
                items: order
                    .iter()
                    .map(|index| UploadItem {
                        key: artifacts[*index].key,
                        outcome: UploadOutcome::NotAttempted,
                    })
                    .collect(),
                aborted: Some(RefusalCause::AmbiguousInput),
                stats,
            };
        }

        let gates: Vec<ArtifactGate> = order
            .iter()
            .map(|index| {
                let artifact = &artifacts[*index];
                let Some(listing) = committed.committed(artifact.key) else {
                    return ArtifactGate::Refused(RefusalCause::NotCommitted);
                };
                if as_u64(artifact.bytes.len()) != listing.byte_len
                    || ContentHash::digest(&artifact.bytes) != listing.content_hash
                {
                    return ArtifactGate::Refused(RefusalCause::DescriptorMismatch);
                }
                if UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES + artifact.bytes.len()
                    > FRAME_MAX_PAYLOAD_BYTES
                {
                    return ArtifactGate::Refused(RefusalCause::Unencodable);
                }
                ArtifactGate::Ready(listing)
            })
            .collect();

        for gate in &gates {
            if let ArtifactGate::Refused(cause) = gate {
                stats.record_refusal(*cause);
            }
        }

        let costs: Vec<ExchangeCost> = gates
            .iter()
            .filter_map(|gate| match gate {
                ArtifactGate::Ready(listing) => Some(upload_exchange_cost(listing.byte_len)),
                ArtifactGate::Refused(_) => None,
            })
            .collect();

        let mut aborted = None;
        if self.ledger.admit_batch(&costs).is_err() {
            stats.record_refusal(RefusalCause::BudgetExceeded);
            aborted = Some(RefusalCause::BudgetExceeded);
        }

        let mut items: Vec<UploadItem> = Vec::with_capacity(order.len());
        for (slot, gate) in gates.iter().enumerate() {
            let index = order[slot];
            let key = artifacts[index].key;
            let outcome = match gate {
                ArtifactGate::Refused(cause) => UploadOutcome::Refused(*cause),
                ArtifactGate::Ready(_) if aborted.is_some() => UploadOutcome::NotAttempted,
                ArtifactGate::Ready(listing) => {
                    match Frame::upload_request(key, *listing, artifacts[index].bytes.clone()) {
                        // The gates already proved the length and the cap, so this
                        // is unreachable; it is still classified rather than lost.
                        Err(_) => {
                            stats.record_refusal(RefusalCause::Unencodable);
                            UploadOutcome::Refused(RefusalCause::Unencodable)
                        }
                        Ok(request) => match self.exchange(
                            request,
                            upload_exchange_cost(listing.byte_len),
                            transport,
                            &mut stats,
                        ) {
                            Err(cause) => {
                                stats.record_refusal(cause);
                                if cause.aborts_batch() {
                                    aborted = Some(cause);
                                }
                                UploadOutcome::Refused(cause)
                            }
                            Ok(reply) => match reply.payload() {
                                FramePayload::UploadResponse {
                                    key: echoed,
                                    status,
                                } if *echoed == key => match *status {
                                    UploadStatus::Stored => {
                                        stats.uploaded = stats.uploaded.saturating_add(1);
                                        UploadOutcome::Stored
                                    }
                                    UploadStatus::Duplicate => {
                                        stats.duplicates = stats.duplicates.saturating_add(1);
                                        UploadOutcome::Duplicate
                                    }
                                },
                                _ => {
                                    stats.record_refusal(RefusalCause::DescriptorMismatch);
                                    UploadOutcome::Refused(RefusalCause::DescriptorMismatch)
                                }
                            },
                        },
                    }
                }
            };
            items.push(UploadItem { key, outcome });
        }

        UploadReport {
            items,
            aborted,
            stats,
        }
    }

    /// Performs one exchange and returns the decoded reply.
    ///
    /// Charging happens before the transport call, so a refusal here is
    /// observable without any peer or sink side effect.
    fn exchange(
        &mut self,
        request: Frame,
        cost: ExchangeCost,
        transport: &mut dyn RemoteCacheTransport,
        stats: &mut RemoteCacheStats,
    ) -> Result<Frame, RefusalCause> {
        self.ledger
            .charge(cost)
            .map_err(|_| RefusalCause::BudgetExceeded)?;
        let request_bytes = request.encode().map_err(|_| RefusalCause::Unencodable)?;
        let reply = transport.exchange(&request_bytes)?;
        stats.requests = stats.requests.saturating_add(1);
        stats.request_bytes = stats
            .request_bytes
            .saturating_add(as_u64(request_bytes.len()));
        stats.response_bytes = stats.response_bytes.saturating_add(as_u64(reply.len()));
        Frame::decode(&reply).map_err(|_| RefusalCause::IntegrityFailure)
    }
}
