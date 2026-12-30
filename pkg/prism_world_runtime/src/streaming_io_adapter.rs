//! Adaptation of a [`CellIo`] backend to `prism_world`'s streaming tick contract.
//!
//! `prism_world::streaming_tick` drives cell streaming through
//! `StreamingCellIo`, the narrowest read contract the engine needs: one sector
//! in, one opaque `u64` token out. The runtime's own IO contract, [`CellIo`], is
//! much richer: one [`CellReadRequest`] in, one [`RequestId`] out, with the
//! backend free to run several legs per request and to report failures,
//! cancellations and completions separately. This module bridges the two without
//! weakening either side.
//!
//! # Token mapping
//!
//! A `StreamingCellIo` token is not a [`RequestId`]. The adapter therefore keeps
//! its own monotonically increasing token space and two maps:
//!
//! * token to `(request id, requested sector)`,
//! * request id to token.
//!
//! Mapping both ways is what makes the adapter able to attribute a terminal to
//! the token that asked for it: a backend terminal only carries the request id,
//! while the caller polls with the token. Tokens start at `1` (zero is never
//! issued), are never reused, and are only reclaimed together with their
//! request mapping. When the token space would wrap, [`submit`] fails with
//! [`StreamingCellIoAdapterError::TokenExhausted`] instead of reissuing a token
//! a caller may still poll.
//!
//! # Payload ownership
//!
//! `StreamingCellPayload { sector, bytes: Vec<u8> }` owns its bytes, and
//! `IoCompletion::Completed` also owns a `Vec<u8>`. The adapter therefore *moves*
//! the byte buffer out of the terminal into the payload: a completed read is
//! handed over without copying a single byte. A borrowed, allocation-free
//! payload (for example a slice into an `mmap`ed container) cannot be expressed
//! by the current `StreamingCellIo` signature; see the PLANNED list below.
//!
//! # Errors are never swallowed
//!
//! [`StreamingCellIo::poll`] can only signal "not ready" with `None`, and the
//! streaming tick driver treats a non-`None` failure as a deferral of that
//! sector rather than as a lost read. A backend error therefore has to travel
//! through `Self::Error`, so that the driver can retry the sector with backoff.
//! The adapter guarantees three things:
//!
//! * a per-request terminal error (`IoCompletion::Failed`) is buffered and
//!   returned by the `poll` of exactly that token,
//! * a backend-level error from `CellIo::poll_completion` is latched and
//!   returned by the next `poll` of a live token, which that call retires,
//! * an error never turns into `None`, and a latched error is never dropped: it
//!   survives until a live token polls it.
//!
//! # Cancellation
//!
//! `cancel` retires the token immediately, asks the backend to cancel the
//! request, and then drains whatever terminal the backend already has ready, so
//! a cancelled read does not keep occupying backend admission capacity when no
//! other read is in flight. Terminals that arrive after their token was
//! retired are counted as orphan terminals; they are reported through
//! [`StreamingCellIoStats::orphan_terminals`] rather than silently ignored.
//!
//! # PLANNED gaps in `StreamingCellIo`
//!
//! The adapter works with the signatures that exist. The following capabilities
//! cannot be expressed through `StreamingCellIo` and would need a change on the
//! `prism_world` side; they are recorded as PLANNED in
//! `pkg/prism_world_runtime/docs/prism_world_io_preemption_zh.md`:
//!
//! 1. **Byte ranges.** A sector read is all-or-nothing; `CellReadRequest`
//!    supports `with_byte_offset` but the tick trait has no way to ask for a
//!    range, so only whole-cell requests are submitted.
//! 2. **Borrowed payloads.** `bytes: Vec<u8>` forces ownership. A zero-copy
//!    borrowed payload (mmap slice) would need a lifetime-parameterised payload
//!    type or a completion callback.
//! 3. **Readiness and wakers.** `poll` returns `Option`, so the adapter cannot
//!    distinguish "backend is idle" from "backend would block"; it polls with a
//!    no-op waker. A wake-driven contract would need `Poll` plus `&mut Context`.
//! 4. **Backpressure.** `submit` can only fail; there is no "retry later" signal
//!    distinct from an error, so the driver sees admission rejections as
//!    deferrals.
//! 5. **Retirement without polling.** A host that evicts every in-flight sector
//!    has no token left to poll, so orphan terminals can only be drained by a
//!    later call on a live token or by [`StreamingCellIoAdapter::drain_terminals`].

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;
use core::task::{Context, Poll, Waker};

use prism_world::{StreamingCellIo, StreamingCellPayload};
use prism_world_stream::SectorId;

use crate::{CellIo, CellReadRequest, IoCompletion, RequestId, SubmitError};

/// Default cap on terminals absorbed by one adapter call.
///
/// A single call can observe more than one ready terminal (for example a read
/// completed earlier plus the cancellation of another request), so the adapter
/// drains a bounded batch instead of exactly one terminal. The bound keeps one
/// `poll` cheap even when a backend has a large ready queue.
pub const MAX_TERMINALS_PER_POLL: usize = 64;

/// Returns the [`CellReadRequest`] one sector read needs.
///
/// `StreamingCellIo::submit` only carries a [`SectorId`], while a [`CellIo`]
/// submission also needs a manifest (bounds, versions, byte budget), a stream
/// priority and an optional byte offset. The adapter resolves that request
/// through this source rather than inventing metadata it cannot know.
pub trait CellRequestSource {
    /// Error reported for a sector without request metadata.
    type Error: fmt::Debug;

    /// Returns the request to submit for `sector`.
    fn request_for(&self, sector: SectorId) -> Result<CellReadRequest, Self::Error>;
}

/// Error returned by [`CellRequestTable`] for an unknown sector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MissingCellRequest {
    /// The sector no request was registered for.
    pub sector: SectorId,
}

impl fmt::Display for MissingCellRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "no cell request registered for sector level={} x={} y={} z={}",
            self.sector.level, self.sector.x, self.sector.y, self.sector.z
        )
    }
}

impl core::error::Error for MissingCellRequest {}

/// Deterministic [`CellRequestSource`] backed by a per-sector request table.
///
/// The table is the natural source for hosts that already planned a cell
/// residency pass: the same request that describes the cell is what the backend
/// has to read.
#[derive(Clone, Debug, Default)]
pub struct CellRequestTable {
    requests: BTreeMap<SectorId, CellReadRequest>,
}

impl CellRequestTable {
    /// Creates an empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers (or replaces) the request for its sector.
    ///
    /// Returns the request that was registered before, if any.
    pub fn insert(&mut self, request: CellReadRequest) -> Option<CellReadRequest> {
        self.requests.insert(request.sector(), request)
    }

    /// Removes the request registered for `sector`.
    pub fn remove(&mut self, sector: SectorId) -> Option<CellReadRequest> {
        self.requests.remove(&sector)
    }

    /// Returns the request registered for `sector`.
    #[must_use]
    pub fn get(&self, sector: SectorId) -> Option<CellReadRequest> {
        self.requests.get(&sector).copied()
    }

    /// Returns the number of registered requests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Returns `true` when no request is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Returns the registered sectors in ascending order.
    #[must_use]
    pub fn sectors(&self) -> Vec<SectorId> {
        self.requests.keys().copied().collect()
    }
}

impl FromIterator<CellReadRequest> for CellRequestTable {
    fn from_iter<T: IntoIterator<Item = CellReadRequest>>(iter: T) -> Self {
        let mut table = Self::new();
        for request in iter {
            table.insert(request);
        }
        table
    }
}

impl CellRequestSource for CellRequestTable {
    type Error = MissingCellRequest;

    fn request_for(&self, sector: SectorId) -> Result<CellReadRequest, Self::Error> {
        self.get(sector).ok_or(MissingCellRequest { sector })
    }
}

/// Read of one token as tracked by the adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingRead {
    /// Backend request id the token was mapped to.
    request: u64,
    /// Sector the token was accepted for.
    sector: SectorId,
}

/// Monotone counters of one adapter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Counters {
    submitted: u64,
    completed: u64,
    cancelled: u64,
    failed: u64,
    delivered: u64,
    drained: u64,
    orphans: u64,
    backend_errors: u64,
}

/// Saturating counter increment, so diagnostics never wrap or panic.
fn bump(counter: &mut u64) {
    *counter = counter.saturating_add(1);
}

/// Point-in-time diagnostics of a [`StreamingCellIoAdapter`].
///
/// Every count is monotone except `pending` and `buffered`, which are gauges.
/// The identity a leak check relies on is
/// `submitted == completed + cancelled + failed + pending`; `delivered` tracks
/// how many payloads actually reached the caller, so a cancelled-but-completed
/// read is visible as `completed > delivered`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamingCellIoStats {
    /// Tokens handed out to the caller.
    pub submitted: u64,
    /// Tokens whose backend read completed with bytes.
    pub completed: u64,
    /// Tokens retired by the caller through `cancel`.
    pub cancelled: u64,
    /// Tokens retired by a read failure or an inconsistent terminal.
    pub failed: u64,
    /// Payloads returned to the caller by `poll`.
    pub delivered: u64,
    /// Backend terminals absorbed by the adapter.
    pub terminals_drained: u64,
    /// Backend terminals that matched no live token.
    pub orphan_terminals: u64,
    /// Backend-level errors latched from `CellIo::poll_completion`.
    pub backend_errors: u64,
    /// Tokens still mapped to a live backend request.
    pub pending: usize,
    /// Terminals absorbed but not yet polled by their token.
    pub buffered: usize,
}

impl StreamingCellIoStats {
    /// Returns the number of tokens that reached a terminal state.
    #[must_use]
    pub const fn retired(&self) -> u64 {
        self.completed
            .saturating_add(self.cancelled)
            .saturating_add(self.failed)
    }

    /// Returns `true` when every submitted token retired exactly once and no
    /// terminal is still buffered.
    ///
    /// A balanced adapter has no leaked token, no leaked payload and no
    /// undrained admission slot in the backend.
    #[must_use]
    pub const fn is_balanced(&self) -> bool {
        self.pending == 0 && self.buffered == 0 && self.submitted == self.retired()
    }
}

/// Failure of the adapter, including failures of the underlying backend.
///
/// The type is generic over the backend error and the request-source error so
/// that no information is erased: the streaming tick driver renders it with
/// `Debug`, and a host can destructure it to react to a specific cause.
pub enum StreamingCellIoAdapterError<E, S> {
    /// The request source had no request for the sector.
    Request(S),
    /// The request source returned a request for a different sector.
    SectorMismatch {
        /// Sector the caller asked for.
        requested: SectorId,
        /// Sector the submitted request belongs to.
        reported: SectorId,
    },
    /// The backend rejected the submission.
    Submit(SubmitError),
    /// The backend reported this read as failed.
    Backend(E),
    /// The adapter token space is exhausted; no token was reused.
    TokenExhausted,
    /// A token that is neither live nor buffered was polled or cancelled.
    UnknownToken(u64),
    /// The backend retired a live read as cancelled without a caller cancel.
    UnexpectedCancellation {
        /// The token whose read the backend dropped.
        token: u64,
    },
}

impl<E, S> fmt::Debug for StreamingCellIoAdapterError<E, S>
where
    E: fmt::Debug,
    S: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(error) => f.debug_tuple("Request").field(error).finish(),
            Self::SectorMismatch {
                requested,
                reported,
            } => f
                .debug_struct("SectorMismatch")
                .field("requested", requested)
                .field("reported", reported)
                .finish(),
            Self::Submit(error) => f.debug_tuple("Submit").field(error).finish(),
            Self::Backend(error) => f.debug_tuple("Backend").field(error).finish(),
            Self::TokenExhausted => f.write_str("TokenExhausted"),
            Self::UnknownToken(token) => f.debug_tuple("UnknownToken").field(token).finish(),
            Self::UnexpectedCancellation { token } => f
                .debug_struct("UnexpectedCancellation")
                .field("token", token)
                .finish(),
        }
    }
}

impl<E, S> fmt::Display for StreamingCellIoAdapterError<E, S>
where
    E: fmt::Display,
    S: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(error) => write!(f, "no cell request for sector: {error}"),
            Self::SectorMismatch {
                requested,
                reported,
            } => write!(
                f,
                "cell request names sector {}:{}:{}:{} instead of {}:{}:{}:{}",
                reported.level,
                reported.x,
                reported.y,
                reported.z,
                requested.level,
                requested.x,
                requested.y,
                requested.z
            ),
            Self::Submit(error) => write!(f, "cell submission rejected: {error}"),
            Self::Backend(error) => write!(f, "cell backend failed: {error}"),
            Self::TokenExhausted => f.write_str("cell adapter token space exhausted"),
            Self::UnknownToken(token) => write!(f, "cell adapter token {token} is not live"),
            Self::UnexpectedCancellation { token } => {
                write!(f, "cell backend cancelled token {token} without a request")
            }
        }
    }
}

impl<E, S> core::error::Error for StreamingCellIoAdapterError<E, S>
where
    E: fmt::Debug + fmt::Display,
    S: fmt::Debug + fmt::Display,
{
}

/// Outcome of one read, reported under the token that asked for it.
type ReadyTerminal<E, F> = Result<StreamingCellPayload, StreamingCellIoAdapterError<E, F>>;

/// Exposes a [`CellIo`] backend as a [`StreamingCellIo`].
///
/// The adapter is a thin, deterministic state machine over the backend:
///
/// * [`StreamingCellIo::submit`] resolves the request through `S`, submits it,
///   and maps a fresh token to the returned [`RequestId`],
/// * [`StreamingCellIo::poll`] drains ready backend terminals, then returns the
///   payload of that token, `None` while the read is still in flight, or the
///   recorded failure,
/// * [`StreamingCellIo::cancel`] retires the token, cancels the backend request
///   and drains the terminal the backend already has ready.
///
/// The adapter never submits on its own and never advances a read that nobody
/// polled: a read only progresses inside `submit`, `poll` and `cancel` of the
/// same adapter. That is what makes two identical tick sequences produce
/// identical results.
pub struct StreamingCellIoAdapter<I: CellIo, S: CellRequestSource = CellRequestTable> {
    io: I,
    source: S,
    tokens: BTreeMap<u64, PendingRead>,
    requests: BTreeMap<u64, u64>,
    ready: BTreeMap<u64, ReadyTerminal<I::Error, S::Error>>,
    backend_error: Option<I::Error>,
    next_token: Option<u64>,
    counters: Counters,
    max_terminals_per_poll: usize,
}

impl<I: CellIo, S: CellRequestSource> StreamingCellIoAdapter<I, S> {
    /// Creates an adapter over `io`, resolving requests through `source`.
    pub fn new(io: I, source: S) -> Self {
        Self {
            io,
            source,
            tokens: BTreeMap::new(),
            requests: BTreeMap::new(),
            ready: BTreeMap::new(),
            backend_error: None,
            next_token: Some(1),
            counters: Counters::default(),
            max_terminals_per_poll: MAX_TERMINALS_PER_POLL,
        }
    }

    /// Caps how many backend terminals one adapter call absorbs.
    ///
    /// The limit is clamped to at least one, so an adapter always makes
    /// progress.
    #[must_use]
    pub fn with_max_terminals_per_poll(mut self, limit: usize) -> Self {
        self.max_terminals_per_poll = limit.max(1);
        self
    }

    /// Returns the wrapped backend.
    #[must_use]
    pub fn backend(&self) -> &I {
        &self.io
    }

    /// Returns the wrapped backend mutably.
    #[must_use]
    pub fn backend_mut(&mut self) -> &mut I {
        &mut self.io
    }

    /// Returns the request source.
    #[must_use]
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Consumes the adapter and returns the wrapped backend.
    #[must_use]
    pub fn into_backend(self) -> I {
        self.io
    }

    /// Returns a point-in-time snapshot of the adapter diagnostics.
    #[must_use]
    pub fn stats(&self) -> StreamingCellIoStats {
        let counters = self.counters;
        StreamingCellIoStats {
            submitted: counters.submitted,
            completed: counters.completed,
            cancelled: counters.cancelled,
            failed: counters.failed,
            delivered: counters.delivered,
            terminals_drained: counters.drained,
            orphan_terminals: counters.orphans,
            backend_errors: counters.backend_errors,
            pending: self.tokens.len(),
            buffered: self.ready.len(),
        }
    }

    /// Returns the tokens still waiting for a backend terminal, ascending.
    #[must_use]
    pub fn pending_tokens(&self) -> Vec<u64> {
        self.tokens.keys().copied().collect()
    }

    /// Returns the tokens whose terminal is buffered but not yet polled.
    #[must_use]
    pub fn buffered_tokens(&self) -> Vec<u64> {
        self.ready.keys().copied().collect()
    }

    /// Drains ready backend terminals without polling a specific token.
    ///
    /// A streaming tick driver only polls tokens it submitted, so terminals of
    /// already-cancelled reads can stay in the backend until another read is
    /// polled. Hosts that own the adapter directly can retire them here; a
    /// latched backend error stays pending for the next live `poll`.
    pub fn drain_terminals(&mut self) {
        self.pump();
    }

    /// Removes the token from both maps and returns its read state.
    fn retire(&mut self, token: u64) -> Option<PendingRead> {
        let pending = self.tokens.remove(&token)?;
        self.requests.remove(&pending.request);
        Some(pending)
    }

    /// Absorbs up to `max_terminals_per_poll` ready backend terminals.
    fn pump(&mut self) {
        if self.backend_error.is_some() {
            return;
        }
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..self.max_terminals_per_poll {
            let terminal = match self.io.poll_completion(&mut cx) {
                Poll::Pending => return,
                Poll::Ready(Ok(terminal)) => terminal,
                Poll::Ready(Err(error)) => {
                    // Latched, not dropped: the next poll of a live token
                    // returns it, and the driver defers that sector.
                    bump(&mut self.counters.backend_errors);
                    self.backend_error = Some(error);
                    return;
                }
            };
            bump(&mut self.counters.drained);
            self.absorb(terminal);
        }
    }

    /// Attributes one backend terminal to the token that asked for it.
    fn absorb(&mut self, terminal: IoCompletion<I::Error>) {
        let request = terminal.request_id().get();
        let Some(token) = self.requests.remove(&request) else {
            // A late terminal of a read whose token already retired.
            bump(&mut self.counters.orphans);
            return;
        };
        let Some(pending) = self.tokens.remove(&token) else {
            bump(&mut self.counters.orphans);
            return;
        };
        let outcome = match terminal {
            IoCompletion::Completed {
                request: echoed,
                bytes,
                ..
            } => {
                if echoed.sector() == pending.sector {
                    bump(&mut self.counters.completed);
                    // The byte buffer is moved, never copied.
                    Ok(StreamingCellPayload::new(pending.sector, bytes))
                } else {
                    bump(&mut self.counters.failed);
                    Err(StreamingCellIoAdapterError::SectorMismatch {
                        requested: pending.sector,
                        reported: echoed.sector(),
                    })
                }
            }
            IoCompletion::Failed { error, .. } => {
                bump(&mut self.counters.failed);
                Err(StreamingCellIoAdapterError::Backend(error))
            }
            IoCompletion::Cancelled { .. } => {
                bump(&mut self.counters.failed);
                Err(StreamingCellIoAdapterError::UnexpectedCancellation { token })
            }
        };
        self.ready.insert(token, outcome);
    }

    /// Returns the sector recorded for a live token.
    #[must_use]
    pub fn sector_of(&self, token: u64) -> Option<SectorId> {
        self.tokens.get(&token).map(|pending| pending.sector)
    }
}

impl<I: CellIo, S: CellRequestSource> StreamingCellIo for StreamingCellIoAdapter<I, S>
where
    I::Error: fmt::Debug,
{
    type Error = StreamingCellIoAdapterError<I::Error, S::Error>;

    fn submit(&mut self, sector: SectorId) -> Result<u64, Self::Error> {
        let request = self
            .source
            .request_for(sector)
            .map_err(StreamingCellIoAdapterError::Request)?;
        let reported = request.sector();
        if reported != sector {
            return Err(StreamingCellIoAdapterError::SectorMismatch {
                requested: sector,
                reported,
            });
        }
        // Drain first, so a backend that rejects on capacity has the best chance
        // of having retired a finished read.
        self.pump();
        let Some(token) = self.next_token else {
            return Err(StreamingCellIoAdapterError::TokenExhausted);
        };
        let id = self
            .io
            .submit(request)
            .map_err(StreamingCellIoAdapterError::Submit)?;
        self.next_token = token.checked_add(1);
        self.tokens.insert(
            token,
            PendingRead {
                request: id.get(),
                sector,
            },
        );
        self.requests.insert(id.get(), token);
        bump(&mut self.counters.submitted);
        Ok(token)
    }

    fn poll(&mut self, token: u64) -> Option<Result<StreamingCellPayload, Self::Error>> {
        self.pump();
        if let Some(outcome) = self.ready.remove(&token) {
            return Some(match outcome {
                Ok(payload) => {
                    bump(&mut self.counters.delivered);
                    Ok(payload)
                }
                Err(error) => Err(error),
            });
        }
        if self.tokens.contains_key(&token) {
            if let Some(error) = self.backend_error.take() {
                // Not attributable to one request: retire the polled token so
                // the driver defers exactly this sector, and never turn the
                // error into `None`.
                self.retire(token);
                bump(&mut self.counters.failed);
                return Some(Err(StreamingCellIoAdapterError::Backend(error)));
            }
            return None;
        }
        Some(Err(StreamingCellIoAdapterError::UnknownToken(token)))
    }

    fn cancel(&mut self, token: u64) -> bool {
        let Some(pending) = self.tokens.remove(&token) else {
            // A terminal that was absorbed but never polled is dropped with its
            // token: bytes of a cancelled read must not be committed.
            self.ready.remove(&token);
            return false;
        };
        self.requests.remove(&pending.request);
        bump(&mut self.counters.cancelled);
        let cancelled = NonZeroU64::new(pending.request)
            .map(RequestId::new)
            .is_some_and(|id| self.io.cancel(id));
        // Retire the terminal the backend already queued for this cancellation
        // so an eviction does not leave an undrained admission slot behind.
        self.pump();
        cancelled
    }
}
