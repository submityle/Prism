//! Adaptation of a [`CellIo`] backend to `prism_world`'s streaming tick contract.
//!
//! `prism_world::streaming_tick` drives cell streaming through
//! `StreamingCellIo`, the narrowest read contract the engine needs: one demand
//! in, one opaque `u64` token out. The runtime's own IO contract, [`CellIo`], is
//! much richer: one [`CellReadRequest`] in, one [`RequestId`] out, with the
//! backend free to run several legs per request and to report failures,
//! cancellations and completions separately. This module bridges the two without
//! weakening either side.
//!
//! # Ownership: readiness travels as a handle, bytes are borrowed on demand
//!
//! `StreamingCellIo::poll` cannot hand out a borrowed payload: its receiver is
//! `&mut self`, so any slice returned from it would borrow the driver's own IO
//! field for as long as the caller keeps the payload, and the driver would then
//! be unable to submit or poll again. The contract therefore splits readiness
//! from bytes:
//!
//! * `poll` returns a [`StreamingCellCompletion`], which is `Copy` and carries
//!   only the sector identity plus a [`StreamingCellHandle`],
//! * `payload(handle)` borrows the bytes for as long as the caller needs them,
//!   from an immutable view of the adapter,
//! * `release(handle)` gives the storage back once the caller is done.
//!
//! The adapter keeps the bytes it absorbed in `payloads`, so a `CellIo` backend
//! still hands its `Vec<u8>` over without a copy: the buffer moves from the
//! terminal into the slot, and `payload` borrows that slot. Nothing is
//! reallocated and no `unsafe` is involved; the handle is what makes the
//! lifetime explicit, and `StreamingCellIoStats::is_balanced` proves that what
//! was stored was also released.
//!
//! # Byte ranges
//!
//! A [`StreamingCellRequest`] may carry a [`ByteRange`]. The adapter narrows the
//! resolved [`CellReadRequest`] to that interval
//! ([`CellReadRequest::with_byte_offset`] plus [`CellReadRequest::with_byte_len`])
//! and then *verifies* the outcome, because a backend that ignores the interval
//! would otherwise silently widen a preemption restart into a whole-cell read:
//!
//! * [`RangePolicy::Strict`] (default) submits the interval and reports
//!   [`StreamingCellIoAdapterError::BackendIgnoredRange`] when the completed
//!   payload is not exactly as long as the interval,
//! * [`RangePolicy::WholeCellFallback`] submits the whole cell, counts the
//!   widening in [`StreamingCellIoStats::range_fallbacks`] and does not pretend
//!   that an interval travelled.
//!
//! A source whose backend cannot serve an interval overrides
//! [`CellRequestSource::request_for_range`] to fail, which the adapter reports
//! as [`StreamingCellIoAdapterError::Request`]; nothing is dropped silently. An
//! interval that leaves the cell is rejected with
//! [`StreamingCellIoAdapterError::RangeOutOfBounds`] before submission.
//!
//! # Per-tick lanes
//!
//! The tick driver re-derives a lane and a score for every demand on every tick,
//! and hands them over in [`StreamingCellRequest::lane`] /
//! [`StreamingCellRequest::priority_score`]. The adapter maps them onto the
//! backend's static priority axis through a [`StreamingPriorityMap`], so the
//! score that reaches [`CellReadRequest::priority`] is ordered by lane first and
//! by the tick's own score second. The default map is chosen so that the default
//! [`crate::LaneThresholds`] (`32`, `64`) classify the three lanes exactly as the
//! tick driver named them; a host that configures other thresholds gets the
//! boundaries from [`StreamingPriorityMap::lane_thresholds`].
//!
//! With the `tasks` feature the adapter can additionally own a shared
//! [`prism_tasks::PriorityCell`], which is boosted to the same lane on every
//! submission. That is the channel a `PreemptiveCellIo::with_shared_priority`
//! backend observes, so a per-tick lane change is visible to preemption without
//! re-creating the backend.
//!
//! # Token mapping
//!
//! A `StreamingCellIo` token is not a [`RequestId`]. The adapter therefore keeps
//! its own monotonically increasing token space and two maps:
//!
//! * token to `(request id, requested sector, expected length)`,
//! * request id to token.
//!
//! Mapping both ways is what makes the adapter able to attribute a terminal to
//! the token that asked for it: a backend terminal only carries the request id,
//! while the caller polls with the token. Tokens start at `1` (zero is never
//! issued), are never reused, and are only reclaimed together with their
//! request mapping. When the token space would wrap, `submit` fails with
//! [`StreamingCellIoAdapterError::TokenExhausted`] instead of reissuing a token
//! a caller may still poll.
//!
//! # Errors are never swallowed
//!
//! `StreamingCellIo::poll` can only signal "not ready" with `None`, and the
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
//! other read is in flight. A buffered completion of a cancelled token is
//! dropped *together with its bytes*, so a cancelled read never keeps a payload
//! slot. Terminals that arrive after their token was retired are counted as
//! orphan terminals; they are reported through
//! [`StreamingCellIoStats::orphan_terminals`] rather than silently ignored.
//!
//! # Remaining gaps
//!
//! Two capabilities still cannot be expressed through `StreamingCellIo`:
//!
//! 1. **Readiness and wakers.** `poll` returns `Option`, so the adapter cannot
//!    distinguish "backend is idle" from "backend would block"; it polls with a
//!    no-op waker. A wake-driven contract would need `Poll` plus `&mut Context`.
//! 2. **Backpressure.** `submit` can only fail; there is no "retry later" signal
//!    distinct from an error, so the driver sees admission rejections as
//!    deferrals.

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;
use core::task::{Context, Poll, Waker};

use prism_world::{
    ByteRange, StreamingCellCompletion, StreamingCellHandle, StreamingCellIo, StreamingCellPayload,
    StreamingCellRequest, StreamingIoDenial, StreamingLane,
};
use prism_world_stream::SectorId;

#[cfg(feature = "asset_container")]
use crate::{AssetContainerCellProvider, AssetContainerProviderError};
use crate::{CellIo, CellReadRequest, IoCompletion, RequestId, SubmitError};

/// Default cap on terminals absorbed by one adapter call.
///
/// A single call can observe more than one ready terminal (for example a read
/// completed earlier plus the cancellation of another request), so the adapter
/// drains a bounded batch instead of exactly one terminal. The bound keeps one
/// `poll` cheap even when a backend has a large ready queue.
pub const MAX_TERMINALS_PER_POLL: usize = 64;

/// Returns the [`CellReadRequest`] one sector demand needs.
///
/// `StreamingCellIo::submit` carries a [`StreamingCellRequest`] (sector, optional
/// interval, lane and score), while a [`CellIo`] submission also needs a
/// manifest (bounds, versions, byte budget) and a stream priority. The adapter
/// resolves that metadata through this source rather than inventing what it
/// cannot know.
pub trait CellRequestSource {
    /// Error reported for a sector without request metadata.
    type Error: fmt::Debug;

    /// Returns the request to submit for the whole cell of `sector`.
    fn request_for(&self, sector: SectorId) -> Result<CellReadRequest, Self::Error>;

    /// Returns the request to submit for the `range` of `sector`.
    ///
    /// The default narrows [`Self::request_for`] to the interval, which is what a
    /// byte-range-capable backend needs. A source whose backend cannot serve an
    /// interval overrides this to return an error instead: the adapter then
    /// reports that error rather than submitting a request the backend would
    /// widen on its own.
    fn request_for_range(
        &self,
        sector: SectorId,
        range: ByteRange,
    ) -> Result<CellReadRequest, Self::Error> {
        let request = self.request_for(sector)?;
        let io_bytes = request.manifest().io_bytes;
        let len = range
            .len()
            .unwrap_or_else(|| io_bytes.saturating_sub(range.offset()));
        Ok(request.with_byte_offset(range.offset()).with_byte_len(len))
    }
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

/// How the adapter treats a demand that asks for a byte interval.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RangePolicy {
    /// Submit exactly the interval and verify that the backend honoured it.
    ///
    /// A payload of a different length is reported as
    /// [`StreamingCellIoAdapterError::BackendIgnoredRange`] instead of being
    /// accepted, so a backend that ignores the interval can never widen a
    /// preemption restart behind the driver's back.
    #[default]
    Strict,
    /// Submit the whole cell and count the widening.
    ///
    /// This is the honest option for a backend that has no interval support and
    /// cannot be changed: every widened read is visible in
    /// [`StreamingCellIoStats::range_fallbacks`], so the cost is measurable
    /// instead of hidden.
    WholeCellFallback,
}

/// Maps a per-tick lane and score onto the backend's static priority axis.
///
/// The tick driver scores a demand as `lane_rank * (deadline + 1) + age`, which
/// is bounded by the demand rules and can easily sit below the default
/// [`crate::LaneThresholds`]. Passing that score through unchanged would therefore
/// collapse every lane into the lowest backend lane. The map instead places each
/// lane in its own band and uses the tick score only as an offset inside the
/// band, so the backend sees the same three lanes the driver named, ordered by
/// age inside each band.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingPriorityMap {
    critical_base: u32,
    near_base: u32,
    speculative_base: u32,
    span: u32,
}

impl StreamingPriorityMap {
    /// Bands that reproduce the default lane thresholds `(32, 64)`.
    pub const DEFAULT: Self = Self {
        critical_base: 64,
        near_base: 32,
        speculative_base: 0,
        span: 32,
    };

    /// Builds a map from three band bases and the width of one band.
    ///
    /// `span` is clamped to at least one, so a band always has room for the
    /// minimum score.
    #[must_use]
    pub const fn new(critical_base: u32, near_base: u32, speculative_base: u32, span: u32) -> Self {
        Self {
            critical_base,
            near_base,
            speculative_base,
            span: if span == 0 { 1 } else { span },
        }
    }

    /// Returns the backend score for `lane` at `priority_score`.
    #[must_use]
    pub const fn score_for(&self, lane: StreamingLane, priority_score: u64) -> u32 {
        let base = match lane {
            StreamingLane::Critical => self.critical_base,
            StreamingLane::Near => self.near_base,
            StreamingLane::Speculative => self.speculative_base,
        };
        let limit = self.span.saturating_sub(1) as u64;
        let within = if priority_score > limit {
            limit as u32
        } else {
            priority_score as u32
        };
        base.saturating_add(within)
    }

    /// Returns the `(near, critical)` score boundaries of this map.
    ///
    /// A host that configures [`crate::LaneThresholds`] should use these values,
    /// so the backend classifies the three bands exactly as this map built them.
    #[must_use]
    pub const fn lane_boundaries(&self) -> (u32, u32) {
        (self.near_base, self.critical_base)
    }

    /// Returns the width of one band.
    #[must_use]
    pub const fn span(&self) -> u32 {
        self.span
    }
}

impl Default for StreamingPriorityMap {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Byte shares of one budget period, per demand lane plus the speculative pool.
///
/// The split is what turns "submit at most N per tick" into an accounting rule
/// the caller can reason about: a lane may only ever spend its own reservation
/// plus what strictly *lower* lanes left unused, and the prefetch pool is not
/// reachable from any demand lane at all. A zero field means the lane gets
/// nothing — the ledger never treats zero as "unbounded".
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingShareBudget {
    /// Bytes reserved for `Critical` demands alone.
    pub critical_bytes: u64,
    /// Bytes reserved for `Near` demands.
    pub near_bytes: u64,
    /// Bytes reserved for `Speculative` demands.
    pub speculative_bytes: u64,
    /// Bytes reserved for prefetch reads, separate from every lane.
    pub prefetch_bytes: u64,
}

impl StreamingShareBudget {
    /// Budget with a 4 MiB / 2 MiB / 1 MiB lane split and a 512 KiB prefetch
    /// pool: roughly one tick of reads at the default cell size.
    pub const DEFAULT: Self = Self {
        critical_bytes: 4 * 1024 * 1024,
        near_bytes: 2 * 1024 * 1024,
        speculative_bytes: 1024 * 1024,
        prefetch_bytes: 512 * 1024,
    };

    /// Budget that admits nothing; every reservation is denied.
    pub const ZERO: Self = Self {
        critical_bytes: 0,
        near_bytes: 0,
        speculative_bytes: 0,
        prefetch_bytes: 0,
    };

    /// Builds a budget from the four shares.
    #[must_use]
    pub const fn new(
        critical_bytes: u64,
        near_bytes: u64,
        speculative_bytes: u64,
        prefetch_bytes: u64,
    ) -> Self {
        Self {
            critical_bytes,
            near_bytes,
            speculative_bytes,
            prefetch_bytes,
        }
    }

    /// Returns the share reserved for `lane`.
    #[must_use]
    pub const fn lane(&self, lane: StreamingLane) -> u64 {
        match lane {
            StreamingLane::Critical => self.critical_bytes,
            StreamingLane::Near => self.near_bytes,
            StreamingLane::Speculative => self.speculative_bytes,
        }
    }

    /// Returns the sum of the three demand shares.
    #[must_use]
    pub const fn demand_total(&self) -> u64 {
        self.critical_bytes
            .saturating_add(self.near_bytes)
            .saturating_add(self.speculative_bytes)
    }

    /// Returns `true` when no lane and no prefetch read can be admitted.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.demand_total() == 0 && self.prefetch_bytes == 0
    }
}

impl Default for StreamingShareBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Admission of one read against the share ledger.
///
/// `own + from_near + from_speculative == bytes` always holds, so a refund can
/// put every byte back where it came from instead of guessing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingShareGrant {
    lane: StreamingLane,
    prefetch: bool,
    bytes: u64,
    own: u64,
    from_near: u64,
    from_speculative: u64,
}

impl StreamingShareGrant {
    /// Lane the read was admitted for.
    #[must_use]
    pub const fn lane(&self) -> StreamingLane {
        self.lane
    }

    /// Whether the read was a speculative prefetch.
    #[must_use]
    pub const fn is_prefetch(&self) -> bool {
        self.prefetch
    }

    /// Bytes charged by this grant.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Returns the bytes charged to the lane's own reservation.
    #[must_use]
    pub const fn own(&self) -> u64 {
        self.own
    }

    /// Returns the bytes borrowed from the `Near` reservation.
    #[must_use]
    pub const fn from_near(&self) -> u64 {
        self.from_near
    }

    /// Returns the bytes borrowed from the `Speculative` reservation.
    #[must_use]
    pub const fn from_speculative(&self) -> u64 {
        self.from_speculative
    }
}

/// Refusal of one reservation; the ledger is unchanged when this is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingShareDenial {
    /// Lane the read wanted to charge.
    pub lane: StreamingLane,
    /// Whether the read was a speculative prefetch.
    pub prefetch: bool,
    /// Bytes the read asked for.
    pub requested: u64,
    /// Bytes the lane could still have spent, including lower-lane leftovers.
    pub available: u64,
}

/// Point-in-time accounting of a [`StreamingShareLedger`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingShareSnapshot {
    /// Tick the gauges belong to, as last set by
    /// [`StreamingShareLedger::begin_tick`].
    pub tick: u64,
    /// Configured budget.
    pub budget: StreamingShareBudget,
    /// Per lane reservation, indexed by [`StreamingLane::index`].
    pub reserved: [u64; 3],
    /// Per lane charged bytes, indexed by [`StreamingLane::index`].
    pub charged: [u64; 3],
    /// Per lane bytes borrowed from lower lanes.
    pub borrowed: [u64; 3],
    /// Per lane bytes lent to higher lanes.
    pub lent: [u64; 3],
    /// Per lane bytes a new read could still charge right now.
    pub available: [u64; 3],
    /// Per lane bytes granted since the last
    /// [`StreamingShareLedger::begin_tick`].
    pub tick_granted: [u64; 3],
    /// Prefetch pool size.
    pub prefetch_reserved: u64,
    /// Prefetch bytes currently charged.
    pub prefetch_charged: u64,
    /// Prefetch bytes granted since the last
    /// [`StreamingShareLedger::begin_tick`].
    pub tick_prefetch_granted: u64,
    /// Grants handed out, cumulative.
    pub granted: u64,
    /// Grant bytes refunded, cumulative.
    pub released: u64,
    /// Demand reservations refused, cumulative.
    pub rejected: u64,
    /// Prefetch reservations refused, cumulative.
    pub prefetch_rejected: u64,
}

impl StreamingShareSnapshot {
    /// Returns `true` when every granted byte is either still charged or
    /// refunded.
    ///
    /// The identity is `granted - released == Σ charged + prefetch_charged`;
    /// a violation means a reservation was refunded twice or not at all.
    #[must_use]
    pub fn is_balanced(&self) -> bool {
        let charged: u64 = self
            .charged
            .iter()
            .fold(0u64, |sum, value| sum.saturating_add(*value));
        self.granted.saturating_sub(self.released) == charged.saturating_add(self.prefetch_charged)
    }
}

/// Explicit byte accounting shared by the three demand lanes and the prefetch
/// pool.
///
/// # Rules
///
/// * A lane first spends its own reservation, then — nearest lane first —
///   whatever `Near` and `Speculative` left unused. `Critical` may therefore
///   borrow speculative leftovers, and `Near` may borrow speculative ones, but
///   `Speculative` borrows from nobody: it structurally cannot eat a `Critical`
///   reservation, and no rule has to be enforced by a runtime check.
/// * A read larger than the lane's remaining total is refused as a whole
///   (`fail-closed`), counted, and leaves the ledger untouched, so a denial can
///   never partially charge a lane.
/// * Lending is recorded on the donor (`lent`) as well as the borrower
///   (`borrowed`), so two lanes cannot spend the same leftover byte.
/// * Prefetch has its own pool and borrows from nothing: prefetch can never
///   occupy demand capacity, which is what makes a demand burst unable to be
///   blocked by an already-filled prefetch queue.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamingShareLedger {
    budget: StreamingShareBudget,
    tick: u64,
    own: [u64; 3],
    borrowed: [u64; 3],
    lent: [u64; 3],
    tick_granted: [u64; 3],
    prefetch_charged: u64,
    tick_prefetch_granted: u64,
    granted: u64,
    released: u64,
    rejected: u64,
    prefetch_rejected: u64,
}

impl StreamingShareLedger {
    /// Creates a ledger with no budget at all; a zero budget admits nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a ledger with `budget`.
    #[must_use]
    pub fn with_budget(budget: StreamingShareBudget) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    /// Returns the configured budget.
    #[must_use]
    pub fn budget(&self) -> StreamingShareBudget {
        self.budget
    }

    /// Replaces the budget; charges already admitted keep their grant.
    pub fn set_budget(&mut self, budget: StreamingShareBudget) {
        self.budget = budget;
    }

    /// Returns the index of `lane` in every per-lane array.
    fn index_of(lane: StreamingLane) -> usize {
        lane.index()
    }

    /// Returns the lane stored at `index`.
    fn lane_at(index: usize) -> StreamingLane {
        match index {
            0 => StreamingLane::Critical,
            1 => StreamingLane::Near,
            _ => StreamingLane::Speculative,
        }
    }

    /// Returns the bytes of `index` that its own reservation can still admit.
    fn own_free(&self, index: usize) -> u64 {
        self.budget
            .lane(Self::lane_at(index))
            .saturating_sub(self.own[index])
            .saturating_sub(self.lent[index])
    }

    /// Returns the bytes `lane` could charge right now.
    ///
    /// This is the lane's own remainder plus every strictly lower lane's
    /// remainder; higher lanes' reservations are never part of it.
    #[must_use]
    pub fn available(&self, lane: StreamingLane) -> u64 {
        let index = Self::index_of(lane);
        let mut total = self.own_free(index);
        for lower in (index + 1)..3 {
            total = total.saturating_add(self.own_free(lower));
        }
        total
    }

    /// Returns the prefetch bytes still available.
    #[must_use]
    pub fn prefetch_available(&self) -> u64 {
        self.budget
            .prefetch_bytes
            .saturating_sub(self.prefetch_charged)
    }

    /// Starts a new accounting period, resetting only the per-tick gauges.
    pub fn begin_tick(&mut self, tick: u64) {
        self.tick = tick;
        self.tick_granted = [0; 3];
        self.tick_prefetch_granted = 0;
    }

    /// Charges `bytes` to `lane`, or to the prefetch pool when `prefetch`.
    ///
    /// Returns the grant to keep until the read retires, or a denial that leaves
    /// every counter unchanged.
    pub fn try_reserve(
        &mut self,
        lane: StreamingLane,
        prefetch: bool,
        bytes: u64,
    ) -> Result<StreamingShareGrant, StreamingShareDenial> {
        if prefetch {
            let available = self.prefetch_available();
            if bytes > available {
                bump(&mut self.prefetch_rejected);
                return Err(StreamingShareDenial {
                    lane,
                    prefetch,
                    requested: bytes,
                    available,
                });
            }
            self.prefetch_charged = self.prefetch_charged.saturating_add(bytes);
            self.tick_prefetch_granted = self.tick_prefetch_granted.saturating_add(bytes);
            self.granted = self.granted.saturating_add(bytes);
            return Ok(StreamingShareGrant {
                lane,
                prefetch,
                bytes,
                own: bytes,
                from_near: 0,
                from_speculative: 0,
            });
        }

        let index = Self::index_of(lane);
        let available = self.available(lane);
        if bytes > available {
            bump(&mut self.rejected);
            return Err(StreamingShareDenial {
                lane,
                prefetch,
                requested: bytes,
                available,
            });
        }
        // The whole read fitted, so the split below always closes exactly.
        let own = bytes.min(self.own_free(index));
        let mut remaining = bytes.saturating_sub(own);
        let mut from_near = 0u64;
        let mut from_speculative = 0u64;
        self.own[index] = self.own[index].saturating_add(own);
        for donor in (index + 1)..3 {
            if remaining == 0 {
                break;
            }
            let take = remaining.min(self.own_free(donor));
            if take == 0 {
                continue;
            }
            self.lent[donor] = self.lent[donor].saturating_add(take);
            self.borrowed[index] = self.borrowed[index].saturating_add(take);
            match Self::lane_at(donor) {
                StreamingLane::Near => from_near = from_near.saturating_add(take),
                StreamingLane::Speculative => {
                    from_speculative = from_speculative.saturating_add(take);
                }
                StreamingLane::Critical => {}
            }
            remaining -= take;
        }
        self.tick_granted[index] = self.tick_granted[index].saturating_add(bytes);
        self.granted = self.granted.saturating_add(bytes);
        Ok(StreamingShareGrant {
            lane,
            prefetch,
            bytes,
            own,
            from_near,
            from_speculative,
        })
    }

    /// Refunds a grant whose read retired without being published.
    ///
    /// Refunding twice is impossible by type: the grant is a value the caller
    /// owns, and this takes it by copy from a single owner.
    pub fn release(&mut self, grant: StreamingShareGrant) {
        self.released = self.released.saturating_add(grant.bytes);
        if grant.prefetch {
            self.prefetch_charged = self.prefetch_charged.saturating_sub(grant.bytes);
            return;
        }
        let index = Self::index_of(grant.lane);
        self.own[index] = self.own[index].saturating_sub(grant.own);
        self.borrowed[index] = self.borrowed[index]
            .saturating_sub(grant.from_near.saturating_add(grant.from_speculative));
        if grant.from_near > 0 {
            let near = Self::index_of(StreamingLane::Near);
            self.lent[near] = self.lent[near].saturating_sub(grant.from_near);
        }
        if grant.from_speculative > 0 {
            let speculative = Self::index_of(StreamingLane::Speculative);
            self.lent[speculative] = self.lent[speculative].saturating_sub(grant.from_speculative);
        }
    }

    /// Returns the current accounting.
    #[must_use]
    pub fn snapshot(&self) -> StreamingShareSnapshot {
        let mut reserved = [0u64; 3];
        let mut charged = [0u64; 3];
        let mut available = [0u64; 3];
        for index in 0..3 {
            let lane = Self::lane_at(index);
            reserved[index] = self.budget.lane(lane);
            charged[index] = self.own[index].saturating_add(self.borrowed[index]);
            available[index] = self.available(lane);
        }
        StreamingShareSnapshot {
            tick: self.tick,
            budget: self.budget,
            reserved,
            charged,
            borrowed: self.borrowed,
            lent: self.lent,
            available,
            tick_granted: self.tick_granted,
            prefetch_reserved: self.budget.prefetch_bytes,
            prefetch_charged: self.prefetch_charged,
            tick_prefetch_granted: self.tick_prefetch_granted,
            granted: self.granted,
            released: self.released,
            rejected: self.rejected,
            prefetch_rejected: self.prefetch_rejected,
        }
    }
}

/// Read of one token as tracked by the adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingRead {
    /// Backend request id the token was mapped to.
    request: u64,
    /// Sector the token was accepted for.
    sector: SectorId,
    /// Payload length the token is expected to produce.
    expected_len: u64,
    /// Whether the read was a speculative prefetch.
    prefetch: bool,
    /// Share grant the read was admitted against, if a ledger is attached.
    grant: Option<StreamingShareGrant>,
}

/// Bytes of one absorbed completion, kept until the caller releases them.
struct StoredPayload {
    sector: SectorId,
    bytes: Vec<u8>,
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
    range_reads: u64,
    range_fallbacks: u64,
    released: u64,
    prefetch_submitted: u64,
    prefetch_completed: u64,
    prefetch_cancelled: u64,
    prefetch_preempted: u64,
    share_rejected: u64,
}

/// Saturating counter increment, so diagnostics never wrap or panic.
fn bump(counter: &mut u64) {
    *counter = counter.saturating_add(1);
}

/// Point-in-time diagnostics of a [`StreamingCellIoAdapter`].
///
/// Every count is monotone except `pending`, `buffered` and `retained`, which are
/// gauges. The identity a leak check relies on is
/// `submitted == completed + cancelled + failed + pending`; `delivered` tracks
/// how many completions actually reached the caller, so a cancelled-but-completed
/// read is visible as `completed > delivered`, and `retained` is what the caller
/// still has to release.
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
    /// Completions returned to the caller by `poll`.
    pub delivered: u64,
    /// Backend terminals absorbed by the adapter.
    pub terminals_drained: u64,
    /// Backend terminals that matched no live token.
    pub orphan_terminals: u64,
    /// Backend-level errors latched from `CellIo::poll_completion`.
    pub backend_errors: u64,
    /// Demands that asked for a byte interval.
    pub range_reads: u64,
    /// Intervals widened to a whole-cell read by
    /// [`RangePolicy::WholeCellFallback`].
    pub range_fallbacks: u64,
    /// Payload slots handed back through `release`.
    pub payloads_released: u64,
    /// Tokens submitted as speculative prefetch reads.
    pub prefetch_submitted: u64,
    /// Prefetch reads that completed with payload bytes.
    pub prefetch_completed: u64,
    /// Prefetch reads retired by a cancellation.
    pub prefetch_cancelled: u64,
    /// Prefetch reads cancelled to make room for real demands.
    pub prefetch_preempted: u64,
    /// Reads refused by the share ledger before reaching the backend.
    pub share_rejected: u64,
    /// Tokens still mapped to a live backend request.
    pub pending: usize,
    /// Terminals absorbed but not yet polled by their token.
    pub buffered: usize,
    /// Payload slots the caller has not released yet.
    pub retained: usize,
}

impl StreamingCellIoStats {
    /// Returns the number of tokens that reached a terminal state.
    #[must_use]
    pub const fn retired(&self) -> u64 {
        self.completed
            .saturating_add(self.cancelled)
            .saturating_add(self.failed)
    }

    /// Returns `true` when every submitted token retired exactly once, no
    /// terminal is still buffered and no payload slot is retained.
    ///
    /// A balanced adapter has no leaked token, no leaked payload and no
    /// undrained admission slot in the backend.
    #[must_use]
    pub const fn is_balanced(&self) -> bool {
        self.pending == 0
            && self.buffered == 0
            && self.retained == 0
            && self.submitted == self.retired()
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
    /// The demand asked for an interval that leaves the cell.
    RangeOutOfBounds {
        /// Sector whose interval was rejected.
        sector: SectorId,
        /// First byte of the rejected interval.
        offset: u64,
        /// Length of the rejected interval.
        len: u64,
        /// Whole cell length the interval was compared against.
        io_bytes: u64,
    },
    /// The backend returned a payload that does not match the requested
    /// interval.
    BackendIgnoredRange {
        /// Token whose payload was rejected.
        token: u64,
        /// Length the interval asked for.
        expected: u64,
        /// Length the backend actually produced.
        actual: usize,
    },
    /// The backend rejected the submission.
    Submit(SubmitError),
    /// The backend reported this read as failed.
    Backend(E),
    /// The adapter token space is exhausted; no token was reused.
    TokenExhausted,
    /// The adapter handle space is exhausted; no handle was reused.
    HandleExhausted,
    /// A token that is neither live nor buffered was polled or cancelled.
    UnknownToken(u64),
    /// A handle that no live payload slot owns was read or released.
    UnknownHandle(StreamingCellHandle),
    /// The backend retired a live read as cancelled without a caller cancel.
    UnexpectedCancellation {
        /// The token whose read the backend dropped.
        token: u64,
    },
    /// The share ledger refused the read, so the backend was never asked.
    ShareExceeded {
        /// Lane the read wanted to charge.
        lane: StreamingLane,
        /// Whether the read was a speculative prefetch.
        prefetch: bool,
        /// Bytes the read asked for.
        requested: u64,
        /// Bytes the lane could still have spent.
        available: u64,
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
            Self::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            } => f
                .debug_struct("RangeOutOfBounds")
                .field("sector", sector)
                .field("offset", offset)
                .field("len", len)
                .field("io_bytes", io_bytes)
                .finish(),
            Self::BackendIgnoredRange {
                token,
                expected,
                actual,
            } => f
                .debug_struct("BackendIgnoredRange")
                .field("token", token)
                .field("expected", expected)
                .field("actual", actual)
                .finish(),
            Self::Submit(error) => f.debug_tuple("Submit").field(error).finish(),
            Self::Backend(error) => f.debug_tuple("Backend").field(error).finish(),
            Self::TokenExhausted => f.write_str("TokenExhausted"),
            Self::HandleExhausted => f.write_str("HandleExhausted"),
            Self::UnknownToken(token) => f.debug_tuple("UnknownToken").field(token).finish(),
            Self::UnknownHandle(handle) => f.debug_tuple("UnknownHandle").field(handle).finish(),
            Self::UnexpectedCancellation { token } => f
                .debug_struct("UnexpectedCancellation")
                .field("token", token)
                .finish(),
            Self::ShareExceeded {
                lane,
                prefetch,
                requested,
                available,
            } => f
                .debug_struct("ShareExceeded")
                .field("lane", lane)
                .field("prefetch", prefetch)
                .field("requested", requested)
                .field("available", available)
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
            Self::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            } => write!(
                f,
                "cell read interval {}..{} of sector {}:{}:{}:{} exceeds {} bytes",
                offset,
                offset.saturating_add(*len),
                sector.level,
                sector.x,
                sector.y,
                sector.z,
                io_bytes
            ),
            Self::BackendIgnoredRange {
                token,
                expected,
                actual,
            } => write!(
                f,
                "cell backend returned {actual} bytes for the {expected}-byte interval of token {token}"
            ),
            Self::Submit(error) => write!(f, "cell submission rejected: {error}"),
            Self::Backend(error) => write!(f, "cell backend failed: {error}"),
            Self::TokenExhausted => f.write_str("cell adapter token space exhausted"),
            Self::HandleExhausted => f.write_str("cell adapter handle space exhausted"),
            Self::UnknownToken(token) => write!(f, "cell adapter token {token} is not live"),
            Self::UnknownHandle(handle) => write!(
                f,
                "cell adapter payload handle {} is not live",
                handle.get()
            ),
            Self::UnexpectedCancellation { token } => {
                write!(f, "cell backend cancelled token {token} without a request")
            }
            Self::ShareExceeded {
                lane,
                prefetch,
                requested,
                available,
            } => write!(
                f,
                "cell {} share refused {requested} bytes for {:?}: {available} available",
                if *prefetch { "prefetch" } else { "demand" },
                lane
            ),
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
type ReadyTerminal<E, F> = Result<StreamingCellCompletion, StreamingCellIoAdapterError<E, F>>;

/// Exposes a [`CellIo`] backend as a [`StreamingCellIo`].
///
/// The adapter is a thin, deterministic state machine over the backend:
///
/// * [`StreamingCellIo::submit`] resolves the request through `S`, narrows it to
///   the demanded interval, maps the per-tick lane onto the request priority,
///   submits it, and maps a fresh token to the returned [`RequestId`],
/// * [`StreamingCellIo::poll`] drains ready backend terminals, then returns the
///   completion handle of that token, `None` while the read is still in flight,
///   or the recorded failure,
/// * [`StreamingCellIo::payload`] borrows the bytes of a completion handle and
///   [`StreamingCellIo::release`] gives them back,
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
    payloads: BTreeMap<StreamingCellHandle, StoredPayload>,
    backend_error: Option<I::Error>,
    next_token: Option<u64>,
    next_handle: Option<u64>,
    counters: Counters,
    range_policy: RangePolicy,
    priority_map: StreamingPriorityMap,
    share: Option<StreamingShareLedger>,
    #[cfg(feature = "tasks")]
    priority_cell: Option<alloc::sync::Arc<prism_tasks::PriorityCell>>,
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
            payloads: BTreeMap::new(),
            backend_error: None,
            next_token: Some(1),
            next_handle: Some(1),
            counters: Counters::default(),
            range_policy: RangePolicy::Strict,
            priority_map: StreamingPriorityMap::DEFAULT,
            share: None,
            #[cfg(feature = "tasks")]
            priority_cell: None,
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

    /// Selects how a demanded byte interval is treated.
    #[must_use]
    pub fn with_range_policy(mut self, policy: RangePolicy) -> Self {
        self.range_policy = policy;
        self
    }

    /// Replaces the lane-to-priority map.
    #[must_use]
    pub fn with_priority_map(mut self, map: StreamingPriorityMap) -> Self {
        self.priority_map = map;
        self
    }

    /// Enables explicit share accounting with `budget`.
    ///
    /// Without a budget the adapter admits every read the backend accepts, which
    /// is the behaviour of a host that does its accounting elsewhere; attaching
    /// a budget makes every over-quota read fail closed here instead.
    #[must_use]
    pub fn with_share_budget(mut self, budget: StreamingShareBudget) -> Self {
        self.share = Some(StreamingShareLedger::with_budget(budget));
        self
    }

    /// Attaches an existing share ledger, keeping its counters.
    #[must_use]
    pub fn with_share_ledger(mut self, ledger: StreamingShareLedger) -> Self {
        self.share = Some(ledger);
        self
    }

    /// Returns the attached share ledger, if any.
    #[must_use]
    pub fn share_ledger(&self) -> Option<&StreamingShareLedger> {
        self.share.as_ref()
    }

    /// Returns the attached share ledger mutably, if any.
    #[must_use]
    pub fn share_ledger_mut(&mut self) -> Option<&mut StreamingShareLedger> {
        self.share.as_mut()
    }

    /// Returns the accounting snapshot, if a ledger is attached.
    #[must_use]
    pub fn share_snapshot(&self) -> Option<StreamingShareSnapshot> {
        self.share.as_ref().map(StreamingShareLedger::snapshot)
    }

    /// Starts a new share accounting period.
    pub fn begin_tick(&mut self, tick: u64) {
        if let Some(ledger) = self.share.as_mut() {
            ledger.begin_tick(tick);
        }
    }

    /// Returns the live prefetch tokens, ascending.
    #[must_use]
    pub fn prefetch_tokens(&self) -> Vec<u64> {
        self.tokens
            .iter()
            .filter(|(_, pending)| pending.prefetch)
            .map(|(token, _)| *token)
            .collect()
    }

    /// Attaches the shared priority cell a preemptive backend observes.
    ///
    /// The cell is a channel, not a stored value: the adapter only boosts it, so
    /// a backend built with `PreemptiveCellIo::with_shared_priority` sees every
    /// per-tick lane change. Boosting is monotone by construction of
    /// [`prism_tasks::PriorityCell`], so this can raise the lane of a submission
    /// but never lowers it.
    #[cfg(feature = "tasks")]
    #[must_use]
    pub fn with_priority_cell(mut self, cell: alloc::sync::Arc<prism_tasks::PriorityCell>) -> Self {
        self.priority_cell = Some(cell);
        self
    }

    /// Returns the attached shared priority cell, if any.
    #[cfg(feature = "tasks")]
    #[must_use]
    pub fn priority_cell(&self) -> Option<&alloc::sync::Arc<prism_tasks::PriorityCell>> {
        self.priority_cell.as_ref()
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

    /// Returns the configured range policy.
    #[must_use]
    pub fn range_policy(&self) -> RangePolicy {
        self.range_policy
    }

    /// Returns the configured lane-to-priority map.
    #[must_use]
    pub fn priority_map(&self) -> StreamingPriorityMap {
        self.priority_map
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
            range_reads: counters.range_reads,
            range_fallbacks: counters.range_fallbacks,
            payloads_released: counters.released,
            prefetch_submitted: counters.prefetch_submitted,
            prefetch_completed: counters.prefetch_completed,
            prefetch_cancelled: counters.prefetch_cancelled,
            prefetch_preempted: counters.prefetch_preempted,
            share_rejected: counters.share_rejected,
            pending: self.tokens.len(),
            buffered: self.ready.len(),
            retained: self.payloads.len(),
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

    /// Returns the payload handles the caller has not released yet.
    #[must_use]
    pub fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        self.payloads.keys().copied().collect()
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
        self.refund(pending.grant);
        Some(pending)
    }

    /// Refunds the share grant of a read that will never be published.
    fn refund(&mut self, grant: Option<StreamingShareGrant>) {
        let Some(grant) = grant else {
            return;
        };
        if let Some(ledger) = self.share.as_mut() {
            ledger.release(grant);
        }
    }

    /// Resolves and validates the request of one demand.
    fn resolve(
        &mut self,
        request: StreamingCellRequest,
    ) -> Result<CellReadRequest, StreamingCellIoAdapterError<I::Error, S::Error>> {
        let sector = request.sector();
        let Some(range) = request.range().filter(|range| !range.is_whole()) else {
            return self
                .source
                .request_for(sector)
                .map_err(StreamingCellIoAdapterError::Request);
        };
        let base = self
            .source
            .request_for(sector)
            .map_err(StreamingCellIoAdapterError::Request)?;
        let io_bytes = base.manifest().io_bytes;
        let offset = range.offset();
        let len = range
            .len()
            .unwrap_or_else(|| io_bytes.saturating_sub(offset));
        // Rejected before submission: a backend that received this interval
        // would have to guess what was meant.
        if len == 0 || offset.saturating_add(len) > io_bytes {
            return Err(StreamingCellIoAdapterError::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            });
        }
        bump(&mut self.counters.range_reads);
        match self.range_policy {
            RangePolicy::Strict => self
                .source
                .request_for_range(sector, range)
                .map_err(StreamingCellIoAdapterError::Request),
            RangePolicy::WholeCellFallback => {
                bump(&mut self.counters.range_fallbacks);
                Ok(base)
            }
        }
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

    /// Stores the bytes of a completed read and returns its completion handle.
    fn store(&mut self, sector: SectorId, bytes: Vec<u8>) -> Option<StreamingCellCompletion> {
        let handle = StreamingCellHandle::new(self.next_handle?);
        self.next_handle = handle.get().checked_add(1);
        self.payloads
            .insert(handle, StoredPayload { sector, bytes });
        Some(StreamingCellCompletion::new(sector, handle))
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
        // The read either reaches the caller or fails here, so its share is
        // refunded exactly once, at this point.
        self.refund(pending.grant);
        let outcome = match terminal {
            IoCompletion::Completed {
                request: echoed,
                bytes,
                ..
            } => {
                if echoed.sector() != pending.sector {
                    bump(&mut self.counters.failed);
                    Err(StreamingCellIoAdapterError::SectorMismatch {
                        requested: pending.sector,
                        reported: echoed.sector(),
                    })
                } else if self.range_policy == RangePolicy::Strict
                    && bytes.len() as u64 != pending.expected_len
                {
                    // The interval was submitted, the backend widened or
                    // truncated it: that is a backend contract violation, not a
                    // payload the driver may account.
                    bump(&mut self.counters.failed);
                    Err(StreamingCellIoAdapterError::BackendIgnoredRange {
                        token,
                        expected: pending.expected_len,
                        actual: bytes.len(),
                    })
                } else {
                    match self.store(pending.sector, bytes) {
                        Some(completion) => {
                            bump(&mut self.counters.completed);
                            if pending.prefetch {
                                bump(&mut self.counters.prefetch_completed);
                            }
                            Ok(completion)
                        }
                        None => {
                            bump(&mut self.counters.failed);
                            Err(StreamingCellIoAdapterError::HandleExhausted)
                        }
                    }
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
        // A failed terminal carries no bytes, so it must not leave a slot
        // behind; only `Ok` outcomes own storage.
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

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        let mut resolved = self.resolve(request)?;
        let reported = resolved.sector();
        if reported != sector {
            return Err(StreamingCellIoAdapterError::SectorMismatch {
                requested: sector,
                reported,
            });
        }
        // The per-tick lane becomes the backend's static priority, so precedence
        // decisions inside the backend follow the lane the driver named for
        // *this* tick, not the lane of the tick that first admitted the read.
        let mapped = self
            .priority_map
            .score_for(request.lane(), request.priority_score());
        resolved = resolved.with_priority(mapped);
        #[cfg(feature = "tasks")]
        if let Some(cell) = &self.priority_cell {
            cell.boost_to(lane_priority(mapped));
        }
        let expected_len = resolved.requested_len();
        let prefetch = request.prefetch();
        // Reserve before touching the backend: an over-quota read must not
        // occupy backend admission capacity, and a denial must leave the ledger
        // exactly as the previous tick left it.
        let grant = match self.share.as_mut() {
            Some(ledger) => match ledger.try_reserve(request.lane(), prefetch, expected_len) {
                Ok(grant) => Some(grant),
                Err(denial) => {
                    bump(&mut self.counters.share_rejected);
                    return Err(StreamingCellIoAdapterError::ShareExceeded {
                        lane: denial.lane,
                        prefetch: denial.prefetch,
                        requested: denial.requested,
                        available: denial.available,
                    });
                }
            },
            None => None,
        };
        // Drain first, so a backend that rejects on capacity has the best chance
        // of having retired a finished read.
        self.pump();
        let Some(token) = self.next_token else {
            self.refund(grant);
            return Err(StreamingCellIoAdapterError::TokenExhausted);
        };
        let id = match self.io.submit(resolved) {
            Ok(id) => id,
            Err(error) => {
                self.refund(grant);
                return Err(StreamingCellIoAdapterError::Submit(error));
            }
        };
        self.next_token = token.checked_add(1);
        self.tokens.insert(
            token,
            PendingRead {
                request: id.get(),
                sector,
                expected_len,
                prefetch,
                grant,
            },
        );
        self.requests.insert(id.get(), token);
        bump(&mut self.counters.submitted);
        if prefetch {
            bump(&mut self.counters.prefetch_submitted);
        }
        Ok(token)
    }

    fn poll(&mut self, token: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        self.pump();
        if let Some(outcome) = self.ready.remove(&token) {
            return Some(match outcome {
                Ok(completion) => {
                    bump(&mut self.counters.delivered);
                    Ok(completion)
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

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        let stored = self
            .payloads
            .get(&handle)
            .ok_or(StreamingCellIoAdapterError::UnknownHandle(handle))?;
        // Borrowed, not copied: the slot keeps ownership of the backend buffer.
        Ok(StreamingCellPayload::new(
            stored.sector,
            Cow::Borrowed(stored.bytes.as_slice()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        let Some(_) = self.payloads.remove(&handle) else {
            return false;
        };
        bump(&mut self.counters.released);
        true
    }

    fn cancel(&mut self, token: u64) -> bool {
        self.cancel_token(token)
    }

    /// Reports a lane share denial as such, so the tick driver can keep its
    /// frame budget accounting apart from the share ledger's counters.
    ///
    /// Only [`StreamingCellIoAdapterError::ShareExceeded`] is a share denial;
    /// everything else is a provider or request failure and must keep counting
    /// as a plain deferral. The ledger has already bumped its own `rejected`
    /// counter by the time this runs, and the driver refunds the frame unit it
    /// charged for the submission, so neither side sees the other's refusal.
    fn classify_submit_error(&self, error: &Self::Error) -> StreamingIoDenial {
        match error {
            StreamingCellIoAdapterError::ShareExceeded { .. } => StreamingIoDenial::LaneShare,
            _ => StreamingIoDenial::Other,
        }
    }
}

impl<I: CellIo, S: CellRequestSource> StreamingCellIoAdapter<I, S>
where
    I::Error: fmt::Debug,
{
    /// Retires one token and asks the backend to cancel its request.
    fn cancel_token(&mut self, token: u64) -> bool {
        let Some(pending) = self.tokens.remove(&token) else {
            // A completion that was absorbed but never polled is dropped with
            // its token, including its bytes: a cancelled read must not keep a
            // payload slot alive.
            if let Some(Ok(completion)) = self.ready.remove(&token) {
                self.payloads.remove(&completion.handle());
            }
            return false;
        };
        self.requests.remove(&pending.request);
        bump(&mut self.counters.cancelled);
        self.refund(pending.grant);
        if pending.prefetch {
            bump(&mut self.counters.prefetch_cancelled);
        }
        let cancelled = NonZeroU64::new(pending.request)
            .map(RequestId::new)
            .is_some_and(|id| self.io.cancel(id));
        // Retire the terminal the backend already queued for this cancellation
        // so an eviction does not leave an undrained admission slot behind.
        self.pump();
        cancelled
    }

    /// Cancels up to `limit` in-flight prefetch reads to free backend capacity.
    ///
    /// Oldest token first, so the choice is deterministic. Returns how many were
    /// cancelled; each one is counted both as a cancelled prefetch and as a
    /// preemption.
    pub fn cancel_prefetch(&mut self, limit: usize) -> usize {
        let mut cancelled = 0usize;
        let tokens: Vec<u64> = self
            .tokens
            .iter()
            .filter(|(_, pending)| pending.prefetch)
            .map(|(token, _)| *token)
            .collect();
        for token in tokens {
            if cancelled >= limit {
                break;
            }
            if !self.cancel_token(token) {
                continue;
            }
            bump(&mut self.counters.prefetch_preempted);
            cancelled = cancelled.saturating_add(1);
        }
        cancelled
    }
}

/// Maps a backend score onto the coarse [`prism_tasks::Priority`] channel.
///
/// The shared priority cell is monotone, so this is a lower bound for preemption
/// admission; the exact ordering still travels in
/// [`CellReadRequest::priority`].
#[cfg(feature = "tasks")]
fn lane_priority(score: u32) -> prism_tasks::Priority {
    use prism_tasks::Priority;
    match score {
        64.. => Priority::Critical,
        32..=63 => Priority::High,
        16..=31 => Priority::Normal,
        1..=15 => Priority::Low,
        _ => Priority::Background,
    }
}

/// One retained asset-container payload.
#[cfg(feature = "asset_container")]
struct AssetPayloadSlot {
    sector: SectorId,
    payload: crate::CellPayload,
}

/// Failure of the asset-container streaming adapter.
#[cfg(feature = "asset_container")]
pub enum AssetContainerStreamingError<S> {
    /// The request source had no request for the sector.
    Request(S),
    /// The demand asked for an interval that leaves the cell.
    RangeOutOfBounds {
        /// Sector whose interval was rejected.
        sector: SectorId,
        /// First byte of the rejected interval.
        offset: u64,
        /// Length of the rejected interval.
        len: u64,
        /// Whole cell length the interval was compared against.
        io_bytes: u64,
    },
    /// The container provider rejected or failed the read.
    Provider(AssetContainerProviderError),
    /// The adapter token space is exhausted; no token was reused.
    TokenExhausted,
    /// The adapter handle space is exhausted; no handle was reused.
    HandleExhausted,
    /// A token that is neither live nor buffered was polled.
    UnknownToken(u64),
    /// A handle that no live payload slot owns was read or released.
    UnknownHandle(StreamingCellHandle),
}

#[cfg(feature = "asset_container")]
impl<S: fmt::Debug> fmt::Debug for AssetContainerStreamingError<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(error) => f.debug_tuple("Request").field(error).finish(),
            Self::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            } => f
                .debug_struct("RangeOutOfBounds")
                .field("sector", sector)
                .field("offset", offset)
                .field("len", len)
                .field("io_bytes", io_bytes)
                .finish(),
            Self::Provider(error) => f.debug_tuple("Provider").field(error).finish(),
            Self::TokenExhausted => f.write_str("TokenExhausted"),
            Self::HandleExhausted => f.write_str("HandleExhausted"),
            Self::UnknownToken(token) => f.debug_tuple("UnknownToken").field(token).finish(),
            Self::UnknownHandle(handle) => f.debug_tuple("UnknownHandle").field(handle).finish(),
        }
    }
}

#[cfg(feature = "asset_container")]
impl<S: fmt::Display> fmt::Display for AssetContainerStreamingError<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(error) => write!(f, "no cell request for sector: {error}"),
            Self::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            } => write!(
                f,
                "cell read interval {}..{} of sector {}:{}:{}:{} exceeds {} bytes",
                offset,
                offset.saturating_add(*len),
                sector.level,
                sector.x,
                sector.y,
                sector.z,
                io_bytes
            ),
            Self::Provider(error) => write!(f, "asset container read failed: {error}"),
            Self::TokenExhausted => f.write_str("asset streaming token space exhausted"),
            Self::HandleExhausted => f.write_str("asset streaming handle space exhausted"),
            Self::UnknownToken(token) => write!(f, "asset streaming token {token} is not live"),
            Self::UnknownHandle(handle) => write!(
                f,
                "asset streaming payload handle {} is not live",
                handle.get()
            ),
        }
    }
}

#[cfg(feature = "asset_container")]
impl<S: fmt::Debug + fmt::Display> core::error::Error for AssetContainerStreamingError<S> {}

/// Exposes an [`AssetContainerCellProvider`] as a [`StreamingCellIo`].
///
/// This is the path that can hand out *borrowed* bytes. `CellIo` cannot: an
/// `IoCompletion::Completed` always owns a `Vec<u8>`, so an `mmap`ed container
/// payload could not travel through it without a copy. The provider's
/// [`crate::CellPayload`] keeps that ability (`Mapped { source, range }`), and
/// this adapter stores the payload as-is, so [`StreamingCellIo::payload`] returns
/// a [`Cow::Borrowed`] slice *into the mapping*. The evidence is geometric: the
/// returned pointer lies inside the mapped range, so no allocation happened.
///
/// The provider read is synchronous, so `submit` performs it and `poll` reports
/// the completion; nothing is in flight, and `pending` stays zero.
///
/// # Byte ranges
///
/// [`AssetContainerCellProvider::open_cell`] validates that a logical cell
/// payload starts at offset zero and spans the whole cell, so it cannot serve a
/// sub-interval. The default policy is therefore
/// [`RangePolicy::WholeCellFallback`]: an interval is widened to the whole cell
/// and counted in [`StreamingCellIoStats::range_fallbacks`], so a host can see
/// exactly how much of its preemption restarts are widened. With
/// [`RangePolicy::Strict`] the same demand fails with
/// [`AssetContainerStreamingError::Provider`] carrying the provider's explicit
/// rejection instead of being widened.
#[cfg(feature = "asset_container")]
pub struct AssetContainerStreamingIo<S: CellRequestSource = CellRequestTable> {
    provider: AssetContainerCellProvider,
    source: S,
    ready: BTreeMap<u64, Result<StreamingCellCompletion, AssetContainerStreamingError<S::Error>>>,
    payloads: BTreeMap<StreamingCellHandle, AssetPayloadSlot>,
    next_token: Option<u64>,
    next_handle: Option<u64>,
    range_policy: RangePolicy,
    priority_map: StreamingPriorityMap,
    counters: Counters,
}

#[cfg(feature = "asset_container")]
impl<S: CellRequestSource> AssetContainerStreamingIo<S> {
    /// Creates an adapter over `provider`, resolving demands through `source`.
    ///
    /// The range policy defaults to [`RangePolicy::WholeCellFallback`] because the
    /// container provider validates whole-cell payloads only.
    pub fn new(provider: AssetContainerCellProvider, source: S) -> Self {
        Self {
            provider,
            source,
            ready: BTreeMap::new(),
            payloads: BTreeMap::new(),
            next_token: Some(1),
            next_handle: Some(1),
            range_policy: RangePolicy::WholeCellFallback,
            priority_map: StreamingPriorityMap::DEFAULT,
            counters: Counters::default(),
        }
    }

    /// Selects how a demanded byte interval is treated.
    #[must_use]
    pub fn with_range_policy(mut self, policy: RangePolicy) -> Self {
        self.range_policy = policy;
        self
    }

    /// Replaces the lane-to-priority map.
    #[must_use]
    pub fn with_priority_map(mut self, map: StreamingPriorityMap) -> Self {
        self.priority_map = map;
        self
    }

    /// Returns the wrapped provider.
    #[must_use]
    pub fn provider(&self) -> &AssetContainerCellProvider {
        &self.provider
    }

    /// Returns the request source.
    #[must_use]
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Returns the configured range policy.
    #[must_use]
    pub fn range_policy(&self) -> RangePolicy {
        self.range_policy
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
            range_reads: counters.range_reads,
            range_fallbacks: counters.range_fallbacks,
            payloads_released: counters.released,
            prefetch_submitted: 0,
            prefetch_completed: 0,
            prefetch_cancelled: 0,
            prefetch_preempted: 0,
            share_rejected: 0,
            pending: 0,
            buffered: self.ready.len(),
            retained: self.payloads.len(),
        }
    }

    /// Returns the retained payload of `handle`, if the caller still owns it.
    ///
    /// This is what lets a host or a test inspect *how* the bytes are stored:
    /// [`crate::CellPayload::is_mapped`] distinguishes a borrowed mapping from an
    /// owned buffer.
    #[must_use]
    pub fn retained_payload(&self, handle: StreamingCellHandle) -> Option<&crate::CellPayload> {
        self.payloads.get(&handle).map(|slot| &slot.payload)
    }

    /// Returns the payload handles the caller has not released yet.
    #[must_use]
    pub fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        self.payloads.keys().copied().collect()
    }

    /// Resolves and validates the request of one demand.
    fn resolve(
        &mut self,
        request: StreamingCellRequest,
    ) -> Result<CellReadRequest, AssetContainerStreamingError<S::Error>> {
        let sector = request.sector();
        let base = self
            .source
            .request_for(sector)
            .map_err(AssetContainerStreamingError::Request)?;
        let Some(range) = request.range().filter(|range| !range.is_whole()) else {
            return Ok(base);
        };
        let io_bytes = base.manifest().io_bytes;
        let offset = range.offset();
        let len = range
            .len()
            .unwrap_or_else(|| io_bytes.saturating_sub(offset));
        if len == 0 || offset.saturating_add(len) > io_bytes {
            return Err(AssetContainerStreamingError::RangeOutOfBounds {
                sector,
                offset,
                len,
                io_bytes,
            });
        }
        bump(&mut self.counters.range_reads);
        match self.range_policy {
            RangePolicy::Strict => Ok(base.with_byte_offset(offset).with_byte_len(len)),
            RangePolicy::WholeCellFallback => {
                bump(&mut self.counters.range_fallbacks);
                Ok(base)
            }
        }
    }

    /// Stores the payload of a completed read and returns its handle.
    fn store(
        &mut self,
        sector: SectorId,
        payload: crate::CellPayload,
    ) -> Option<StreamingCellCompletion> {
        let handle = StreamingCellHandle::new(self.next_handle?);
        self.next_handle = handle.get().checked_add(1);
        self.payloads
            .insert(handle, AssetPayloadSlot { sector, payload });
        Some(StreamingCellCompletion::new(sector, handle))
    }
}

#[cfg(feature = "asset_container")]
impl<S: CellRequestSource> StreamingCellIo for AssetContainerStreamingIo<S> {
    type Error = AssetContainerStreamingError<S::Error>;

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        let mut resolved = self.resolve(request)?;
        let mapped = self
            .priority_map
            .score_for(request.lane(), request.priority_score());
        resolved = resolved.with_priority(mapped);
        let Some(token) = self.next_token else {
            return Err(AssetContainerStreamingError::TokenExhausted);
        };
        self.next_token = token.checked_add(1);
        bump(&mut self.counters.submitted);
        // The container read is synchronous: the payload exists before `poll`.
        let outcome = match self
            .provider
            .open_cell(&resolved, crate::CancellationToken::new(false))
        {
            Ok(payload) => match self.store(sector, payload) {
                Some(completion) => {
                    bump(&mut self.counters.completed);
                    Ok(completion)
                }
                None => {
                    bump(&mut self.counters.failed);
                    Err(AssetContainerStreamingError::HandleExhausted)
                }
            },
            Err(error) => {
                bump(&mut self.counters.failed);
                Err(AssetContainerStreamingError::Provider(error))
            }
        };
        self.ready.insert(token, outcome);
        Ok(token)
    }

    fn poll(&mut self, token: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        match self.ready.remove(&token) {
            Some(Ok(completion)) => {
                bump(&mut self.counters.delivered);
                Some(Ok(completion))
            }
            Some(Err(error)) => Some(Err(error)),
            None => Some(Err(AssetContainerStreamingError::UnknownToken(token))),
        }
    }

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        let slot = self
            .payloads
            .get(&handle)
            .ok_or(AssetContainerStreamingError::UnknownHandle(handle))?;
        // Borrowed from the container payload: for a mapped cell this slice
        // points straight into the `mmap`, no copy and no allocation.
        Ok(StreamingCellPayload::new(
            slot.sector,
            Cow::Borrowed(slot.payload.as_bytes()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        let Some(_) = self.payloads.remove(&handle) else {
            return false;
        };
        bump(&mut self.counters.released);
        true
    }

    fn cancel(&mut self, token: u64) -> bool {
        // Nothing is in flight: the read finished inside `submit`. Dropping a
        // buffered completion also drops its payload, so a cancelled demand never
        // keeps an `mmap` alive.
        if let Some(Ok(completion)) = self.ready.remove(&token) {
            self.payloads.remove(&completion.handle());
            bump(&mut self.counters.cancelled);
            return true;
        }
        self.ready.remove(&token).is_some()
    }
}
