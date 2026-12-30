//! Bounded concurrency and fail-closed byte budgets for streaming decode.
//!
//! Most container entries are delivered by borrowing the mapping, but a
//! compressed entry has to be inflated first. Inflating a whole chunk for one
//! small entry wastes both CPU and memory, and an unbounded crowd of callers
//! doing so at once is how a reader turns a slow payload into an exhausted
//! process.
//!
//! [`StreamDecodeLimits`] therefore bounds four independent resources, and
//! [`DecodeGate`] enforces all of them *before* a decode starts inflating:
//!
//! 1. `max_concurrent_decodes`: window decodes that may run at the same time.
//! 2. `max_waiters`: requests that may queue behind one in-flight decode of the
//!    same window.
//! 3. `max_decode_bytes`: bytes one window decode may materialise.
//! 4. `max_total_decode_bytes`: bytes all window decodes of one view may
//!    materialise over its lifetime.
//!
//! Each ceiling is fail-closed. A request over the line is refused with
//! [`ContainerError::ResourceLimit`] before any allocation, any source read, and
//! any byte charge, so a refused request leaves the view exactly as it was. The
//! gate also reports live occupancy through [`StreamPressureStats`]: a caller
//! that reads `in_flight` or `waiting` near `peak` can slow down instead of
//! discovering the ceiling through an error.
//!
//! Counting is pure CPU atomics: no worker threads, no thread pool, and no
//! blocking admission path. Waiters park on the decode's own condvar, which the
//! decode that they joined always wakes.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::format::ContainerError;

/// Resource ceilings for entry-level streaming decode.
///
/// The four fields are independent budgets, each enforced by [`DecodeGate`]
/// before a decode starts. A zero value denies that resource outright instead
/// of meaning "unlimited", so a caller that wants no streaming decode can say so
/// explicitly.
///
/// Defaults are sized for a reader on a tablet-class CPU: four decodes in
/// flight, 32 waiters per window, 256 MiB materialised by one window decode
/// (matching the default decoded-unit ceiling), and 64 GiB of cumulative decode
/// traffic for one view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamDecodeLimits {
    /// Maximum window decodes inflating at the same time. Zero denies streaming.
    pub max_concurrent_decodes: u32,
    /// Maximum requests waiting on one in-flight decode of the same window.
    pub max_waiters: u32,
    /// Maximum bytes one window decode may materialise. Zero denies streaming.
    pub max_decode_bytes: u64,
    /// Maximum bytes every window decode of one view may materialise in total.
    /// Zero denies streaming.
    pub max_total_decode_bytes: u64,
}

impl Default for StreamDecodeLimits {
    fn default() -> Self {
        Self {
            max_concurrent_decodes: 4,
            max_waiters: 32,
            max_decode_bytes: 256 * 1024 * 1024,
            max_total_decode_bytes: 64 * 1024 * 1024 * 1024,
        }
    }
}

impl StreamDecodeLimits {
    /// Creates explicit streaming-decode ceilings.
    #[must_use]
    pub const fn new(
        max_concurrent_decodes: u32,
        max_waiters: u32,
        max_decode_bytes: u64,
        max_total_decode_bytes: u64,
    ) -> Self {
        Self {
            max_concurrent_decodes,
            max_waiters,
            max_decode_bytes,
            max_total_decode_bytes,
        }
    }
}

/// Live streaming-decode occupancy, the backpressure signal callers read.
///
/// Every field is a snapshot of one moment, not a reservation. `in_flight` and
/// `waiting` are the current occupancies, the `peak_*` fields are their high
/// water marks since the view was created, and `rejected` counts ceiling
/// refusals. A caller that polls this state can decide to postpone work while
/// `in_flight` equals `limits.max_concurrent_decodes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamPressureStats {
    /// Window decodes currently inflating.
    pub in_flight: u64,
    /// Requests currently waiting on an in-flight window decode.
    pub waiting: u64,
    /// Requests refused by a ceiling since the view was created.
    pub rejected: u64,
    /// Highest value `in_flight` reached.
    pub peak_in_flight: u64,
    /// Highest value `waiting` reached.
    pub peak_waiting: u64,
    /// Bytes authorized for decodes that have not released their permit yet.
    pub in_flight_bytes: u64,
    /// Highest value `in_flight_bytes` reached.
    pub peak_in_flight_bytes: u64,
}

/// The semaphore-like admission state shared by every streaming decode of a view.
///
/// The gate is cloned only by reference: a view owns one gate inside its
/// [`crate::StreamDecodeStats`] source and hands out permits that borrow it, so a
/// permit can never outlive the gate that authorized it.
pub(crate) struct DecodeGate {
    limits: StreamDecodeLimits,
    in_flight: AtomicU64,
    waiting: AtomicU64,
    rejected: AtomicU64,
    peak_in_flight: AtomicU64,
    peak_waiting: AtomicU64,
    in_flight_bytes: AtomicU64,
    peak_in_flight_bytes: AtomicU64,
    total_bytes: AtomicU64,
}

impl DecodeGate {
    /// Creates a gate that enforces `limits`.
    pub(crate) const fn new(limits: StreamDecodeLimits) -> Self {
        Self {
            limits,
            in_flight: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            peak_in_flight: AtomicU64::new(0),
            peak_waiting: AtomicU64::new(0),
            in_flight_bytes: AtomicU64::new(0),
            peak_in_flight_bytes: AtomicU64::new(0),
            total_bytes: AtomicU64::new(0),
        }
    }

    /// Returns the ceilings this gate enforces.
    pub(crate) const fn limits(&self) -> StreamDecodeLimits {
        self.limits
    }

    /// Charges one decode of `bytes` against every ceiling, or refuses it.
    ///
    /// Checks run cheapest first and each one is a compare-and-swap, so the
    /// occupancy counters can never exceed their ceilings even when several
    /// decodes start at once: a losing racer re-reads the counter instead of
    /// trusting a stale check. The cumulative byte budget is charged before the
    /// concurrency slot, so a request that would blow the byte budget never
    /// holds a slot; if the concurrency slot is then refused, the byte charge is
    /// rolled back, leaving every counter exactly as a refused request must.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::ResourceLimit`] naming `stream decode bytes`,
    /// `stream decode total bytes`, or `stream decodes`.
    pub(crate) fn try_authorize(&self, bytes: u64) -> Result<DecodePermit<'_>, ContainerError> {
        let limits = self.limits;
        if bytes > limits.max_decode_bytes {
            return Err(self.reject(ContainerError::ResourceLimit {
                resource: "stream decode bytes",
                requested: bytes,
                limit: limits.max_decode_bytes,
            }));
        }
        let mut observed_total = 0_u64;
        let charged = self
            .total_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |total| {
                let next = total.saturating_add(bytes);
                observed_total = next;
                (next <= limits.max_total_decode_bytes).then_some(next)
            });
        if charged.is_err() {
            return Err(self.reject(ContainerError::ResourceLimit {
                resource: "stream decode total bytes",
                requested: observed_total,
                limit: limits.max_total_decode_bytes,
            }));
        }
        let mut observed_live = 0_u64;
        let admitted = self
            .in_flight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |live| {
                let next = live.saturating_add(1);
                observed_live = next;
                (next <= u64::from(limits.max_concurrent_decodes)).then_some(next)
            });
        if admitted.is_err() {
            self.total_bytes.fetch_sub(bytes, Ordering::AcqRel);
            return Err(self.reject(ContainerError::ResourceLimit {
                resource: "stream decodes",
                requested: observed_live,
                limit: u64::from(limits.max_concurrent_decodes),
            }));
        }
        Self::bump_peak(&self.peak_in_flight, observed_live);
        let live_bytes = self
            .in_flight_bytes
            .fetch_add(bytes, Ordering::AcqRel)
            .saturating_add(bytes);
        Self::bump_peak(&self.peak_in_flight_bytes, live_bytes);
        Ok(DecodePermit { gate: self, bytes })
    }

    /// Registers one request waiting on an in-flight decode, or refuses it.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::ResourceLimit`] naming `stream decode waiters`.
    pub(crate) fn try_wait(&self) -> Result<WaitSlot<'_>, ContainerError> {
        let limits = self.limits;
        let mut observed = 0_u64;
        let admitted = self
            .waiting
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |waiting| {
                let next = waiting.saturating_add(1);
                observed = next;
                (next <= u64::from(limits.max_waiters)).then_some(next)
            });
        if admitted.is_err() {
            return Err(self.reject(ContainerError::ResourceLimit {
                resource: "stream decode waiters",
                requested: observed,
                limit: u64::from(limits.max_waiters),
            }));
        }
        Self::bump_peak(&self.peak_waiting, observed);
        Ok(WaitSlot { gate: self })
    }

    /// Returns the current occupancy snapshot.
    pub(crate) fn snapshot(&self) -> StreamPressureStats {
        StreamPressureStats {
            in_flight: self.in_flight.load(Ordering::Acquire),
            waiting: self.waiting.load(Ordering::Acquire),
            rejected: self.rejected.load(Ordering::Relaxed),
            peak_in_flight: self.peak_in_flight.load(Ordering::Relaxed),
            peak_waiting: self.peak_waiting.load(Ordering::Relaxed),
            in_flight_bytes: self.in_flight_bytes.load(Ordering::Acquire),
            peak_in_flight_bytes: self.peak_in_flight_bytes.load(Ordering::Relaxed),
        }
    }

    /// Records one refusal and returns the error unchanged.
    fn reject(&self, error: ContainerError) -> ContainerError {
        self.rejected.fetch_add(1, Ordering::Relaxed);
        error
    }

    /// Raises `peak` to `value` without lowering it.
    fn bump_peak(peak: &AtomicU64, value: u64) {
        peak.fetch_max(value, Ordering::Relaxed);
    }
}

/// Authorization to run one window decode.
///
/// Dropping the permit releases the concurrency slot and the byte charge, which
/// is why the decode path holds it across the whole decode and lets the scope
/// release it on every exit path, including an error.
pub(crate) struct DecodePermit<'a> {
    gate: &'a DecodeGate,
    bytes: u64,
}

impl Drop for DecodePermit<'_> {
    fn drop(&mut self) {
        self.gate.in_flight.fetch_sub(1, Ordering::AcqRel);
        self.gate
            .in_flight_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Registration of one request waiting on an in-flight window decode.
pub(crate) struct WaitSlot<'a> {
    gate: &'a DecodeGate,
}

impl Drop for WaitSlot<'_> {
    fn drop(&mut self) {
        self.gate.waiting.fetch_sub(1, Ordering::AcqRel);
    }
}
