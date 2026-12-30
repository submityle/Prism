//! Anti-amplification contract for the three small-request/large-response paths.
//!
//! The world network has exactly three paths where a tiny authenticated request
//! can trigger a much larger response:
//!
//! * [`ResponseClass::Resync`] — an 18-byte `PWR1`/`PWT1` resync request can ask
//!   for a complete snapshot of the replicated set.
//! * [`ResponseClass::ChunkRetransmit`] — a lost-chunk report re-sends a chunk.
//! * [`ResponseClass::AoiFullSnapshot`] — a first contact or an unknown state
//!   answers with a base-zero AOI projection.
//!
//! Left unchecked, each of those lets a spoofed or replayed request multiply
//! attacker bytes into server bytes. This module bounds the multiplication with
//! a single explicit rule:
//!
//! ```text
//! response_bytes <= inbound_bytes * numerator / denominator
//! ```
//!
//! measured cumulatively per connection, additionally capped by a per-request
//! burst ceiling and a per-tick ceiling. Inbound bytes are the bytes the peer
//! actually authenticated to this endpoint, so the ratio is a real cost ratio:
//! to earn a 64 KiB snapshot at a ratio of 8 the peer must already have sent
//! 8 KiB of its own traffic. Replies to a *fresh* peer are therefore paced over
//! several ticks instead of being handed out in one burst.
//!
//! # Refusal is an error, not a truncation
//!
//! An over-budget response is refused as a whole and reported as
//! [`AmplificationError::Refused`]; the guard never returns a shortened frame.
//! The replicated bodies are checksummed as complete messages and
//! [`crate::delta_common::ChunkBuffer`] only ever assembles a whole body, so a
//! truncated reply is not representable on the wire — it would have to be
//! re-chunked into a new, shorter message, i.e. a different protocol message.
//! Refusing keeps the invariant "what was sent is the message the peer assembles
//! or nothing at all", and liveness is preserved because a refusal consumes no
//! credit: the caller retries on the next tick, by which time the peer's own
//! inbound traffic has earned the missing credit.
//!
//! Every refusal is counted by reason and by class so a host can diagnose
//! abuse without reading logs from the hot path.
//!
//! # Determinism
//!
//! The guard is a pure state machine over `(tick, inbound_bytes, class, bytes)`.
//! It reads no clock, allocates nothing, and has no `std` dependency, so two
//! runs over the same operations produce the same counters bit for bit.

use core::fmt;

/// One request→response path whose response may be much larger than its request.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ResponseClass {
    /// A full snapshot produced in answer to a resync request.
    Resync,
    /// A retransmission of one chunk the peer reported missing.
    ChunkRetransmit,
    /// A base-zero full AOI projection for a peer whose state is unknown.
    AoiFullSnapshot,
}

impl ResponseClass {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resync => "resync",
            Self::ChunkRetransmit => "chunk_retransmit",
            Self::AoiFullSnapshot => "aoi_full_snapshot",
        }
    }

    /// Returns the dense index used by the per-class counter array.
    pub const fn index(self) -> usize {
        match self {
            Self::Resync => 0,
            Self::ChunkRetransmit => 1,
            Self::AoiFullSnapshot => 2,
        }
    }

    /// Number of distinct classes.
    pub const COUNT: usize = 3;
}

/// Why an [`AmplificationPolicy`] cannot be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AmplificationPolicyError {
    /// A zero numerator would forbid every response.
    ZeroNumerator,
    /// A zero denominator cannot express a ratio.
    ZeroDenominator,
    /// A zero burst ceiling would forbid every response.
    ZeroBurstCeiling,
    /// A zero tick ceiling would forbid every response.
    ZeroTickCeiling,
    /// The burst ceiling is above the tick ceiling, so it can never bind.
    BurstAboveTick {
        /// Configured burst ceiling in bytes.
        burst: usize,
        /// Configured tick ceiling in bytes.
        tick: usize,
    },
}

impl fmt::Display for AmplificationPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroNumerator => f.write_str("amplification numerator must be non-zero"),
            Self::ZeroDenominator => f.write_str("amplification denominator must be non-zero"),
            Self::ZeroBurstCeiling => f.write_str("amplification burst ceiling must be non-zero"),
            Self::ZeroTickCeiling => f.write_str("amplification tick ceiling must be non-zero"),
            Self::BurstAboveTick { burst, tick } => write!(
                f,
                "amplification burst ceiling {burst} exceeds tick ceiling {tick}"
            ),
        }
    }
}

impl core::error::Error for AmplificationPolicyError {}

/// The ratio rule, the per-request burst ceiling, and the per-tick ceiling.
///
/// The ratio is expressed as `numerator / denominator` so a host can pick a
/// fractional budget (for example 3/2) without floating point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmplificationPolicy {
    numerator: u32,
    denominator: u32,
    burst_ceiling_bytes: usize,
    tick_ceiling_bytes: usize,
}

impl AmplificationPolicy {
    /// Default policy for resync snapshots: 32:1, 8 KiB burst, 64 KiB per tick.
    ///
    /// A resync request is 18 bytes and a residency or scene-tree snapshot is
    /// chunked, so the burst ceiling is one maximal transport frame and the tick
    /// ceiling is the default replication budget.
    pub const DEFAULT_RESYNC: Self = Self::new(32, 1, 8 * 1024, 64 * 1024);

    /// Default policy for chunk retransmission: 8:1, 2 KiB burst, 32 KiB per tick.
    ///
    /// One retransmitted chunk can be at most one frame, and a peer that lost
    /// many chunks can ask again on the next tick.
    pub const DEFAULT_RETRANSMIT: Self = Self::new(8, 1, 2 * 1024, 32 * 1024);

    /// Default policy for a base-zero AOI snapshot: 16:1, 8 KiB burst, 64 KiB per tick.
    pub const DEFAULT_AOI_SNAPSHOT: Self = Self::new(16, 1, 8 * 1024, 64 * 1024);

    /// Creates a policy from its ratio and its two ceilings.
    pub const fn new(
        numerator: u32,
        denominator: u32,
        burst_ceiling_bytes: usize,
        tick_ceiling_bytes: usize,
    ) -> Self {
        Self {
            numerator,
            denominator,
            burst_ceiling_bytes,
            tick_ceiling_bytes,
        }
    }

    /// Returns the policy this crate recommends for `class`.
    pub const fn recommended(class: ResponseClass) -> Self {
        match class {
            ResponseClass::Resync => Self::DEFAULT_RESYNC,
            ResponseClass::ChunkRetransmit => Self::DEFAULT_RETRANSMIT,
            ResponseClass::AoiFullSnapshot => Self::DEFAULT_AOI_SNAPSHOT,
        }
    }

    /// Ratio numerator.
    pub const fn numerator(&self) -> u32 {
        self.numerator
    }

    /// Ratio denominator.
    pub const fn denominator(&self) -> u32 {
        self.denominator
    }

    /// Largest response, in bytes, one request may trigger.
    pub const fn burst_ceiling_bytes(&self) -> usize {
        self.burst_ceiling_bytes
    }

    /// Largest response, in bytes, one connection may trigger per tick.
    pub const fn tick_ceiling_bytes(&self) -> usize {
        self.tick_ceiling_bytes
    }

    /// Validates the policy before any traffic is admitted.
    ///
    /// # Errors
    ///
    /// Returns the specific [`AmplificationPolicyError`] for a zero dimension or
    /// a burst ceiling that can never bind.
    pub const fn validate(&self) -> Result<(), AmplificationPolicyError> {
        if self.numerator == 0 {
            return Err(AmplificationPolicyError::ZeroNumerator);
        }
        if self.denominator == 0 {
            return Err(AmplificationPolicyError::ZeroDenominator);
        }
        if self.burst_ceiling_bytes == 0 {
            return Err(AmplificationPolicyError::ZeroBurstCeiling);
        }
        if self.tick_ceiling_bytes == 0 {
            return Err(AmplificationPolicyError::ZeroTickCeiling);
        }
        if self.burst_ceiling_bytes > self.tick_ceiling_bytes {
            return Err(AmplificationPolicyError::BurstAboveTick {
                burst: self.burst_ceiling_bytes,
                tick: self.tick_ceiling_bytes,
            });
        }
        Ok(())
    }

    /// Returns the response credit `inbound_bytes` earns, saturating at [`usize::MAX`].
    pub fn credit_for(&self, inbound_bytes: u64) -> usize {
        if self.denominator == 0 {
            return 0;
        }
        let scaled = u128::from(inbound_bytes).saturating_mul(u128::from(self.numerator))
            / u128::from(self.denominator);
        usize::try_from(scaled.min(u128::from(u64::MAX))).unwrap_or(usize::MAX)
    }
}

/// Why a response was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AmplificationRefusal {
    /// The reply would exceed the ratio credit the peer earned.
    Credit,
    /// The reply would exceed the per-request burst ceiling.
    Burst,
    /// The reply would exceed the per-tick ceiling.
    TickCeiling,
}

impl AmplificationRefusal {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Credit => "credit",
            Self::Burst => "burst",
            Self::TickCeiling => "tick_ceiling",
        }
    }
}

/// Failure raised by the anti-amplification guard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AmplificationError {
    /// The policy is unusable.
    Policy(AmplificationPolicyError),
    /// The tick counter went backwards; the guard was left unchanged.
    TickNotMonotonic {
        /// Last tick observed.
        base: u64,
        /// Rejected tick.
        tick: u64,
    },
    /// The response was refused as a whole; nothing was reserved.
    Refused {
        /// Path the response belongs to.
        class: ResponseClass,
        /// Bytes the caller tried to send.
        attempted: usize,
        /// Bytes the guard would allow right now.
        allowed: usize,
        /// Which ceiling produced the refusal.
        reason: AmplificationRefusal,
    },
}

impl fmt::Display for AmplificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Policy(error) => write!(f, "invalid amplification policy: {error}"),
            Self::TickNotMonotonic { base, tick } => {
                write!(f, "amplification tick {tick} does not follow {base}")
            }
            Self::Refused {
                class,
                attempted,
                allowed,
                reason,
            } => write!(
                f,
                "{} response of {attempted} bytes refused (allowed {allowed}, reason {})",
                class.as_str(),
                reason.as_str()
            ),
        }
    }
}

impl core::error::Error for AmplificationError {}

/// Observable counters for one connection's anti-amplification state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AmplificationStats {
    requests: u64,
    request_bytes: u64,
    responses: u64,
    response_bytes: u64,
    rejected_credit: u64,
    rejected_burst: u64,
    rejected_tick_ceiling: u64,
    rejected_by_class: [u64; ResponseClass::COUNT],
    peak_ratio_basis_points: u32,
}

impl AmplificationStats {
    /// The zero counter set, usable in `const` contexts.
    pub const EMPTY: Self = Self {
        requests: 0,
        request_bytes: 0,
        responses: 0,
        response_bytes: 0,
        rejected_credit: 0,
        rejected_burst: 0,
        rejected_tick_ceiling: 0,
        rejected_by_class: [0; ResponseClass::COUNT],
        peak_ratio_basis_points: 0,
    };

    /// Requests observed, including refused ones.
    pub const fn requests(&self) -> u64 {
        self.requests
    }

    /// Bytes of request traffic observed.
    pub const fn request_bytes(&self) -> u64 {
        self.request_bytes
    }

    /// Responses admitted.
    pub const fn responses(&self) -> u64 {
        self.responses
    }

    /// Bytes of response traffic admitted.
    pub const fn response_bytes(&self) -> u64 {
        self.response_bytes
    }

    /// Responses refused for exceeding the ratio credit.
    pub const fn rejected_credit(&self) -> u64 {
        self.rejected_credit
    }

    /// Responses refused for exceeding the per-request burst ceiling.
    pub const fn rejected_burst(&self) -> u64 {
        self.rejected_burst
    }

    /// Responses refused for exceeding the per-tick ceiling.
    pub const fn rejected_tick_ceiling(&self) -> u64 {
        self.rejected_tick_ceiling
    }

    /// Refusals for one class, in [`ResponseClass::index`] order.
    pub const fn rejected_for(&self, class: ResponseClass) -> u64 {
        self.rejected_by_class[class.index()]
    }

    /// Total refusals across every reason.
    pub const fn rejected(&self) -> u64 {
        self.rejected_credit + self.rejected_burst + self.rejected_tick_ceiling
    }

    /// Highest observed `response_bytes / request_bytes` ratio in basis points.
    pub const fn peak_ratio_basis_points(&self) -> u32 {
        self.peak_ratio_basis_points
    }
}

/// Per-connection anti-amplification state machine.
///
/// Every [`ResponseClass`] keeps its own credit, burst, and tick usage, so a
/// retransmission cannot spend the resync allowance and a resync cannot spend
/// the AOI snapshot allowance. Inbound bytes are credited once and shared across
/// classes: they measure the peer's real cost, not a per-class permission.
#[derive(Clone, Debug)]
pub struct AmplificationGuard {
    policies: [AmplificationPolicy; ResponseClass::COUNT],
    tick: u64,
    /// Request bytes credited to each class.
    ///
    /// Credit is per class on purpose: a single resync request must not fund a
    /// retransmit and a full snapshot as well, otherwise the effective ratio
    /// would be `COUNT` times the configured one.
    inbound_bytes: [u64; ResponseClass::COUNT],
    response_bytes: [u64; ResponseClass::COUNT],
    tick_response_bytes: [u64; ResponseClass::COUNT],
    burst_response_bytes: [u64; ResponseClass::COUNT],
    stats: AmplificationStats,
}

impl AmplificationGuard {
    /// Creates a guard whose classes all share `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`AmplificationError::Policy`] when `policy` is unusable.
    pub const fn new(policy: AmplificationPolicy) -> Result<Self, AmplificationError> {
        if let Err(error) = policy.validate() {
            return Err(AmplificationError::Policy(error));
        }
        Ok(Self::same_policy(policy))
    }

    /// Creates a guard with one policy per [`ResponseClass`].
    ///
    /// # Errors
    ///
    /// Returns [`AmplificationError::Policy`] for the first unusable policy, in
    /// [`ResponseClass::index`] order.
    pub fn new_per_class(
        policies: [AmplificationPolicy; ResponseClass::COUNT],
    ) -> Result<Self, AmplificationError> {
        for policy in policies {
            policy.validate().map_err(AmplificationError::Policy)?;
        }
        Ok(Self {
            policies,
            tick: 0,
            inbound_bytes: [0; ResponseClass::COUNT],
            response_bytes: [0; ResponseClass::COUNT],
            tick_response_bytes: [0; ResponseClass::COUNT],
            burst_response_bytes: [0; ResponseClass::COUNT],
            stats: AmplificationStats::EMPTY,
        })
    }

    const fn same_policy(policy: AmplificationPolicy) -> Self {
        Self {
            policies: [policy; ResponseClass::COUNT],
            tick: 0,
            inbound_bytes: [0; ResponseClass::COUNT],
            response_bytes: [0; ResponseClass::COUNT],
            tick_response_bytes: [0; ResponseClass::COUNT],
            burst_response_bytes: [0; ResponseClass::COUNT],
            stats: AmplificationStats::EMPTY,
        }
    }

    /// Returns the policy used by `class`.
    pub const fn policy(&self, class: ResponseClass) -> AmplificationPolicy {
        self.policies[class.index()]
    }

    /// Returns the current tick.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the counters observed so far.
    pub const fn stats(&self) -> AmplificationStats {
        self.stats
    }

    /// Returns the total inbound bytes credited so far.
    pub const fn inbound_bytes(&self) -> u64 {
        self.inbound_bytes[0] + self.inbound_bytes[1] + self.inbound_bytes[2]
    }

    /// Returns the total response bytes admitted so far, across all classes.
    pub const fn response_bytes(&self) -> u64 {
        self.response_bytes[0] + self.response_bytes[1] + self.response_bytes[2]
    }

    /// Returns the response bytes admitted for `class`.
    pub const fn class_response_bytes(&self, class: ResponseClass) -> u64 {
        self.response_bytes[class.index()]
    }

    /// Advances to `tick`, clearing the per-tick and per-burst ceilings.
    ///
    /// # Errors
    ///
    /// Returns [`AmplificationError::TickNotMonotonic`] without changing any
    /// counter when `tick` does not advance the guard.
    pub fn begin_tick(&mut self, tick: u64) -> Result<(), AmplificationError> {
        if tick <= self.tick {
            return Err(AmplificationError::TickNotMonotonic {
                base: self.tick,
                tick,
            });
        }
        self.tick = tick;
        self.tick_response_bytes = [0; ResponseClass::COUNT];
        self.burst_response_bytes = [0; ResponseClass::COUNT];
        Ok(())
    }

    /// Records one request of `class` and returns the bytes it may be answered with.
    ///
    /// The returned allowance is what a single reply may use right now; it
    /// already accounts for the ratio credit, the per-request burst ceiling, and
    /// the per-tick ceiling of `class`.
    ///
    /// # Errors
    ///
    /// This cannot fail; the [`Result`] keeps the call site uniform.
    pub fn note_request(
        &mut self,
        class: ResponseClass,
        request_bytes: usize,
    ) -> Result<usize, AmplificationError> {
        self.inbound_bytes[class.index()] = self.inbound_bytes[class.index()]
            .saturating_add(u64::try_from(request_bytes).unwrap_or(u64::MAX));
        self.stats.requests = self.stats.requests.saturating_add(1);
        self.stats.request_bytes = self
            .stats
            .request_bytes
            .saturating_add(u64::try_from(request_bytes).unwrap_or(u64::MAX));
        // A new request opens a new burst window for its class.
        self.burst_response_bytes[class.index()] = 0;
        Ok(self.remaining(class))
    }

    /// Returns the remaining credit, burst, and tick headroom of `class`.
    fn headroom(&self, class: ResponseClass) -> (usize, usize, usize) {
        let index = class.index();
        let policy = self.policies[index];
        let credit = policy.credit_for(self.inbound_bytes[index]);
        let credit_remaining = credit
            .saturating_sub(usize::try_from(self.response_bytes[index]).unwrap_or(usize::MAX));
        let burst_remaining = policy.burst_ceiling_bytes().saturating_sub(
            usize::try_from(self.burst_response_bytes[index]).unwrap_or(usize::MAX),
        );
        let tick_remaining = policy
            .tick_ceiling_bytes()
            .saturating_sub(usize::try_from(self.tick_response_bytes[index]).unwrap_or(usize::MAX));
        (credit_remaining, burst_remaining, tick_remaining)
    }

    /// Returns how many response bytes of `class` the guard would admit right now.
    pub fn remaining(&self, class: ResponseClass) -> usize {
        let (credit, burst, tick) = self.headroom(class);
        credit.min(burst).min(tick)
    }

    /// Returns whether `response_bytes` of `class` would be admitted, deciding nothing.
    ///
    /// Use this to validate a reply before spending a rate-limit allowance on it.
    /// Unlike [`AmplificationGuard::admit`], a refusal here is not counted, so a
    /// caller that decides not to send the reply does not inflate the abuse
    /// counters.
    ///
    /// # Errors
    ///
    /// Returns [`AmplificationError::Refused`] when a ceiling of `class` binds.
    pub fn check(
        &self,
        class: ResponseClass,
        response_bytes: usize,
    ) -> Result<(), AmplificationError> {
        let (credit, burst, tick) = self.headroom(class);
        let allowed = credit.min(burst).min(tick);
        if response_bytes > allowed {
            return Err(AmplificationError::Refused {
                class,
                attempted: response_bytes,
                allowed,
                reason: refusal_reason(response_bytes, credit, burst),
            });
        }
        Ok(())
    }

    /// Admits `response_bytes` of `class`, or refuses the whole reply.
    ///
    /// # Errors
    ///
    /// Returns [`AmplificationError::Refused`] with the binding ceiling and
    /// leaves every counter unchanged.
    pub fn admit(
        &mut self,
        class: ResponseClass,
        response_bytes: usize,
    ) -> Result<(), AmplificationError> {
        let (credit, burst, tick) = self.headroom(class);
        let allowed = credit.min(burst).min(tick);
        if response_bytes > allowed {
            let reason = refusal_reason(response_bytes, credit, burst);
            self.record_refusal(class, reason);
            return Err(AmplificationError::Refused {
                class,
                attempted: response_bytes,
                allowed,
                reason,
            });
        }
        let index = class.index();
        let admitted = u64::try_from(response_bytes).unwrap_or(u64::MAX);
        self.response_bytes[index] = self.response_bytes[index].saturating_add(admitted);
        self.tick_response_bytes[index] = self.tick_response_bytes[index].saturating_add(admitted);
        self.burst_response_bytes[index] =
            self.burst_response_bytes[index].saturating_add(admitted);
        self.stats.responses = self.stats.responses.saturating_add(1);
        self.stats.response_bytes = self.stats.response_bytes.saturating_add(admitted);
        self.stats.peak_ratio_basis_points = self.stats.peak_ratio_basis_points.max(
            ratio_basis_points(self.response_bytes(), self.stats.request_bytes),
        );
        Ok(())
    }

    fn record_refusal(&mut self, class: ResponseClass, reason: AmplificationRefusal) {
        match reason {
            AmplificationRefusal::Credit => {
                self.stats.rejected_credit = self.stats.rejected_credit.saturating_add(1);
            }
            AmplificationRefusal::Burst => {
                self.stats.rejected_burst = self.stats.rejected_burst.saturating_add(1);
            }
            AmplificationRefusal::TickCeiling => {
                self.stats.rejected_tick_ceiling =
                    self.stats.rejected_tick_ceiling.saturating_add(1);
            }
        }
        self.stats.rejected_by_class[class.index()] =
            self.stats.rejected_by_class[class.index()].saturating_add(1);
    }
}

/// Returns the first ceiling that binds, in credit → burst → tick order.
const fn refusal_reason(
    response_bytes: usize,
    credit_remaining: usize,
    burst_remaining: usize,
) -> AmplificationRefusal {
    if response_bytes > credit_remaining {
        AmplificationRefusal::Credit
    } else if response_bytes > burst_remaining {
        AmplificationRefusal::Burst
    } else {
        AmplificationRefusal::TickCeiling
    }
}

/// Returns `part / whole` in basis points, saturating and treating a zero whole as `u32::MAX`.
fn ratio_basis_points(part: u64, whole: u64) -> u32 {
    if whole == 0 {
        return if part == 0 { 0 } else { u32::MAX };
    }
    let scaled = u128::from(part).saturating_mul(10_000) / u128::from(whole);
    u32::try_from(scaled.min(u128::from(u32::MAX))).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[path = "../text/unit/amplification_tests.rs"]
mod amplification_tests;
