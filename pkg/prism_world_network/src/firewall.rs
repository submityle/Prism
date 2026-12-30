//! One gate that applies the amplification, rate, and admission contracts.
//!
//! [`ReplicationFirewall`] is the only object a host needs to arm on a
//! replication path. It owns
//!
//! * one [`AssemblyLedger`] for the four connection budgets,
//! * one [`RateLimiter`] for the per-connection and global tick ceilings,
//! * one [`AmplificationGuard`] per connection for the per-class reply ratio,
//!
//! and it applies them in a fixed order so the outcome does not depend on which
//! check happens first:
//!
//! 1. **Amplification feasibility** — [`AmplificationGuard::check`] decides
//!    whether the reply could be sent at all. It consumes nothing, so a reply
//!    that is going to be dropped for rate reasons never inflates the abuse
//!    counters.
//! 2. **Rate** — the tick quota is admitted or dropped. A drop returns
//!    [`FirewallVerdict::Drop`], which is a declared policy, not an error.
//! 3. **Amplification commit** — the credit is spent and the reply is counted.
//!
//! Because step 1 is non-consuming and step 2 is checked before step 3, a
//! dropped reply costs no amplification credit, and a refused reply costs no
//! rate allowance. Both properties are tested.
//!
//! # Two refusal styles, on purpose
//!
//! * Amplification over-budget is an **error** ([`FirewallError::Amplification`]):
//!   the reply cannot be truncated (see [`crate::amplification`]) so the host
//!   must not send anything.
//! * Rate over-budget is a **drop verdict** ([`FirewallVerdict::Drop`]) whose
//!   `requires_resync()` is `true`: the host still holds the state change, but
//!   it must tell the connection it fell behind, so the peer converges through a
//!   bounded resync instead of waiting for a frame that was thrown away.
//!
//! # Determinism
//!
//! All three components key their state by [`SessionId`] in a `BTreeMap` and
//! advance on explicit ticks. Two runs over the same call sequence produce the
//! same verdicts, the same counters, and the same bytes.

use alloc::collections::BTreeMap;
use core::fmt;

use crate::admission::{AdmissionError, AssemblyLedger, ConnectionBudget};
use crate::amplification::{
    AmplificationError, AmplificationGuard, AmplificationPolicy, AmplificationStats, ResponseClass,
};
use crate::rate_limit::{
    ConnectionRateStats, OverLimitAction, RateField, RateLimitError, RateLimitPolicy,
    RateLimitStats, RateScope, TickQuota, OVER_LIMIT_ACTION,
};
use crate::session::SessionId;

/// Outcome of one admission attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FirewallVerdict {
    /// The traffic may be sent.
    Admit,
    /// The traffic was dropped by the declared over-limit policy.
    ///
    /// The caller must reset the connection's published baseline (see
    /// [`ConnectionReplication::mark_unknown`](crate::bandwidth::ConnectionReplication::mark_unknown))
    /// so the peer converges through the next resync instead of silently
    /// missing state.
    Drop {
        /// Which ceiling dropped the traffic.
        scope: RateScope,
        /// Which dimension dropped the traffic.
        field: RateField,
    },
}

impl FirewallVerdict {
    /// Returns whether the traffic was admitted.
    pub const fn admitted(&self) -> bool {
        matches!(self, Self::Admit)
    }

    /// Returns whether the caller must mark the connection unknown.
    pub const fn requires_resync(&self) -> bool {
        matches!(self, Self::Drop { .. })
    }

    /// Returns which ceiling dropped the traffic, if any.
    pub const fn drop_reason(&self) -> Option<(RateScope, RateField)> {
        match self {
            Self::Admit => None,
            Self::Drop { scope, field } => Some((*scope, *field)),
        }
    }
}

/// Failure raised by the firewall.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FirewallError {
    /// The connection-budget layer refused the operation.
    Admission(AdmissionError),
    /// The rate-limit layer refused the operation for a structural reason.
    Rate(RateLimitError),
    /// The amplification layer refused the reply.
    Amplification(AmplificationError),
    /// The connection has no anti-amplification guard.
    UnknownConnection(SessionId),
    /// The tick counter went backwards; the firewall was left unchanged.
    TickNotMonotonic {
        /// Last tick observed.
        base: u64,
        /// Rejected tick.
        tick: u64,
    },
}

impl fmt::Display for FirewallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Admission(error) => write!(f, "admission: {error}"),
            Self::Rate(error) => write!(f, "rate: {error}"),
            Self::Amplification(error) => write!(f, "amplification: {error}"),
            Self::UnknownConnection(id) => write!(f, "connection {} has no guard", id.0),
            Self::TickNotMonotonic { base, tick } => {
                write!(f, "firewall tick {tick} does not follow {base}")
            }
        }
    }
}

impl core::error::Error for FirewallError {}

impl From<AdmissionError> for FirewallError {
    fn from(error: AdmissionError) -> Self {
        Self::Admission(error)
    }
}

impl From<RateLimitError> for FirewallError {
    fn from(error: RateLimitError) -> Self {
        Self::Rate(error)
    }
}

impl From<AmplificationError> for FirewallError {
    fn from(error: AmplificationError) -> Self {
        Self::Amplification(error)
    }
}

/// Aggregate counters of the whole firewall.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FirewallStats {
    opened: u64,
    closed: u64,
    ticks: u64,
    admitted_frames: u64,
    admitted_bytes: u64,
    dropped: u64,
    dropped_by_scope: [[u64; 3]; 2],
    amplification_refusals: u64,
    resync_required: u64,
}

impl FirewallStats {
    /// Connections opened.
    pub const fn opened(&self) -> u64 {
        self.opened
    }

    /// Connections closed.
    pub const fn closed(&self) -> u64 {
        self.closed
    }

    /// Ticks advanced.
    pub const fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Frames admitted.
    pub const fn admitted_frames(&self) -> u64 {
        self.admitted_frames
    }

    /// Bytes admitted.
    pub const fn admitted_bytes(&self) -> u64 {
        self.admitted_bytes
    }

    /// Frames dropped by the over-limit policy.
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Drops attributed to `(scope, field)`.
    pub const fn dropped_by(&self, scope: RateScope, field: RateField) -> u64 {
        self.dropped_by_scope[scope_index(scope)][rate_field_index(field)]
    }

    /// Replies refused by the amplification layer.
    pub const fn amplification_refusals(&self) -> u64 {
        self.amplification_refusals
    }

    /// Connections the host was told to mark unknown.
    pub const fn resync_required(&self) -> u64 {
        self.resync_required
    }
}

const fn scope_index(scope: RateScope) -> usize {
    match scope {
        RateScope::Connection => 0,
        RateScope::Global => 1,
    }
}

const fn rate_field_index(field: RateField) -> usize {
    match field {
        RateField::Bytes => 0,
        RateField::Frames => 1,
        RateField::Chunks => 2,
    }
}

/// Applies the amplification, rate, and admission contracts to every connection.
#[derive(Clone, Debug)]
pub struct ReplicationFirewall {
    ledger: AssemblyLedger,
    limiter: crate::rate_limit::RateLimiter,
    policies: [AmplificationPolicy; ResponseClass::COUNT],
    guards: BTreeMap<SessionId, AmplificationGuard>,
    stats: FirewallStats,
}

impl ReplicationFirewall {
    /// Creates a firewall with the recommended amplification policies.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError`] when the connection budget or the rate policy is
    /// unusable.
    pub fn new(
        budget: ConnectionBudget,
        rate_policy: RateLimitPolicy,
    ) -> Result<Self, FirewallError> {
        let ledger = AssemblyLedger::new(budget)?;
        let limiter = crate::rate_limit::RateLimiter::new(rate_policy)?;
        Ok(Self {
            ledger,
            limiter,
            policies: [
                AmplificationPolicy::recommended(ResponseClass::Resync),
                AmplificationPolicy::recommended(ResponseClass::ChunkRetransmit),
                AmplificationPolicy::recommended(ResponseClass::AoiFullSnapshot),
            ],
            guards: BTreeMap::new(),
            stats: FirewallStats::default(),
        })
    }

    /// Creates a firewall with explicit per-class amplification policies.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError`] when any component policy is unusable.
    pub fn with_policies(
        budget: ConnectionBudget,
        rate_policy: RateLimitPolicy,
        policies: [AmplificationPolicy; ResponseClass::COUNT],
    ) -> Result<Self, FirewallError> {
        let mut firewall = Self::new(budget, rate_policy)?;
        for policy in policies {
            policy
                .validate()
                .map_err(|error| FirewallError::Amplification(AmplificationError::Policy(error)))?;
        }
        firewall.policies = policies;
        Ok(firewall)
    }

    /// Returns the connection budget.
    pub const fn budget(&self) -> ConnectionBudget {
        self.ledger.budget()
    }

    /// Returns the rate policy.
    pub const fn rate_policy(&self) -> RateLimitPolicy {
        self.limiter.policy()
    }

    /// Returns the declared over-limit policy.
    pub const fn over_limit_action(&self) -> OverLimitAction {
        OVER_LIMIT_ACTION
    }

    /// Returns the amplification policy of `class`.
    pub const fn amplification_policy(&self, class: ResponseClass) -> AmplificationPolicy {
        self.policies[class.index()]
    }

    /// Returns the aggregate counters.
    pub const fn stats(&self) -> FirewallStats {
        self.stats
    }

    /// Returns the admission ledger.
    pub const fn ledger(&self) -> &AssemblyLedger {
        &self.ledger
    }

    /// Returns the rate limiter.
    pub const fn limiter(&self) -> &crate::rate_limit::RateLimiter {
        &self.limiter
    }

    /// Returns one connection's anti-amplification guard.
    pub fn guard(&self, id: SessionId) -> Option<&AmplificationGuard> {
        self.guards.get(&id)
    }

    /// Returns one connection's amplification counters.
    pub fn amplification_stats(&self, id: SessionId) -> Option<AmplificationStats> {
        self.guards.get(&id).map(AmplificationGuard::stats)
    }

    /// Returns one connection's rate counters.
    pub fn rate_stats(&self, id: SessionId) -> Option<ConnectionRateStats> {
        self.limiter.connection_stats(id)
    }

    /// Returns the rate limiter counters.
    pub const fn rate_limit_stats(&self) -> RateLimitStats {
        self.limiter.stats()
    }

    /// Opens a connection, arming all three layers.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::Admission`] when the connection budget is
    /// exhausted, and rolls back the partially opened state.
    pub fn open(&mut self, id: SessionId) -> Result<(), FirewallError> {
        self.ledger.register(id)?;
        if let Err(error) = self.limiter.register(id) {
            self.ledger.unregister(id);
            return Err(FirewallError::Rate(error));
        }
        let guard = AmplificationGuard::new_per_class(self.policies)?;
        self.guards.insert(id, guard);
        self.stats.opened = self.stats.opened.saturating_add(1);
        Ok(())
    }

    /// Closes a connection, releasing every reservation it holds.
    ///
    /// Returns whether the connection was open.
    pub fn close(&mut self, id: SessionId) -> bool {
        let had_guard = self.guards.remove(&id).is_some();
        let had_ledger = self.ledger.unregister(id);
        let had_limiter = self.limiter.unregister(id);
        if had_guard || had_ledger || had_limiter {
            self.stats.closed = self.stats.closed.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Advances the firewall to `tick`, clearing every per-tick counter.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError`] and leaves the firewall unchanged when `tick`
    /// does not advance.
    pub fn begin_tick(&mut self, tick: u64) -> Result<(), FirewallError> {
        if tick <= self.stats.ticks {
            return Err(FirewallError::TickNotMonotonic {
                base: self.stats.ticks,
                tick,
            });
        }
        self.limiter.begin_tick(tick)?;
        for guard in self.guards.values_mut() {
            guard.begin_tick(tick)?;
        }
        self.stats.ticks = tick;
        Ok(())
    }

    /// Records one request of `class` and returns the bytes it may be answered with.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::UnknownConnection`] for a connection that is not
    /// open.
    pub fn note_request(
        &mut self,
        id: SessionId,
        class: ResponseClass,
        request_bytes: usize,
    ) -> Result<usize, FirewallError> {
        let Some(guard) = self.guards.get_mut(&id) else {
            return Err(FirewallError::UnknownConnection(id));
        };
        Ok(guard.note_request(class, request_bytes)?)
    }

    /// Admits one response of `class`, or refuses it as a whole.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::Amplification`] when the reply exceeds the ratio,
    /// the burst ceiling, or the tick ceiling.
    pub fn admit_response(
        &mut self,
        id: SessionId,
        class: ResponseClass,
        response_bytes: usize,
    ) -> Result<(), FirewallError> {
        let Some(guard) = self.guards.get_mut(&id) else {
            return Err(FirewallError::UnknownConnection(id));
        };
        match guard.admit(class, response_bytes) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.stats.amplification_refusals =
                    self.stats.amplification_refusals.saturating_add(1);
                Err(FirewallError::Amplification(error))
            }
        }
    }

    /// Admits `cost` of frame traffic against the rate ceilings.
    ///
    /// Over-limit traffic is dropped per [`OVER_LIMIT_ACTION`] and returned as a
    /// verdict, not as an error.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::Rate`] only for structural problems such as an
    /// unregistered connection.
    pub fn admit_frame(
        &mut self,
        id: SessionId,
        cost: TickQuota,
    ) -> Result<FirewallVerdict, FirewallError> {
        match self.limiter.admit(id, cost) {
            Ok(()) => {
                self.stats.admitted_frames = self
                    .stats
                    .admitted_frames
                    .saturating_add(u64::try_from(cost.frames()).unwrap_or(u64::MAX));
                self.stats.admitted_bytes = self
                    .stats
                    .admitted_bytes
                    .saturating_add(u64::try_from(cost.bytes()).unwrap_or(u64::MAX));
                Ok(FirewallVerdict::Admit)
            }
            Err(RateLimitError::ConnectionLimit { field, .. }) => {
                self.record_drop(RateScope::Connection, field);
                Ok(FirewallVerdict::Drop {
                    scope: RateScope::Connection,
                    field,
                })
            }
            Err(RateLimitError::GlobalLimit { field, .. }) => {
                self.record_drop(RateScope::Global, field);
                Ok(FirewallVerdict::Drop {
                    scope: RateScope::Global,
                    field,
                })
            }
            Err(error) => Err(FirewallError::Rate(error)),
        }
    }

    /// Admits a whole replication plan of `class` in one step.
    ///
    /// The three layers are applied in the documented order: amplification
    /// feasibility, then rate, then the amplification commit. A rate drop
    /// consumes no amplification credit, and an amplification refusal consumes no
    /// rate allowance.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::Amplification`] when the plan cannot be sent at
    /// all, and [`FirewallError::UnknownConnection`] when `id` is not open.
    pub fn admit_plan(
        &mut self,
        id: SessionId,
        class: ResponseClass,
        bytes: usize,
        frames: usize,
        chunks: usize,
    ) -> Result<FirewallVerdict, FirewallError> {
        // The feasibility check is non-consuming, but a refusal is still an
        // observable refusal, so it is counted before unwinding.
        let checked = match self.guards.get(&id) {
            Some(guard) => guard.check(class, bytes),
            None => return Err(FirewallError::UnknownConnection(id)),
        };
        if let Err(error) = checked {
            self.stats.amplification_refusals = self.stats.amplification_refusals.saturating_add(1);
            return Err(FirewallError::Amplification(error));
        }
        let verdict = self.admit_frame(id, TickQuota::new(bytes, frames, chunks))?;
        if verdict.admitted() {
            let Some(guard) = self.guards.get_mut(&id) else {
                return Err(FirewallError::UnknownConnection(id));
            };
            if let Err(error) = guard.admit(class, bytes) {
                self.stats.amplification_refusals =
                    self.stats.amplification_refusals.saturating_add(1);
                return Err(FirewallError::Amplification(error));
            }
        }
        Ok(verdict)
    }

    /// Reserves one in-flight chunk for `id`.
    ///
    /// # Errors
    ///
    /// Returns [`FirewallError::Admission`] naming the binding level.
    pub fn reserve_chunk(&mut self, id: SessionId, bytes: usize) -> Result<(), FirewallError> {
        self.ledger.reserve_chunk(id, bytes)?;
        if !self.guards.contains_key(&id) {
            self.ledger.release_chunk(id, bytes);
            return Err(FirewallError::UnknownConnection(id));
        }
        Ok(())
    }

    /// Releases one in-flight chunk for `id`.
    pub fn release_chunk(&mut self, id: SessionId, bytes: usize) -> bool {
        self.ledger.release_chunk(id, bytes)
    }

    fn record_drop(&mut self, scope: RateScope, field: RateField) {
        self.stats.dropped = self.stats.dropped.saturating_add(1);
        self.stats.dropped_by_scope[scope_index(scope)][rate_field_index(field)] =
            self.stats.dropped_by_scope[scope_index(scope)][rate_field_index(field)]
                .saturating_add(1);
        self.stats.resync_required = self.stats.resync_required.saturating_add(1);
    }
}

#[cfg(test)]
#[path = "../text/unit/firewall_tests.rs"]
mod firewall_tests;
