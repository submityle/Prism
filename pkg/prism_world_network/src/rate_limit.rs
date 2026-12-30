//! Per-connection and global rate limits with an explicit fairness rule.
//!
//! Replication traffic is bounded by two independent ceilings:
//!
//! * [`RateLimitPolicy::per_connection`] — bytes, frames, and chunks one
//!   connection may emit in a tick;
//! * [`RateLimitPolicy::global`] — the same three dimensions summed over every
//!   connection.
//!
//! The global ceiling is split evenly: each registered connection may use at
//! most `global / connections` in every dimension, and that per-connection
//! allowance is then clamped by the configured per-connection quota. The split
//! is static on purpose. A first-come-first-served global budget lets one
//! misbehaving or merely busy connection consume the whole tick, which is
//! exactly the starvation this module exists to prevent; an even split makes
//! every connection's worst-case service independent of the others, so a single
//! flooding stream can delay a well-behaved one by at most zero ticks.
//!
//! # Over-limit traffic is dropped, not queued
//!
//! [`OVER_LIMIT_ACTION`] is [`OverLimitAction::Drop`]. Replication is
//! state-based: each tick re-derives the delta from the connection's published
//! baseline, so a frame that misses its tick is superseded by the next
//! derivation of the same state. Queueing it would (a) turn a per-tick rate cap
//! into unbounded memory growth — the queue is exactly the attacker's traffic —
//! and (b) deliver a delta whose base version is already stale, forcing the
//! client into a resync anyway. Dropping keeps memory flat and bounded, and the
//! caller restores consistency deterministically: a dropped frame means the
//! connection's baseline advanced without the peer seeing it, so the host marks
//! the connection unknown (see
//! [`ConnectionReplication::mark_unknown`](crate::bandwidth::ConnectionReplication::mark_unknown))
//! and the next plan answers with a resync request that is itself bounded by
//! [`crate::amplification`].
//!
//! # Determinism
//!
//! State is a `BTreeMap` keyed by [`SessionId`], tick advancement is explicit,
//! and nothing reads a clock. Two runs over the same `(tick, id, cost)`
//! sequence produce identical admitted bytes and identical drop counters.

use alloc::collections::BTreeMap;
use core::fmt;

use crate::session::SessionId;

/// Behaviour applied to a connection that exceeds its allowance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverLimitAction {
    /// Discard the over-limit traffic and report it to the caller.
    Drop,
    /// Hold the traffic until a later tick.
    Queue,
}

impl OverLimitAction {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Drop => "drop",
            Self::Queue => "queue",
        }
    }

    /// Returns whether the caller may hold over-limit traffic until a later
    /// tick.
    ///
    /// `false` means the caller must discard the work and, for replication
    /// state, mark the connection unknown so the next plan emits a resync.
    pub const fn admits_queued_work(self) -> bool {
        matches!(self, Self::Queue)
    }
}

/// The action this crate applies to over-limit traffic.
///
/// See the module documentation for why dropping is the correct policy for a
/// state-based replication stream.
pub const OVER_LIMIT_ACTION: OverLimitAction = OverLimitAction::Drop;

/// Which of the three rate dimensions a limit applies to.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RateField {
    /// Payload bytes.
    Bytes,
    /// Whole frames.
    Frames,
    /// Delta chunks.
    Chunks,
}

impl RateField {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bytes => "bytes",
            Self::Frames => "frames",
            Self::Chunks => "chunks",
        }
    }
}

/// Which ceiling produced a drop.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RateScope {
    /// The per-connection ceiling.
    Connection,
    /// The global ceiling.
    Global,
}

impl RateScope {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connection => "connection",
            Self::Global => "global",
        }
    }
}

/// A three-dimensional cost or allowance.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TickQuota {
    bytes: usize,
    frames: usize,
    chunks: usize,
}

impl TickQuota {
    /// The zero quota, which admits nothing.
    pub const ZERO: Self = Self {
        bytes: 0,
        frames: 0,
        chunks: 0,
    };

    /// Creates a quota from its three dimensions.
    pub const fn new(bytes: usize, frames: usize, chunks: usize) -> Self {
        Self {
            bytes,
            frames,
            chunks,
        }
    }

    /// Payload bytes.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whole frames.
    pub const fn frames(&self) -> usize {
        self.frames
    }

    /// Delta chunks.
    pub const fn chunks(&self) -> usize {
        self.chunks
    }

    /// Returns whether every dimension is zero.
    pub const fn is_zero(&self) -> bool {
        self.bytes == 0 && self.frames == 0 && self.chunks == 0
    }

    /// Component-wise sum, saturating.
    pub const fn saturating_add(&self, other: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_add(other.bytes),
            frames: self.frames.saturating_add(other.frames),
            chunks: self.chunks.saturating_add(other.chunks),
        }
    }

    /// Component-wise subtraction, saturating at zero.
    pub const fn saturating_sub(&self, other: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_sub(other.bytes),
            frames: self.frames.saturating_sub(other.frames),
            chunks: self.chunks.saturating_sub(other.chunks),
        }
    }

    /// Component-wise minimum.
    pub const fn min(&self, other: Self) -> Self {
        Self {
            bytes: if self.bytes < other.bytes {
                self.bytes
            } else {
                other.bytes
            },
            frames: if self.frames < other.frames {
                self.frames
            } else {
                other.frames
            },
            chunks: if self.chunks < other.chunks {
                self.chunks
            } else {
                other.chunks
            },
        }
    }

    /// Returns whether every dimension fits inside `cap`.
    pub const fn fits_within(&self, cap: Self) -> bool {
        self.bytes <= cap.bytes && self.frames <= cap.frames && self.chunks <= cap.chunks
    }

    /// Returns the first dimension that does not fit inside `cap`, if any.
    pub const fn first_overflow(&self, cap: Self) -> Option<RateField> {
        if self.bytes > cap.bytes {
            return Some(RateField::Bytes);
        }
        if self.frames > cap.frames {
            return Some(RateField::Frames);
        }
        if self.chunks > cap.chunks {
            return Some(RateField::Chunks);
        }
        None
    }
}

/// Why a [`RateLimitPolicy`] cannot be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RateLimitPolicyError {
    /// A quota dimension is zero, so nothing could ever be admitted.
    ZeroQuota {
        /// Whether the offending quota is the connection or the global one.
        scope: RateScope,
        /// Offending dimension.
        field: RateField,
    },
    /// The per-connection quota exceeds the global quota in some dimension.
    PerConnectionAboveGlobal {
        /// Offending dimension.
        field: RateField,
        /// Configured per-connection value.
        per_connection: usize,
        /// Configured global value.
        global: usize,
    },
}

impl fmt::Display for RateLimitPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroQuota { scope, field } => write!(
                f,
                "{} rate limit for {} must be non-zero",
                scope.as_str(),
                field.as_str()
            ),
            Self::PerConnectionAboveGlobal {
                field,
                per_connection,
                global,
            } => write!(
                f,
                "per-connection {} limit {per_connection} exceeds global {global}",
                field.as_str()
            ),
        }
    }
}

impl core::error::Error for RateLimitPolicyError {}

/// The per-connection and global ceilings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RateLimitPolicy {
    per_connection: TickQuota,
    global: TickQuota,
}

impl RateLimitPolicy {
    /// Default policy: 16 KiB / 64 frames / 32 chunks per connection and tick,
    /// scaled by the default connection budget of 256.
    pub const DEFAULT: Self = Self::new(
        TickQuota::new(16 * 1024, 64, 32),
        TickQuota::new(16 * 1024 * 256, 64 * 256, 32 * 256),
    );

    /// Creates a policy from a per-connection and a global ceiling.
    pub const fn new(per_connection: TickQuota, global: TickQuota) -> Self {
        Self {
            per_connection,
            global,
        }
    }

    /// The per-connection ceiling.
    pub const fn per_connection(&self) -> TickQuota {
        self.per_connection
    }

    /// The global ceiling.
    pub const fn global(&self) -> TickQuota {
        self.global
    }

    /// Validates the policy before any traffic is admitted.
    ///
    /// # Errors
    ///
    /// Returns the specific [`RateLimitPolicyError`] for a zero dimension or a
    /// per-connection quota that does not fit inside the global one.
    pub const fn validate(&self) -> Result<(), RateLimitPolicyError> {
        if self.per_connection.bytes() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Connection,
                field: RateField::Bytes,
            });
        }
        if self.per_connection.frames() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Connection,
                field: RateField::Frames,
            });
        }
        if self.per_connection.chunks() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Connection,
                field: RateField::Chunks,
            });
        }
        if self.global.bytes() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Global,
                field: RateField::Bytes,
            });
        }
        if self.global.frames() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Global,
                field: RateField::Frames,
            });
        }
        if self.global.chunks() == 0 {
            return Err(RateLimitPolicyError::ZeroQuota {
                scope: RateScope::Global,
                field: RateField::Chunks,
            });
        }
        if self.per_connection.bytes() > self.global.bytes() {
            return Err(RateLimitPolicyError::PerConnectionAboveGlobal {
                field: RateField::Bytes,
                per_connection: self.per_connection.bytes(),
                global: self.global.bytes(),
            });
        }
        if self.per_connection.frames() > self.global.frames() {
            return Err(RateLimitPolicyError::PerConnectionAboveGlobal {
                field: RateField::Frames,
                per_connection: self.per_connection.frames(),
                global: self.global.frames(),
            });
        }
        if self.per_connection.chunks() > self.global.chunks() {
            return Err(RateLimitPolicyError::PerConnectionAboveGlobal {
                field: RateField::Chunks,
                per_connection: self.per_connection.chunks(),
                global: self.global.chunks(),
            });
        }
        Ok(())
    }
}

/// Failure raised by the rate limiter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RateLimitError {
    /// The policy is unusable.
    Policy(RateLimitPolicyError),
    /// The tick counter went backwards; no counter changed.
    TickNotMonotonic {
        /// Last tick observed.
        base: u64,
        /// Rejected tick.
        tick: u64,
    },
    /// The connection is not registered.
    UnknownConnection(SessionId),
    /// The connection is already registered.
    AlreadyRegistered(SessionId),
    /// The traffic exceeded the effective per-connection allowance.
    ConnectionLimit {
        /// Offending dimension.
        field: RateField,
        /// Allowance used up by the connection this tick.
        used: usize,
        /// Effective per-connection allowance for this tick.
        limit: usize,
        /// Requested total for the tick.
        requested: usize,
    },
    /// The traffic exceeded the global allowance.
    GlobalLimit {
        /// Offending dimension.
        field: RateField,
        /// Global usage this tick before the request.
        used: usize,
        /// Global allowance for this tick.
        limit: usize,
        /// Requested global total for the tick.
        requested: usize,
    },
}

impl fmt::Display for RateLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Policy(error) => write!(f, "invalid rate limit policy: {error}"),
            Self::TickNotMonotonic { base, tick } => {
                write!(f, "rate limit tick {tick} does not follow {base}")
            }
            Self::UnknownConnection(id) => write!(f, "connection {} is not registered", id.0),
            Self::AlreadyRegistered(id) => write!(f, "connection {} is already registered", id.0),
            Self::ConnectionLimit {
                field,
                used,
                limit,
                requested,
            } => write!(
                f,
                "connection {} limit reached: {used} + {requested} > {limit}",
                field.as_str()
            ),
            Self::GlobalLimit {
                field,
                used,
                limit,
                requested,
            } => write!(
                f,
                "global {} limit reached: {used} + {requested} > {limit}",
                field.as_str()
            ),
        }
    }
}

impl core::error::Error for RateLimitError {}

/// Counters for one connection's drops.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConnectionRateStats {
    admitted_bytes: u64,
    admitted_frames: u64,
    admitted_chunks: u64,
    dropped_connection_bytes: u64,
    dropped_connection_frames: u64,
    dropped_connection_chunks: u64,
    dropped_global_bytes: u64,
    dropped_global_frames: u64,
    dropped_global_chunks: u64,
}

impl ConnectionRateStats {
    /// Bytes admitted for this connection.
    pub const fn admitted_bytes(&self) -> u64 {
        self.admitted_bytes
    }

    /// Frames admitted for this connection.
    pub const fn admitted_frames(&self) -> u64 {
        self.admitted_frames
    }

    /// Chunks admitted for this connection.
    pub const fn admitted_chunks(&self) -> u64 {
        self.admitted_chunks
    }

    /// Drops counted against the per-connection ceiling, by dimension.
    pub const fn dropped_by_connection(&self, field: RateField) -> u64 {
        match field {
            RateField::Bytes => self.dropped_connection_bytes,
            RateField::Frames => self.dropped_connection_frames,
            RateField::Chunks => self.dropped_connection_chunks,
        }
    }

    /// Drops counted against the global ceiling, by dimension.
    pub const fn dropped_by_global(&self, field: RateField) -> u64 {
        match field {
            RateField::Bytes => self.dropped_global_bytes,
            RateField::Frames => self.dropped_global_frames,
            RateField::Chunks => self.dropped_global_chunks,
        }
    }

    /// Total drops across both ceilings and all dimensions.
    pub const fn dropped(&self) -> u64 {
        self.dropped_connection_bytes
            + self.dropped_connection_frames
            + self.dropped_connection_chunks
            + self.dropped_global_bytes
            + self.dropped_global_frames
            + self.dropped_global_chunks
    }
}

/// Observable counters for the whole limiter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RateLimitStats {
    ticks: u64,
    connections: usize,
    admitted_bytes: u64,
    admitted_frames: u64,
    admitted_chunks: u64,
    dropped_connection: [u64; 3],
    dropped_global: [u64; 3],
}

impl RateLimitStats {
    /// Ticks observed through [`RateLimiter::begin_tick`].
    pub const fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Registered connections at the last state change.
    pub const fn connections(&self) -> usize {
        self.connections
    }

    /// Bytes admitted across all connections.
    pub const fn admitted_bytes(&self) -> u64 {
        self.admitted_bytes
    }

    /// Frames admitted across all connections.
    pub const fn admitted_frames(&self) -> u64 {
        self.admitted_frames
    }

    /// Chunks admitted across all connections.
    pub const fn admitted_chunks(&self) -> u64 {
        self.admitted_chunks
    }

    /// Drops against the per-connection ceiling for `field`.
    pub const fn dropped_connection(&self, field: RateField) -> u64 {
        self.dropped_connection[rate_field_index(field)]
    }

    /// Drops against the global ceiling for `field`.
    pub const fn dropped_global(&self, field: RateField) -> u64 {
        self.dropped_global[rate_field_index(field)]
    }
}

const fn rate_field_index(field: RateField) -> usize {
    match field {
        RateField::Bytes => 0,
        RateField::Frames => 1,
        RateField::Chunks => 2,
    }
}

#[derive(Clone, Debug, Default)]
struct ConnectionRate {
    used: TickQuota,
    stats: ConnectionRateStats,
}

/// Distributes per-tick send allowance across connections.
#[derive(Clone, Debug)]
pub struct RateLimiter {
    policy: RateLimitPolicy,
    tick: u64,
    used: TickQuota,
    connections: BTreeMap<SessionId, ConnectionRate>,
    stats: RateLimitStats,
}

impl RateLimiter {
    /// Creates a limiter for `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`RateLimitError::Policy`] when `policy` is unusable.
    pub fn new(policy: RateLimitPolicy) -> Result<Self, RateLimitError> {
        policy.validate().map_err(RateLimitError::Policy)?;
        Ok(Self {
            policy,
            tick: 0,
            used: TickQuota::ZERO,
            connections: BTreeMap::new(),
            stats: RateLimitStats::default(),
        })
    }

    /// Returns the configured policy.
    pub const fn policy(&self) -> RateLimitPolicy {
        self.policy
    }

    /// Returns the current tick.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the aggregate counters.
    pub const fn stats(&self) -> RateLimitStats {
        self.stats
    }

    /// Returns one connection's counters.
    pub fn connection_stats(&self, id: SessionId) -> Option<ConnectionRateStats> {
        self.connections.get(&id).map(|state| state.stats)
    }

    /// Returns the global usage of the current tick.
    pub const fn tick_usage(&self) -> TickQuota {
        self.used
    }

    /// Returns the number of registered connections.
    pub fn len(&self) -> usize {
        self.connections.len()
    }

    /// Returns whether no connection is registered.
    pub fn is_empty(&self) -> bool {
        self.connections.is_empty()
    }

    /// Returns the even share of the global ceiling for one connection.
    ///
    /// With `n` connections each gets `global / n`, clamped to at least one byte,
    /// one frame, and one chunk so a policy that is too small still makes
    /// progress rather than deadlocking.
    pub fn share(&self) -> TickQuota {
        let n = self.connections.len().max(1);
        TickQuota::new(
            (self.policy.global.bytes() / n).max(1),
            (self.policy.global.frames() / n).max(1),
            (self.policy.global.chunks() / n).max(1),
        )
    }

    /// Returns the effective allowance of one connection this tick.
    pub fn allowance(&self) -> TickQuota {
        self.policy.per_connection.min(self.share())
    }

    /// Returns the allowance one connection still has this tick.
    pub fn remaining(&self, id: SessionId) -> Option<TickQuota> {
        let state = self.connections.get(&id)?;
        let allowance = self.allowance();
        let connection = allowance.saturating_sub(state.used);
        let global = self.policy.global.saturating_sub(self.used);
        Some(connection.min(global))
    }

    /// Registers a connection so it participates in the even split.
    ///
    /// # Errors
    ///
    /// Returns [`RateLimitError::AlreadyRegistered`] for a duplicate id.
    pub fn register(&mut self, id: SessionId) -> Result<(), RateLimitError> {
        if self.connections.contains_key(&id) {
            return Err(RateLimitError::AlreadyRegistered(id));
        }
        self.connections.insert(id, ConnectionRate::default());
        self.stats.connections = self.connections.len();
        Ok(())
    }

    /// Removes a connection, releasing its share to the others.
    pub fn unregister(&mut self, id: SessionId) -> bool {
        let removed = self.connections.remove(&id).is_some();
        if removed {
            self.stats.connections = self.connections.len();
        }
        removed
    }

    /// Starts a new tick, clearing every usage counter.
    ///
    /// # Errors
    ///
    /// Returns [`RateLimitError::TickNotMonotonic`] without changing state when
    /// `tick` does not advance.
    pub fn begin_tick(&mut self, tick: u64) -> Result<(), RateLimitError> {
        if tick <= self.tick {
            return Err(RateLimitError::TickNotMonotonic {
                base: self.tick,
                tick,
            });
        }
        self.tick = tick;
        self.used = TickQuota::ZERO;
        for state in self.connections.values_mut() {
            state.used = TickQuota::ZERO;
        }
        self.stats.ticks = self.stats.ticks.saturating_add(1);
        Ok(())
    }

    /// Admits `cost` for `id`, or drops it and reports the binding ceiling.
    ///
    /// Both ceilings are checked before any counter moves, so a refusal leaves
    /// the limiter bit-identical to its pre-call state.
    ///
    /// # Errors
    ///
    /// Returns [`RateLimitError::UnknownConnection`] for an unregistered id, or
    /// [`RateLimitError::ConnectionLimit`] / [`RateLimitError::GlobalLimit`] when
    /// the traffic has to be dropped.
    pub fn admit(&mut self, id: SessionId, cost: TickQuota) -> Result<(), RateLimitError> {
        let allowance = self.allowance();
        let global = self.policy.global;
        let Some(state) = self.connections.get(&id) else {
            return Err(RateLimitError::UnknownConnection(id));
        };
        let connection_total = state.used.saturating_add(cost);
        if let Some(field) = connection_total.first_overflow(allowance) {
            let used = dimension(state.used, field);
            let limit = dimension(allowance, field);
            self.record_drop(id, RateScope::Connection, field);
            return Err(RateLimitError::ConnectionLimit {
                field,
                used,
                limit,
                requested: dimension(connection_total, field),
            });
        }
        let global_total = self.used.saturating_add(cost);
        if let Some(field) = global_total.first_overflow(global) {
            let used = dimension(self.used, field);
            let limit = dimension(global, field);
            self.record_drop(id, RateScope::Global, field);
            return Err(RateLimitError::GlobalLimit {
                field,
                used,
                limit,
                requested: dimension(global_total, field),
            });
        }
        if let Some(state) = self.connections.get_mut(&id) {
            state.used = connection_total;
            state.stats.admitted_bytes = state
                .stats
                .admitted_bytes
                .saturating_add(u64::try_from(cost.bytes()).unwrap_or(u64::MAX));
            state.stats.admitted_frames = state
                .stats
                .admitted_frames
                .saturating_add(u64::try_from(cost.frames()).unwrap_or(u64::MAX));
            state.stats.admitted_chunks = state
                .stats
                .admitted_chunks
                .saturating_add(u64::try_from(cost.chunks()).unwrap_or(u64::MAX));
        }
        self.used = global_total;
        self.stats.admitted_bytes = self
            .stats
            .admitted_bytes
            .saturating_add(u64::try_from(cost.bytes()).unwrap_or(u64::MAX));
        self.stats.admitted_frames = self
            .stats
            .admitted_frames
            .saturating_add(u64::try_from(cost.frames()).unwrap_or(u64::MAX));
        self.stats.admitted_chunks = self
            .stats
            .admitted_chunks
            .saturating_add(u64::try_from(cost.chunks()).unwrap_or(u64::MAX));
        Ok(())
    }

    fn record_drop(&mut self, id: SessionId, scope: RateScope, field: RateField) {
        let index = rate_field_index(field);
        match scope {
            RateScope::Connection => {
                self.stats.dropped_connection[index] =
                    self.stats.dropped_connection[index].saturating_add(1);
            }
            RateScope::Global => {
                self.stats.dropped_global[index] =
                    self.stats.dropped_global[index].saturating_add(1);
            }
        }
        if let Some(state) = self.connections.get_mut(&id) {
            match (scope, field) {
                (RateScope::Connection, RateField::Bytes) => {
                    state.stats.dropped_connection_bytes =
                        state.stats.dropped_connection_bytes.saturating_add(1);
                }
                (RateScope::Connection, RateField::Frames) => {
                    state.stats.dropped_connection_frames =
                        state.stats.dropped_connection_frames.saturating_add(1);
                }
                (RateScope::Connection, RateField::Chunks) => {
                    state.stats.dropped_connection_chunks =
                        state.stats.dropped_connection_chunks.saturating_add(1);
                }
                (RateScope::Global, RateField::Bytes) => {
                    state.stats.dropped_global_bytes =
                        state.stats.dropped_global_bytes.saturating_add(1);
                }
                (RateScope::Global, RateField::Frames) => {
                    state.stats.dropped_global_frames =
                        state.stats.dropped_global_frames.saturating_add(1);
                }
                (RateScope::Global, RateField::Chunks) => {
                    state.stats.dropped_global_chunks =
                        state.stats.dropped_global_chunks.saturating_add(1);
                }
            }
        }
    }
}

const fn dimension(quota: TickQuota, field: RateField) -> usize {
    match field {
        RateField::Bytes => quota.bytes(),
        RateField::Frames => quota.frames(),
        RateField::Chunks => quota.chunks(),
    }
}

#[cfg(test)]
#[path = "../text/unit/rate_limit_tests.rs"]
mod rate_limit_tests;
