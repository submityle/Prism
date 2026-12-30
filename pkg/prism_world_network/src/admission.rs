//! Four-level connection and assembly budget, enforced before any allocation.
//!
//! The world network accepts three kinds of per-peer allocation: a connection
//! record, in-flight delta chunks waiting for assembly, and the assembly buffers
//! those chunks are copied into. Each level has its own ceiling and each is
//! checked before the allocation happens:
//!
//! | Level | Ceiling | Kind |
//! | --- | --- | --- |
//! | open connections | [`ConnectionBudget::max_connections`] | [`ConnectionBudgetKind::Connections`] |
//! | chunks in flight per connection | [`ConnectionBudget::max_chunks_per_connection`] | [`ConnectionBudgetKind::InflightChunks`] |
//! | assembly bytes per connection | [`ConnectionBudget::max_assembly_bytes_per_connection`] | [`ConnectionBudgetKind::ConnectionAssemblyBytes`] |
//! | assembly bytes across all connections | [`ConnectionBudget::max_global_assembly_bytes`] | [`ConnectionBudgetKind::GlobalAssemblyBytes`] |
//!
//! Every check is fail-closed and happens before mutation: [`AssemblyLedger::reserve_chunk`]
//! validates all three chunk-related ceilings and only then admits the chunk, so
//! a rejected chunk can never leave the ledger, the connection, or the global
//! counter in a partially updated state. [`AssemblyLedger::register`] likewise
//! refuses a connection that would exceed the connection ceiling rather than
//! inserting and rolling back.
//!
//! The ledger is bookkeeping, not a buffer: a host calls `reserve_chunk` before
//! copying payload bytes into its assembly buffer and `release_chunk` when the
//! buffer is dropped. Because the reservation already proved the copy fits every
//! ceiling, the copy itself needs no further budget check.
//!
//! # Determinism
//!
//! Connections live in a `BTreeMap` keyed by [`SessionId`], so the ledger's
//! state and its counters are independent of hash order and of the order in
//! which equal-priority events arrive.

use alloc::collections::BTreeMap;
use core::fmt;

use crate::session::SessionId;

/// Which of the four budget levels refused an operation.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ConnectionBudgetKind {
    /// Open connections.
    Connections,
    /// In-flight chunks per connection.
    InflightChunks,
    /// Assembly bytes per connection.
    ConnectionAssemblyBytes,
    /// Assembly bytes across all connections.
    GlobalAssemblyBytes,
}

impl ConnectionBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connections => "connections",
            Self::InflightChunks => "inflight_chunks",
            Self::ConnectionAssemblyBytes => "connection_assembly_bytes",
            Self::GlobalAssemblyBytes => "global_assembly_bytes",
        }
    }

    /// Returns the dense index used by the per-kind counter array.
    pub const fn index(self) -> usize {
        match self {
            Self::Connections => 0,
            Self::InflightChunks => 1,
            Self::ConnectionAssemblyBytes => 2,
            Self::GlobalAssemblyBytes => 3,
        }
    }

    /// Number of distinct kinds.
    pub const COUNT: usize = 4;
}

/// The four ceilings of the admission contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConnectionBudget {
    max_connections: usize,
    max_chunks_per_connection: usize,
    max_assembly_bytes_per_connection: usize,
    max_global_assembly_bytes: usize,
}

impl ConnectionBudget {
    /// Default budget: 256 connections, 512 in-flight chunks and 128 KiB of
    /// assembly bytes per connection, 32 MiB of assembly bytes overall.
    ///
    /// 128 KiB is two maximal residency or scene-tree messages, and 512 in-flight
    /// chunks matches [`ReplicationBudget`](crate::bandwidth::ReplicationBudget)
    /// pending operations, so a peer that uses the replication budget fully still
    /// fits the admission budget.
    pub const DEFAULT: Self = Self::new(256, 512, 128 * 1024, 32 * 1024 * 1024);

    /// Absolute ceiling a host may configure.
    pub const CEILING: Self = Self::new(4096, 1 << 16, 16 * 1024 * 1024, 1024 * 1024 * 1024);

    /// Creates a budget from its four ceilings.
    pub const fn new(
        max_connections: usize,
        max_chunks_per_connection: usize,
        max_assembly_bytes_per_connection: usize,
        max_global_assembly_bytes: usize,
    ) -> Self {
        Self {
            max_connections,
            max_chunks_per_connection,
            max_assembly_bytes_per_connection,
            max_global_assembly_bytes,
        }
    }

    /// Open connections allowed.
    pub const fn max_connections(&self) -> usize {
        self.max_connections
    }

    /// In-flight chunks allowed per connection.
    pub const fn max_chunks_per_connection(&self) -> usize {
        self.max_chunks_per_connection
    }

    /// Assembly bytes allowed per connection.
    pub const fn max_assembly_bytes_per_connection(&self) -> usize {
        self.max_assembly_bytes_per_connection
    }

    /// Assembly bytes allowed across all connections.
    pub const fn max_global_assembly_bytes(&self) -> usize {
        self.max_global_assembly_bytes
    }

    /// Returns the ceiling of `kind`.
    pub const fn limit(&self, kind: ConnectionBudgetKind) -> usize {
        match kind {
            ConnectionBudgetKind::Connections => self.max_connections,
            ConnectionBudgetKind::InflightChunks => self.max_chunks_per_connection,
            ConnectionBudgetKind::ConnectionAssemblyBytes => self.max_assembly_bytes_per_connection,
            ConnectionBudgetKind::GlobalAssemblyBytes => self.max_global_assembly_bytes,
        }
    }

    /// Validates the budget before any connection is admitted.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::InvalidBudget`] for a zero ceiling or a
    /// per-connection ceiling above the global one.
    pub const fn validate(&self) -> Result<(), AdmissionError> {
        if self.max_connections == 0 {
            return Err(AdmissionError::InvalidBudget {
                kind: ConnectionBudgetKind::Connections,
                minimum: 1,
                requested: 0,
            });
        }
        if self.max_chunks_per_connection == 0 {
            return Err(AdmissionError::InvalidBudget {
                kind: ConnectionBudgetKind::InflightChunks,
                minimum: 1,
                requested: 0,
            });
        }
        if self.max_assembly_bytes_per_connection == 0 {
            return Err(AdmissionError::InvalidBudget {
                kind: ConnectionBudgetKind::ConnectionAssemblyBytes,
                minimum: 1,
                requested: 0,
            });
        }
        if self.max_global_assembly_bytes == 0 {
            return Err(AdmissionError::InvalidBudget {
                kind: ConnectionBudgetKind::GlobalAssemblyBytes,
                minimum: 1,
                requested: 0,
            });
        }
        if self.max_assembly_bytes_per_connection > self.max_global_assembly_bytes {
            return Err(AdmissionError::InvalidBudget {
                kind: ConnectionBudgetKind::GlobalAssemblyBytes,
                minimum: self.max_assembly_bytes_per_connection,
                requested: self.max_global_assembly_bytes,
            });
        }
        Ok(())
    }
}

/// Failure raised by the admission ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionError {
    /// The budget itself is unusable.
    InvalidBudget {
        /// Offending level.
        kind: ConnectionBudgetKind,
        /// Smallest value the level accepts.
        minimum: usize,
        /// Requested value.
        requested: usize,
    },
    /// The connection is not registered.
    UnknownConnection(SessionId),
    /// The connection is already registered.
    AlreadyRegistered(SessionId),
    /// The operation would exceed `kind`; nothing was changed.
    Rejected {
        /// Binding level.
        kind: ConnectionBudgetKind,
        /// Configured ceiling.
        limit: usize,
        /// Value the operation would have produced.
        requested: usize,
    },
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget {
                kind,
                minimum,
                requested,
            } => write!(
                f,
                "{} budget must be at least {minimum}, got {requested}",
                kind.as_str()
            ),
            Self::UnknownConnection(id) => write!(f, "connection {} is not registered", id.0),
            Self::AlreadyRegistered(id) => write!(f, "connection {} is already registered", id.0),
            Self::Rejected {
                kind,
                limit,
                requested,
            } => write!(
                f,
                "{} budget exhausted: {requested} > {limit}",
                kind.as_str()
            ),
        }
    }
}

impl core::error::Error for AdmissionError {}

/// Observable counters for the admission ledger.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AdmissionStats {
    opened: u64,
    closed: u64,
    reserved_chunks: u64,
    released_chunks: u64,
    reserved_bytes: u64,
    peak_connection_bytes: usize,
    peak_global_bytes: usize,
    rejected: [u64; ConnectionBudgetKind::COUNT],
    rejected_chunks: u64,
    rejected_bytes: u64,
}

impl AdmissionStats {
    /// Connections opened.
    pub const fn opened(&self) -> u64 {
        self.opened
    }

    /// Connections closed.
    pub const fn closed(&self) -> u64 {
        self.closed
    }

    /// Chunks reserved.
    pub const fn reserved_chunks(&self) -> u64 {
        self.reserved_chunks
    }

    /// Chunks released.
    pub const fn released_chunks(&self) -> u64 {
        self.released_chunks
    }

    /// Bytes reserved.
    pub const fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Highest single-connection assembly usage observed.
    pub const fn peak_connection_bytes(&self) -> usize {
        self.peak_connection_bytes
    }

    /// Highest global assembly usage observed.
    pub const fn peak_global_bytes(&self) -> usize {
        self.peak_global_bytes
    }

    /// Rejections attributed to `kind`.
    pub const fn rejected(&self, kind: ConnectionBudgetKind) -> u64 {
        self.rejected[kind.index()]
    }

    /// Total rejections across all levels.
    pub const fn rejected_total(&self) -> u64 {
        self.rejected[0] + self.rejected[1] + self.rejected[2] + self.rejected[3]
    }

    /// Chunks dropped by a rejection.
    pub const fn rejected_chunks(&self) -> u64 {
        self.rejected_chunks
    }

    /// Bytes dropped by a rejection.
    pub const fn rejected_bytes(&self) -> u64 {
        self.rejected_bytes
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ConnectionAdmission {
    chunks: usize,
    bytes: usize,
}

/// Tracks the four admission levels for a set of connections.
#[derive(Clone, Debug)]
pub struct AssemblyLedger {
    budget: ConnectionBudget,
    connections: BTreeMap<SessionId, ConnectionAdmission>,
    global_bytes: usize,
    stats: AdmissionStats,
}

impl AssemblyLedger {
    /// Creates an empty ledger for `budget`.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::InvalidBudget`] when `budget` is unusable.
    pub fn new(budget: ConnectionBudget) -> Result<Self, AdmissionError> {
        budget.validate()?;
        Ok(Self {
            budget,
            connections: BTreeMap::new(),
            global_bytes: 0,
            stats: AdmissionStats::default(),
        })
    }

    /// Returns the configured budget.
    pub const fn budget(&self) -> ConnectionBudget {
        self.budget
    }

    /// Returns the counters.
    pub const fn stats(&self) -> AdmissionStats {
        self.stats
    }

    /// Number of registered connections.
    pub fn len(&self) -> usize {
        self.connections.len()
    }

    /// Whether no connection is registered.
    pub fn is_empty(&self) -> bool {
        self.connections.is_empty()
    }

    /// Assembly bytes currently reserved across all connections.
    pub const fn global_assembly_bytes(&self) -> usize {
        self.global_bytes
    }

    /// In-flight chunks of one connection.
    pub fn chunks_in_flight(&self, id: SessionId) -> Option<usize> {
        self.connections.get(&id).map(|state| state.chunks)
    }

    /// Assembly bytes of one connection.
    pub fn assembly_bytes(&self, id: SessionId) -> Option<usize> {
        self.connections.get(&id).map(|state| state.bytes)
    }

    /// Registers one connection if the connection ceiling allows it.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::AlreadyRegistered`] for a duplicate id and
    /// [`AdmissionError::Rejected`] with [`ConnectionBudgetKind::Connections`]
    /// when the connection ceiling is reached.
    pub fn register(&mut self, id: SessionId) -> Result<(), AdmissionError> {
        if self.connections.contains_key(&id) {
            return Err(AdmissionError::AlreadyRegistered(id));
        }
        if self.connections.len() >= self.budget.max_connections() {
            self.record_rejection(ConnectionBudgetKind::Connections, 0, 0);
            return Err(AdmissionError::Rejected {
                kind: ConnectionBudgetKind::Connections,
                limit: self.budget.max_connections(),
                requested: self.connections.len().saturating_add(1),
            });
        }
        self.connections.insert(id, ConnectionAdmission::default());
        self.stats.opened = self.stats.opened.saturating_add(1);
        Ok(())
    }

    /// Removes one connection, releasing its reservation.
    ///
    /// Returns whether the connection was registered.
    pub fn unregister(&mut self, id: SessionId) -> bool {
        match self.connections.remove(&id) {
            Some(state) => {
                self.global_bytes = self.global_bytes.saturating_sub(state.bytes);
                self.stats.closed = self.stats.closed.saturating_add(1);
                true
            }
            None => false,
        }
    }

    /// Reserves one in-flight chunk of `bytes` for `id`.
    ///
    /// All three chunk-related ceilings are checked before any counter moves.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::UnknownConnection`] for an unregistered id, or
    /// [`AdmissionError::Rejected`] naming the binding level.
    pub fn reserve_chunk(&mut self, id: SessionId, bytes: usize) -> Result<(), AdmissionError> {
        let Some(state) = self.connections.get(&id) else {
            return Err(AdmissionError::UnknownConnection(id));
        };
        let next_chunks = state.chunks.saturating_add(1);
        if next_chunks > self.budget.max_chunks_per_connection() {
            self.record_rejection(ConnectionBudgetKind::InflightChunks, 1, bytes);
            return Err(AdmissionError::Rejected {
                kind: ConnectionBudgetKind::InflightChunks,
                limit: self.budget.max_chunks_per_connection(),
                requested: next_chunks,
            });
        }
        let next_connection_bytes = state.bytes.saturating_add(bytes);
        if next_connection_bytes > self.budget.max_assembly_bytes_per_connection() {
            self.record_rejection(ConnectionBudgetKind::ConnectionAssemblyBytes, 1, bytes);
            return Err(AdmissionError::Rejected {
                kind: ConnectionBudgetKind::ConnectionAssemblyBytes,
                limit: self.budget.max_assembly_bytes_per_connection(),
                requested: next_connection_bytes,
            });
        }
        let next_global_bytes = self.global_bytes.saturating_add(bytes);
        if next_global_bytes > self.budget.max_global_assembly_bytes() {
            self.record_rejection(ConnectionBudgetKind::GlobalAssemblyBytes, 1, bytes);
            return Err(AdmissionError::Rejected {
                kind: ConnectionBudgetKind::GlobalAssemblyBytes,
                limit: self.budget.max_global_assembly_bytes(),
                requested: next_global_bytes,
            });
        }
        let next_chunks_value = next_chunks;
        let next_bytes_value = next_connection_bytes;
        if let Some(state) = self.connections.get_mut(&id) {
            state.chunks = next_chunks_value;
            state.bytes = next_bytes_value;
        }
        self.global_bytes = next_global_bytes;
        self.stats.reserved_chunks = self.stats.reserved_chunks.saturating_add(1);
        self.stats.reserved_bytes = self
            .stats
            .reserved_bytes
            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
        self.stats.peak_connection_bytes = self.stats.peak_connection_bytes.max(next_bytes_value);
        self.stats.peak_global_bytes = self.stats.peak_global_bytes.max(next_global_bytes);
        Ok(())
    }

    /// Releases one in-flight chunk of `bytes` for `id`.
    ///
    /// Returns whether the connection was registered. The release path never
    /// fails: an over-release saturates at zero so a host that double-releases
    /// cannot underflow the ledger.
    pub fn release_chunk(&mut self, id: SessionId, bytes: usize) -> bool {
        let Some(state) = self.connections.get_mut(&id) else {
            return false;
        };
        state.chunks = state.chunks.saturating_sub(1);
        state.bytes = state.bytes.saturating_sub(bytes);
        self.global_bytes = self.global_bytes.saturating_sub(bytes);
        self.stats.released_chunks = self.stats.released_chunks.saturating_add(1);
        true
    }

    fn record_rejection(&mut self, kind: ConnectionBudgetKind, chunks: usize, bytes: usize) {
        self.stats.rejected[kind.index()] = self.stats.rejected[kind.index()].saturating_add(1);
        self.stats.rejected_chunks = self
            .stats
            .rejected_chunks
            .saturating_add(u64::try_from(chunks).unwrap_or(u64::MAX));
        self.stats.rejected_bytes = self
            .stats
            .rejected_bytes
            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
    }
}

#[cfg(test)]
#[path = "../text/unit/admission_tests.rs"]
mod admission_tests;
