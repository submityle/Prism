//! HLOD proxy residency: identity, load/unload trait, reference-proven release
//! and the no-gap display ledger.
//!
//! `prism_world`'s HLOD tick section decides *which level* a cluster should
//! display and hands the runtime a queue of `(cluster_id, level)` load
//! requests. That policy layer deliberately owns no bytes: this module is the
//! adaptation layer that turns a decision into a resident proxy asset and back
//! again, without ever letting the policy observe a residency gap.
//!
//! # Layers
//!
//! * [`HlodProxyReader`] is the byte source. It declares an upper bound for one
//!   `(cluster, level)` payload and then reads it, charging the read against a
//!   caller limit. Implementations may borrow container bytes or decode into an
//!   owned geometry; this module only sees [`HlodResidentGeometry`].
//! * [`HlodProxyProvider`] is the residency contract. It owns every resident
//!   proxy, admits a bounded number of in-flight loads, and refuses to release
//!   a proxy while any handle is still alive.
//! * [`HlodResidencyProvider`] is the general implementation over a reader. It
//!   enforces the four fail-closed budgets and keeps the deferred-unload queue.
//! * [`HlodDisplayLedger`] is the no-gap state machine. It acquires a new
//!   display handle *before* dropping the old one, and reports the ordered
//!   actions it took so a frame can be audited after the fact.
//!
//! # Why handles are reference counted
//!
//! A resident proxy is reachable only through [`HlodProxyHandle`], a shared
//! ownership token over an [`Arc`]. The provider's resident table holds one
//! handle, every consumer holds another, and the last drop destroys the
//! payload exactly once (counted in [`HlodProviderUsage::destroyed`]). That is
//! what makes [`HlodProxyProvider::unload`] able to *prove* that nothing
//! displays the asset any more: it refuses with
//! [`HlodProviderError::StillReferenced`] unless its table handle is the only
//! one left. An asset that is merely no longer *wanted* goes through
//! [`HlodProxyProvider::defer_unload`] instead, which is the only path that may
//! queue a release behind live references.
//!
//! # Determinism
//!
//! Every ordered container is a [`BTreeMap`] or [`BTreeSet`], every report is
//! emitted in ascending key order, and no iteration order depends on hashing.
//! Two passes over the same input therefore produce bit-identical action
//! traces, which the unit tests assert.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

/// FNV-1a offset basis used by the content digests of this module.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime used by the content digests of this module.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Stable identity of one HLOD proxy asset.
///
/// The identity is the tuple the policy already speaks: a cluster and one of
/// its declared levels. Two loads of the same key name the same asset, which
/// is what makes idempotent loading meaningful.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct HlodAssetKey {
    /// Cluster the proxy belongs to.
    pub cluster_id: u64,
    /// Level of detail within that cluster.
    pub level: u32,
}

impl HlodAssetKey {
    /// Creates the identity of one cluster level's proxy asset.
    #[must_use]
    pub const fn new(cluster_id: u64, level: u32) -> Self {
        Self { cluster_id, level }
    }
}

/// Geometry payload of one resident HLOD proxy.
///
/// The resident layer never interprets the payload; it charges
/// [`Self::byte_len`] against the byte budget and reports [`Self::digest`] so a
/// test or a host can prove that a re-read produced the same content.
pub trait HlodResidentGeometry {
    /// Bytes this payload charges against [`HlodProviderBudget::max_bytes`].
    fn byte_len(&self) -> u64;

    /// Stable content digest, equal for two reads of the same payload.
    fn digest(&self) -> u64;
}

/// Owned raw proxy bytes, the payload of a byte-oriented reader.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodProxyBytes {
    bytes: Vec<u8>,
}

impl HlodProxyBytes {
    /// Wraps a payload read from a container.
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// Borrows the payload.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }
}

impl HlodResidentGeometry for HlodProxyBytes {
    fn byte_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn digest(&self) -> u64 {
        fnv1a(&self.bytes)
    }
}

/// Explicit failure of one proxy read.
///
/// The read contract has no "partially loaded" arm: a read either returns a
/// complete geometry or one of these causes, and the provider rolls its
/// reservation back on every failure so the residency state is unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodProxyReadError {
    /// The reader has no route for this asset.
    UnknownAsset {
        /// Asset that could not be resolved.
        key: HlodAssetKey,
    },
    /// The declared payload bound exceeds the caller's read limit.
    DeclaredBytes {
        /// Asset that was refused.
        key: HlodAssetKey,
        /// Declared upper bound of the payload.
        required: u64,
        /// Limit the caller was willing to read.
        limit: u64,
    },
    /// The delivered payload is larger than the reservation it was read under.
    PayloadTooLarge {
        /// Asset that was refused.
        key: HlodAssetKey,
        /// Actual payload size.
        actual: u64,
        /// Reservation the read was allowed to fill.
        limit: u64,
    },
    /// The source failed for a reason the numeric classification names.
    ///
    /// A reader keeps its rich, allocated cause beside the code (a
    /// `SceneTemplateLoadError`, an IO error) because this error type has to
    /// stay `Copy` and allocation free.
    Source {
        /// Asset whose read failed.
        key: HlodAssetKey,
        /// Stable classification of the source failure.
        code: u32,
    },
}

impl fmt::Display for HlodProxyReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownAsset { key } => write!(
                f,
                "HLOD proxy ({}, {}) has no reader route",
                key.cluster_id, key.level
            ),
            Self::DeclaredBytes {
                key,
                required,
                limit,
            } => write!(
                f,
                "HLOD proxy ({}, {}) declares {required} bytes, above the {limit} byte read limit",
                key.cluster_id, key.level
            ),
            Self::PayloadTooLarge { key, actual, limit } => write!(
                f,
                "HLOD proxy ({}, {}) delivered {actual} bytes into a {limit} byte reservation",
                key.cluster_id, key.level
            ),
            Self::Source { key, code } => write!(
                f,
                "HLOD proxy ({}, {}) read failed with source code {code}",
                key.cluster_id, key.level
            ),
        }
    }
}

impl core::error::Error for HlodProxyReadError {}

/// Byte source for HLOD proxy assets.
///
/// The two methods split *admitting* a load from *performing* it, so the
/// provider can fail closed on its byte budget before it touches a container.
pub trait HlodProxyReader {
    /// Geometry this reader produces.
    type Geometry: HlodResidentGeometry;

    /// Declares an upper bound of the payload for `key`.
    ///
    /// The provider reserves exactly this many bytes before the read, so the
    /// bound must be honest: a read that delivers more is rejected rather than
    /// silently overrunning the byte budget.
    ///
    /// # Errors
    ///
    /// Returns [`HlodProxyReadError::UnknownAsset`] when the reader has no
    /// route for `key`, and any other cause the source can already report
    /// before reading.
    fn declared_bytes(&self, key: HlodAssetKey) -> Result<u64, HlodProxyReadError>;

    /// Reads the payload of `key`, charging it against `limit`.
    ///
    /// # Errors
    ///
    /// Returns [`HlodProxyReadError::PayloadTooLarge`] when the delivered
    /// payload exceeds `limit`, and [`HlodProxyReadError::Source`] plus any
    /// other variant when the source cannot deliver a complete payload.
    fn read(&mut self, key: HlodAssetKey, limit: u64)
        -> Result<Self::Geometry, HlodProxyReadError>;
}

/// In-memory proxy reader used by hosts that publish bytes directly.
///
/// It stores one payload per key and charges exactly the payload length, which
/// is the reference behaviour every other reader is compared against.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HlodMemoryProxyReader {
    payloads: BTreeMap<HlodAssetKey, Vec<u8>>,
    failures: BTreeMap<HlodAssetKey, HlodProxyReadError>,
}

impl HlodMemoryProxyReader {
    /// Creates an empty reader.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            payloads: BTreeMap::new(),
            failures: BTreeMap::new(),
        }
    }

    /// Publishes one payload for `key`, replacing any previous payload.
    pub fn insert(&mut self, key: HlodAssetKey, payload: Vec<u8>) {
        self.failures.remove(&key);
        self.payloads.insert(key, payload);
    }

    /// Makes `key` unreadable with the given cause, which is how a host
    /// simulates a failing load.
    ///
    /// Only the read fails: the declaration still reports the published size,
    /// exactly like a container route that exists but cannot be decoded.
    pub fn fail(&mut self, key: HlodAssetKey, error: HlodProxyReadError) {
        self.failures.insert(key, error);
    }

    /// Number of published payloads.
    #[must_use]
    pub fn len(&self) -> usize {
        self.payloads.len()
    }

    /// Reports whether no payload is published.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.payloads.is_empty()
    }
}

impl HlodProxyReader for HlodMemoryProxyReader {
    type Geometry = HlodProxyBytes;

    fn declared_bytes(&self, key: HlodAssetKey) -> Result<u64, HlodProxyReadError> {
        match self.payloads.get(&key) {
            Some(payload) => Ok(payload.len() as u64),
            None => Err(HlodProxyReadError::UnknownAsset { key }),
        }
    }

    fn read(
        &mut self,
        key: HlodAssetKey,
        limit: u64,
    ) -> Result<Self::Geometry, HlodProxyReadError> {
        if let Some(error) = self.failures.get(&key) {
            return Err(*error);
        }
        match self.payloads.get(&key) {
            Some(payload) => {
                let actual = payload.len() as u64;
                if actual > limit {
                    return Err(HlodProxyReadError::PayloadTooLarge { key, actual, limit });
                }
                Ok(HlodProxyBytes::new(payload.clone()))
            }
            None => Err(HlodProxyReadError::UnknownAsset { key }),
        }
    }
}

/// Destruction counter shared by a provider and every resident proxy it issued.
#[derive(Debug, Default)]
struct HlodReleaseTally {
    destroyed: AtomicU64,
}

impl HlodReleaseTally {
    fn note_destroyed(&self) {
        self.destroyed.fetch_add(1, Ordering::Relaxed);
    }

    fn destroyed(&self) -> u64 {
        self.destroyed.load(Ordering::Relaxed)
    }
}

/// One resident proxy payload.
///
/// The value is only reachable through [`HlodProxyHandle`]; dropping the last
/// handle drops this struct, which increments the provider's destruction
/// counter before the geometry is released.
struct HlodResidentProxy<G> {
    key: HlodAssetKey,
    geometry: G,
    tally: Arc<HlodReleaseTally>,
}

impl<G> Drop for HlodResidentProxy<G> {
    fn drop(&mut self) {
        self.tally.note_destroyed();
    }
}

/// Shared ownership token of one resident HLOD proxy.
///
/// Cloning a handle adds a reference; the provider can only release the asset
/// once every clone is gone. Equality is pointer identity on the resident
/// allocation, so two handles are equal exactly when they name the same
/// residency rather than two different loads of the same key.
pub struct HlodProxyHandle<G> {
    inner: Arc<HlodResidentProxy<G>>,
}

impl<G> Clone for HlodProxyHandle<G> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<G> PartialEq for HlodProxyHandle<G> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl<G> Eq for HlodProxyHandle<G> {}

impl<G> fmt::Debug for HlodProxyHandle<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HlodProxyHandle")
            .field("key", &self.inner.key)
            .field("references", &Arc::strong_count(&self.inner))
            .finish()
    }
}

impl<G: HlodResidentGeometry> HlodProxyHandle<G> {
    /// Asset this handle keeps resident.
    #[must_use]
    pub fn key(&self) -> HlodAssetKey {
        self.inner.key
    }

    /// Borrows the resident geometry.
    #[must_use]
    pub fn geometry(&self) -> &G {
        &self.inner.geometry
    }

    /// Number of live handles of this residency, including the provider's.
    ///
    /// A value of `1` means the provider's resident table holds the only
    /// reference and the asset can be released; a larger value names exactly
    /// how many consumers still display or inspect it.
    #[must_use]
    pub fn references(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Bytes this residency charges against the byte budget.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.inner.geometry.byte_len()
    }

    /// Content digest of the resident geometry.
    #[must_use]
    pub fn digest(&self) -> u64 {
        self.inner.geometry.digest()
    }
}

/// Fail-closed admission limits of one [`HlodProxyProvider`].
///
/// Every limit is checked *before* the provider mutates any state, so a denial
/// leaves the residency table, the byte accounting and the unload queue
/// untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProviderBudget {
    /// Maximum number of loads reserved but not yet committed.
    pub max_in_flight_loads: usize,
    /// Maximum number of resident handles.
    pub max_handles: usize,
    /// Maximum resident payload bytes.
    pub max_bytes: u64,
    /// Maximum length of the deferred-unload queue.
    pub max_deferred_unloads: usize,
}

impl HlodProviderBudget {
    /// Creates a budget from its four limits.
    #[must_use]
    pub const fn new(
        max_in_flight_loads: usize,
        max_handles: usize,
        max_bytes: u64,
        max_deferred_unloads: usize,
    ) -> Self {
        Self {
            max_in_flight_loads,
            max_handles,
            max_bytes,
            max_deferred_unloads,
        }
    }

    /// A budget that admits every load a `usize`/`u64` can express.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_in_flight_loads: usize::MAX,
            max_handles: usize::MAX,
            max_bytes: u64::MAX,
            max_deferred_unloads: usize::MAX,
        }
    }
}

/// Cumulative provider counters, distinct from the live gauges in
/// [`HlodProviderUsage`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodProviderCounters {
    /// Payload reads that produced a new residency.
    pub reads: u64,
    /// Loads that found the asset already resident.
    pub reuse_hits: u64,
    /// Residencies released by [`HlodProxyProvider::unload`].
    pub releases: u64,
    /// Deferred unloads released by [`HlodProxyProvider::drain_unloads`].
    pub drained: u64,
    /// Reads that failed and rolled their reservation back.
    pub read_failures: u64,
    /// Deferred unloads cancelled because the asset was loaded again.
    pub reload_cancels: u64,
}

/// Snapshot of the provider's live gauges and cumulative counters.
///
/// Two snapshots compare equal exactly when the observable residency state is
/// the same, which is how the budget tests prove that a denial changed nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProviderUsage {
    /// Loads reserved but not yet committed.
    pub in_flight_loads: usize,
    /// Resident handles.
    pub handles: usize,
    /// Resident payload bytes.
    pub bytes: u64,
    /// Bytes reserved by in-flight loads.
    pub reserved_bytes: u64,
    /// Entries in the deferred-unload queue.
    pub deferred_unloads: usize,
    /// High-water mark of [`Self::handles`].
    pub peak_handles: usize,
    /// High-water mark of [`Self::bytes`].
    pub peak_bytes: u64,
    /// Residencies destroyed so far, counted by [`HlodResidentProxy`] drops.
    pub destroyed: u64,
    /// Cumulative counters.
    pub counters: HlodProviderCounters,
}

/// Explicit result of admitting or completing one load.
pub enum HlodLoadTicket<G> {
    /// The asset was already resident; completing the ticket reports a reuse
    /// and performs no read.
    Resident(HlodProxyHandle<G>),
    /// An in-flight slot and `reserved_bytes` are held until the ticket is
    /// completed or aborted.
    Reserved {
        /// Asset this reservation belongs to.
        key: HlodAssetKey,
        /// Bytes the read may fill.
        reserved_bytes: u64,
    },
}

impl<G: HlodResidentGeometry> HlodLoadTicket<G> {
    /// Asset this ticket belongs to.
    #[must_use]
    pub fn key(&self) -> HlodAssetKey {
        match self {
            Self::Resident(handle) => handle.key(),
            Self::Reserved { key, .. } => *key,
        }
    }

    /// Reports whether the ticket was issued for an already resident asset.
    #[must_use]
    pub fn is_resident(&self) -> bool {
        matches!(self, Self::Resident(_))
    }

    /// Bytes this reservation holds in the byte budget.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        match self {
            Self::Resident(_) => 0,
            Self::Reserved { reserved_bytes, .. } => *reserved_bytes,
        }
    }
}

impl<G: HlodResidentGeometry> fmt::Debug for HlodLoadTicket<G> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resident(handle) => formatter
                .debug_tuple("Resident")
                .field(&handle.key())
                .finish(),
            Self::Reserved {
                key,
                reserved_bytes,
            } => formatter
                .debug_struct("Reserved")
                .field("key", key)
                .field("reserved_bytes", reserved_bytes)
                .finish(),
        }
    }
}

/// Outcome of a completed load.
pub enum HlodLoadOutcome<G> {
    /// The payload was read and a new residency was published.
    Loaded(HlodProxyHandle<G>),
    /// The asset was already resident; no read happened.
    Reused(HlodProxyHandle<G>),
}

impl<G: HlodResidentGeometry> HlodLoadOutcome<G> {
    /// The handle of the loaded or reused residency.
    #[must_use]
    pub fn handle(self) -> HlodProxyHandle<G> {
        match self {
            Self::Loaded(handle) | Self::Reused(handle) => handle,
        }
    }

    /// Reports whether this outcome reused an existing residency.
    #[must_use]
    pub fn is_reused(&self) -> bool {
        matches!(self, Self::Reused(_))
    }
}

impl<G: HlodResidentGeometry> fmt::Debug for HlodLoadOutcome<G> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, handle) = match self {
            Self::Loaded(handle) => ("Loaded", handle),
            Self::Reused(handle) => ("Reused", handle),
        };
        formatter.debug_tuple(name).field(&handle.key()).finish()
    }
}

/// Outcome of a direct or deferred unload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodUnloadOutcome {
    /// The residency was destroyed; its payload is gone.
    Released {
        /// Asset that was released.
        key: HlodAssetKey,
        /// Bytes that stopped charging the budget.
        bytes: u64,
    },
    /// Nothing was resident for the key, so nothing had to be released.
    AlreadyAbsent {
        /// Asset that was not resident.
        key: HlodAssetKey,
    },
    /// The asset is queued for release once its last handle is dropped.
    Deferred {
        /// Asset that is queued.
        key: HlodAssetKey,
        /// Handles that still reference the asset.
        references: usize,
    },
}

/// Result of one deferred-unload drain pass.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodUnloadDrain {
    /// Assets destroyed by this pass.
    pub released: usize,
    /// Assets still queued because references remain.
    pub remaining: usize,
}

/// Explicit provider failure.
///
/// Every budget variant is produced before any state change, and
/// [`Self::StillReferenced`] is produced instead of destroying a displayed
/// asset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodProviderError {
    /// Admitting one more load would exceed the in-flight budget.
    InFlightBudget {
        /// Configured limit.
        limit: usize,
    },
    /// Admitting one more residence would exceed the handle budget.
    HandleBudget {
        /// Configured limit.
        limit: usize,
    },
    /// Admitting one more payload would exceed the byte budget.
    ByteBudget {
        /// Bytes the admission requires.
        required: u64,
        /// Configured limit.
        limit: u64,
    },
    /// Queueing one more deferred unload would exceed the queue budget.
    UnloadQueueBudget {
        /// Configured limit.
        limit: usize,
    },
    /// The asset is still referenced by a live handle and must not be dropped.
    StillReferenced {
        /// Asset that was protected.
        key: HlodAssetKey,
        /// Live handles besides the provider's own table handle.
        references: usize,
    },
    /// No residency and no reservation exists for the key.
    UnknownAsset {
        /// Asset that is neither resident nor in flight.
        key: HlodAssetKey,
    },
    /// The asset has a reservation in flight, so it cannot be unloaded yet.
    InFlight {
        /// Asset with an outstanding reservation.
        key: HlodAssetKey,
    },
    /// A second reservation was requested for an asset already being read.
    DuplicateReservation {
        /// Asset with an outstanding reservation.
        key: HlodAssetKey,
    },
    /// The byte source failed; the reservation was rolled back.
    Read(HlodProxyReadError),
    /// A counter would overflow.
    ArithmeticOverflow,
}

impl HlodProviderError {
    /// Reports whether this failure is one of the four budget denials.
    ///
    /// A caller that stops issuing work on a denial (the fail-closed policy)
    /// uses this to tell "the budget is full, stop for now" apart from "this
    /// asset is broken, skip it".
    #[must_use]
    pub const fn is_budget_denial(&self) -> bool {
        matches!(
            self,
            Self::InFlightBudget { .. }
                | Self::HandleBudget { .. }
                | Self::ByteBudget { .. }
                | Self::UnloadQueueBudget { .. }
        )
    }

    /// Reports whether this failure says the asset is already resident or in
    /// flight rather than that the load itself is impossible.
    #[must_use]
    pub const fn is_residency_conflict(&self) -> bool {
        matches!(
            self,
            Self::DuplicateReservation { .. } | Self::InFlight { .. }
        )
    }
}

impl fmt::Display for HlodProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InFlightBudget { limit } => {
                write!(f, "HLOD in-flight load budget of {limit} is exhausted")
            }
            Self::HandleBudget { limit } => {
                write!(f, "HLOD handle budget of {limit} is exhausted")
            }
            Self::ByteBudget { required, limit } => write!(
                f,
                "HLOD byte budget of {limit} cannot admit {required} more bytes"
            ),
            Self::UnloadQueueBudget { limit } => {
                write!(f, "HLOD deferred unload queue of {limit} is full")
            }
            Self::StillReferenced { key, references } => write!(
                f,
                "HLOD proxy ({}, {}) is still referenced by {references} handles",
                key.cluster_id, key.level
            ),
            Self::UnknownAsset { key } => write!(
                f,
                "HLOD proxy ({}, {}) is neither resident nor in flight",
                key.cluster_id, key.level
            ),
            Self::InFlight { key } => write!(
                f,
                "HLOD proxy ({}, {}) has a load in flight",
                key.cluster_id, key.level
            ),
            Self::DuplicateReservation { key } => write!(
                f,
                "HLOD proxy ({}, {}) is already being loaded",
                key.cluster_id, key.level
            ),
            Self::Read(error) => write!(f, "HLOD proxy read failed: {error}"),
            Self::ArithmeticOverflow => write!(f, "HLOD provider accounting overflowed"),
        }
    }
}

impl core::error::Error for HlodProviderError {}

impl From<HlodProxyReadError> for HlodProviderError {
    fn from(error: HlodProxyReadError) -> Self {
        Self::Read(error)
    }
}

/// Residency contract for HLOD proxy assets.
///
/// Loading is split into [`Self::begin_load`] and [`Self::finish_load`] so a
/// host can reserve capacity now and complete the read later; [`Self::load`]
/// is the synchronous pair for callers that do not need the gap. Both phases
/// are idempotent in the sense that a key which is already resident is never
/// read twice: [`Self::begin_load`] returns a ticket that reports a reuse.
pub trait HlodProxyProvider {
    /// Geometry this provider hands out.
    type Geometry: HlodResidentGeometry;

    /// Admits one load, reserving its in-flight slot and declared bytes.
    ///
    /// # Errors
    ///
    /// Returns the budget variant that refused the admission, or
    /// [`HlodProviderError::DuplicateReservation`] when the key is already in
    /// flight. The provider state is unchanged on every error.
    fn begin_load(
        &mut self,
        key: HlodAssetKey,
    ) -> Result<HlodLoadTicket<Self::Geometry>, HlodProviderError>;

    /// Completes a reservation, reading the payload at most once.
    ///
    /// # Errors
    ///
    /// Returns [`HlodProviderError::Read`] when the source fails; the
    /// reservation is rolled back and no residency is published.
    fn finish_load(
        &mut self,
        ticket: HlodLoadTicket<Self::Geometry>,
    ) -> Result<HlodLoadOutcome<Self::Geometry>, HlodProviderError>;

    /// Releases a reservation without reading, leaving no trace.
    fn abort_load(&mut self, ticket: HlodLoadTicket<Self::Geometry>);

    /// Loads `key` synchronously.
    ///
    /// # Errors
    ///
    /// Returns whatever [`Self::begin_load`] or [`Self::finish_load`] reports.
    fn load(
        &mut self,
        key: HlodAssetKey,
    ) -> Result<HlodLoadOutcome<Self::Geometry>, HlodProviderError> {
        let ticket = self.begin_load(key)?;
        self.finish_load(ticket)
    }

    /// Returns a live handle for `key` without loading it.
    ///
    /// The returned handle counts as a reference, so the caller must drop it
    /// before the asset can be released.
    fn handle(&self, key: HlodAssetKey) -> Option<HlodProxyHandle<Self::Geometry>>;

    /// Destroys a residency, refusing while any handle still references it.
    ///
    /// # Errors
    ///
    /// Returns [`HlodProviderError::StillReferenced`] when a handle besides the
    /// provider's own is alive, and [`HlodProviderError::InFlight`] when the key
    /// has an outstanding reservation.
    fn unload(&mut self, key: HlodAssetKey) -> Result<HlodUnloadOutcome, HlodProviderError>;

    /// Releases `key` now if it is unreferenced, otherwise queues it.
    ///
    /// # Errors
    ///
    /// Returns [`HlodProviderError::UnloadQueueBudget`] when the queue is full
    /// and the asset cannot be released immediately.
    fn defer_unload(&mut self, key: HlodAssetKey) -> Result<HlodUnloadOutcome, HlodProviderError>;

    /// Retries every queued release once, in ascending key order.
    fn drain_unloads(&mut self) -> HlodUnloadDrain;

    /// Snapshot of the live gauges and cumulative counters.
    fn usage(&self) -> HlodProviderUsage;
}

/// General [`HlodProxyProvider`] over a byte source.
pub struct HlodResidencyProvider<R: HlodProxyReader> {
    reader: R,
    budget: HlodProviderBudget,
    residents: BTreeMap<HlodAssetKey, Arc<HlodResidentProxy<R::Geometry>>>,
    reservations: BTreeMap<HlodAssetKey, u64>,
    deferred: BTreeSet<HlodAssetKey>,
    bytes: u64,
    reserved_bytes: u64,
    peak_handles: usize,
    peak_bytes: u64,
    tally: Arc<HlodReleaseTally>,
    counters: HlodProviderCounters,
}

impl<R: HlodProxyReader> HlodResidencyProvider<R> {
    /// Creates a provider over `reader` with explicit budgets.
    #[must_use]
    pub fn new(reader: R, budget: HlodProviderBudget) -> Self {
        Self {
            reader,
            budget,
            residents: BTreeMap::new(),
            reservations: BTreeMap::new(),
            deferred: BTreeSet::new(),
            bytes: 0,
            reserved_bytes: 0,
            peak_handles: 0,
            peak_bytes: 0,
            tally: Arc::new(HlodReleaseTally::default()),
            counters: HlodProviderCounters::default(),
        }
    }

    /// Configured budgets.
    #[must_use]
    pub const fn budget(&self) -> HlodProviderBudget {
        self.budget
    }

    /// Borrows the byte source.
    #[must_use]
    pub const fn reader(&self) -> &R {
        &self.reader
    }

    /// Mutably borrows the byte source, for callers that reconfigure routes.
    pub fn reader_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Number of entries waiting in the deferred-unload queue.
    #[must_use]
    pub fn deferred_len(&self) -> usize {
        self.deferred.len()
    }

    /// Keys waiting in the deferred-unload queue, in ascending order.
    pub fn deferred_keys(&self) -> impl Iterator<Item = HlodAssetKey> + '_ {
        self.deferred.iter().copied()
    }

    /// Releases one residency whose table handle is the only one left.
    fn release_resident(&mut self, key: HlodAssetKey) -> Option<HlodUnloadOutcome> {
        let entry = self.residents.get(&key)?;
        let bytes = entry.geometry.byte_len();
        if Arc::strong_count(entry) > 1 {
            return None;
        }
        if self.residents.remove(&key).is_some() {
            self.bytes = self.bytes.saturating_sub(bytes);
            self.counters.releases = self.counters.releases.saturating_add(1);
            return Some(HlodUnloadOutcome::Released { key, bytes });
        }
        None
    }

    /// Rolls one reservation back without publishing anything.
    fn rollback(&mut self, key: HlodAssetKey, reserved_bytes: u64) {
        if self.reservations.remove(&key).is_some() {
            self.reserved_bytes = self.reserved_bytes.saturating_sub(reserved_bytes);
        }
    }

    /// Registers a completed payload, publishing the resident handle.
    fn publish(
        &mut self,
        key: HlodAssetKey,
        geometry: R::Geometry,
        reserved_bytes: u64,
    ) -> Result<HlodLoadOutcome<R::Geometry>, HlodProviderError> {
        let actual = geometry.byte_len();
        let committed = self
            .bytes
            .checked_add(actual)
            .ok_or(HlodProviderError::ArithmeticOverflow)?;
        if actual > reserved_bytes {
            self.rollback(key, reserved_bytes);
            self.counters.read_failures = self.counters.read_failures.saturating_add(1);
            return Err(HlodProviderError::Read(
                HlodProxyReadError::PayloadTooLarge {
                    key,
                    actual,
                    limit: reserved_bytes,
                },
            ));
        }
        if committed > self.budget.max_bytes {
            self.rollback(key, reserved_bytes);
            return Err(HlodProviderError::ByteBudget {
                required: committed,
                limit: self.budget.max_bytes,
            });
        }
        self.rollback(key, reserved_bytes);
        let resident = Arc::new(HlodResidentProxy {
            key,
            geometry,
            tally: Arc::clone(&self.tally),
        });
        self.residents.insert(key, Arc::clone(&resident));
        self.bytes = committed;
        self.peak_bytes = self.peak_bytes.max(committed);
        self.peak_handles = self.peak_handles.max(self.residents.len());
        self.counters.reads = self.counters.reads.saturating_add(1);
        Ok(HlodLoadOutcome::Loaded(HlodProxyHandle { inner: resident }))
    }
}

impl<R: HlodProxyReader> HlodProxyProvider for HlodResidencyProvider<R> {
    type Geometry = R::Geometry;

    fn begin_load(
        &mut self,
        key: HlodAssetKey,
    ) -> Result<HlodLoadTicket<Self::Geometry>, HlodProviderError> {
        if let Some(entry) = self.residents.get(&key) {
            let handle = HlodProxyHandle {
                inner: Arc::clone(entry),
            };
            if self.deferred.remove(&key) {
                self.counters.reload_cancels = self.counters.reload_cancels.saturating_add(1);
            }
            return Ok(HlodLoadTicket::Resident(handle));
        }
        if self.reservations.contains_key(&key) {
            return Err(HlodProviderError::DuplicateReservation { key });
        }
        let in_flight = self.reservations.len().saturating_add(1);
        if in_flight > self.budget.max_in_flight_loads {
            return Err(HlodProviderError::InFlightBudget {
                limit: self.budget.max_in_flight_loads,
            });
        }
        let handles = self.residents.len().saturating_add(1);
        if handles > self.budget.max_handles {
            return Err(HlodProviderError::HandleBudget {
                limit: self.budget.max_handles,
            });
        }
        let declared = self.reader.declared_bytes(key)?;
        if declared > self.reader_limit() {
            return Err(HlodProviderError::Read(HlodProxyReadError::DeclaredBytes {
                key,
                required: declared,
                limit: self.reader_limit(),
            }));
        }
        let required = self
            .bytes
            .checked_add(self.reserved_bytes)
            .and_then(|total| total.checked_add(declared))
            .ok_or(HlodProviderError::ArithmeticOverflow)?;
        if required > self.budget.max_bytes {
            return Err(HlodProviderError::ByteBudget {
                required,
                limit: self.budget.max_bytes,
            });
        }
        self.reservations.insert(key, declared);
        self.reserved_bytes = self.reserved_bytes.saturating_add(declared);
        Ok(HlodLoadTicket::Reserved {
            key,
            reserved_bytes: declared,
        })
    }

    fn finish_load(
        &mut self,
        ticket: HlodLoadTicket<Self::Geometry>,
    ) -> Result<HlodLoadOutcome<Self::Geometry>, HlodProviderError> {
        match ticket {
            HlodLoadTicket::Resident(handle) => {
                self.counters.reuse_hits = self.counters.reuse_hits.saturating_add(1);
                Ok(HlodLoadOutcome::Reused(handle))
            }
            HlodLoadTicket::Reserved {
                key,
                reserved_bytes,
            } => match self.reader.read(key, reserved_bytes) {
                Ok(geometry) => self.publish(key, geometry, reserved_bytes),
                Err(error) => {
                    self.rollback(key, reserved_bytes);
                    self.counters.read_failures = self.counters.read_failures.saturating_add(1);
                    Err(HlodProviderError::Read(error))
                }
            },
        }
    }

    fn abort_load(&mut self, ticket: HlodLoadTicket<Self::Geometry>) {
        if let HlodLoadTicket::Reserved {
            key,
            reserved_bytes,
        } = ticket
        {
            self.rollback(key, reserved_bytes);
        }
    }

    fn handle(&self, key: HlodAssetKey) -> Option<HlodProxyHandle<Self::Geometry>> {
        self.residents.get(&key).map(|entry| HlodProxyHandle {
            inner: Arc::clone(entry),
        })
    }

    fn unload(&mut self, key: HlodAssetKey) -> Result<HlodUnloadOutcome, HlodProviderError> {
        if self.reservations.contains_key(&key) {
            return Err(HlodProviderError::InFlight { key });
        }
        if !self.residents.contains_key(&key) {
            return Ok(HlodUnloadOutcome::AlreadyAbsent { key });
        }
        match self.release_resident(key) {
            Some(outcome) => {
                self.deferred.remove(&key);
                Ok(outcome)
            }
            None => {
                let references = self
                    .residents
                    .get(&key)
                    .map(|entry| Arc::strong_count(entry).saturating_sub(1))
                    .unwrap_or_default();
                Err(HlodProviderError::StillReferenced { key, references })
            }
        }
    }

    fn defer_unload(&mut self, key: HlodAssetKey) -> Result<HlodUnloadOutcome, HlodProviderError> {
        if self.reservations.contains_key(&key) {
            return Err(HlodProviderError::InFlight { key });
        }
        let Some(entry) = self.residents.get(&key) else {
            return Ok(HlodUnloadOutcome::AlreadyAbsent { key });
        };
        let references = Arc::strong_count(entry).saturating_sub(1);
        if references == 0 {
            self.deferred.remove(&key);
            if let Some(outcome) = self.release_resident(key) {
                return Ok(outcome);
            }
        }
        if self.deferred.contains(&key) {
            return Ok(HlodUnloadOutcome::Deferred { key, references });
        }
        if self.deferred.len().saturating_add(1) > self.budget.max_deferred_unloads {
            return Err(HlodProviderError::UnloadQueueBudget {
                limit: self.budget.max_deferred_unloads,
            });
        }
        self.deferred.insert(key);
        Ok(HlodUnloadOutcome::Deferred { key, references })
    }

    fn drain_unloads(&mut self) -> HlodUnloadDrain {
        let pending: Vec<HlodAssetKey> = self.deferred.iter().copied().collect();
        let mut released = 0usize;
        for key in pending {
            let free = self
                .residents
                .get(&key)
                .is_some_and(|entry| Arc::strong_count(entry) == 1);
            if free && self.release_resident(key).is_some() {
                self.deferred.remove(&key);
                released = released.saturating_add(1);
                self.counters.drained = self.counters.drained.saturating_add(1);
            }
        }
        self.deferred.retain(|key| self.residents.contains_key(key));
        HlodUnloadDrain {
            released,
            remaining: self.deferred.len(),
        }
    }

    fn usage(&self) -> HlodProviderUsage {
        HlodProviderUsage {
            in_flight_loads: self.reservations.len(),
            handles: self.residents.len(),
            bytes: self.bytes,
            reserved_bytes: self.reserved_bytes,
            deferred_unloads: self.deferred.len(),
            peak_handles: self.peak_handles,
            peak_bytes: self.peak_bytes,
            destroyed: self.tally.destroyed(),
            counters: self.counters,
        }
    }
}

impl<R: HlodProxyReader> HlodResidencyProvider<R> {
    /// Largest payload the reader may deliver under the byte budget.
    fn reader_limit(&self) -> u64 {
        self.budget.max_bytes
    }
}

/// One cluster's display decision for a frame.
///
/// The world policy publishes `display_level` once a level is *ready*, and
/// `retained_levels` names the levels it still keeps resident (ready or
/// requested). The ledger releases exactly the levels that are neither.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodDisplayUpdate<'a> {
    /// Cluster this update describes.
    pub cluster_id: u64,
    /// Level the policy currently displays, when it has one.
    pub display_level: Option<u32>,
    /// Levels the policy keeps resident this frame.
    pub retained_levels: &'a [u32],
}

/// One state change the ledger performed, in execution order.
///
/// The ordering is the no-gap proof: a frame always emits the load of a new
/// display level before the switch that installs it and before the release of
/// the level it replaces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodLedgerAction {
    /// A display level was read and became resident.
    Loaded {
        /// Asset that was read.
        key: HlodAssetKey,
    },
    /// A display level was already resident and was adopted.
    Reused {
        /// Asset that was adopted.
        key: HlodAssetKey,
    },
    /// The displayed level of one cluster changed.
    DisplaySwitched {
        /// Cluster that switched.
        cluster_id: u64,
        /// Level displayed before the switch.
        from: Option<u32>,
        /// Level displayed after the switch.
        to: u32,
    },
    /// The displayed level of one cluster did not change.
    DisplayHeld {
        /// Cluster that stayed displayed.
        cluster_id: u64,
        /// Level that stayed displayed.
        level: u32,
    },
    /// A load failed, so the cluster kept its previous display level.
    LoadFailed {
        /// Asset whose load failed.
        key: HlodAssetKey,
        /// Cause of the failure.
        error: HlodProviderError,
    },
    /// A level was destroyed immediately.
    Released {
        /// Asset that was destroyed.
        key: HlodAssetKey,
    },
    /// A level was queued because a handle still references it.
    DeferredUnload {
        /// Asset that is queued.
        key: HlodAssetKey,
        /// Handles that still reference it.
        references: usize,
    },
    /// A release was refused, so the level stayed resident.
    UnloadFailed {
        /// Asset whose release was refused.
        key: HlodAssetKey,
        /// Cause of the refusal.
        error: HlodProviderError,
    },
}

/// Ordered actions and resulting display state of one ledger frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodLedgerFrame {
    /// Tick this frame was applied for.
    pub tick: u64,
    /// Actions in execution order.
    pub actions: Vec<HlodLedgerAction>,
    /// Displayed levels after the frame, in ascending cluster order.
    pub displayed: Vec<(u64, u32)>,
}

impl HlodLedgerFrame {
    /// Position of the first action accepted by `filter`.
    #[must_use]
    pub fn position(&self, filter: impl Fn(&HlodLedgerAction) -> bool) -> Option<usize> {
        self.actions.iter().position(filter)
    }

    /// Number of actions this frame performed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.actions.len()
    }

    /// Reports whether the frame performed no action.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }
}

/// Cumulative ledger counters.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodLedgerTotals {
    /// Frames applied.
    pub frames: u64,
    /// Display switches performed.
    pub switches: u64,
    /// Display levels read through the provider.
    pub loads: u64,
    /// Display levels adopted from the provider's resident set.
    pub reuse_hits: u64,
    /// Loads that failed and left the display untouched.
    pub load_failures: u64,
    /// Levels destroyed immediately.
    pub releases: u64,
    /// Levels queued behind a live reference.
    pub deferrals: u64,
    /// Releases refused because a reference survived outside the ledger.
    pub unload_failures: u64,
}

/// No-gap display state machine for a set of HLOD clusters.
///
/// The ledger owns one display handle per cluster and one handle per resident
/// level it tracks. A frame never removes a level before its replacement is in
/// place: phase one reads every newly displayed level, phase two installs the
/// new display handles, and only phase three releases what nobody retains.
pub struct HlodDisplayLedger<G> {
    handles: BTreeMap<HlodAssetKey, HlodProxyHandle<G>>,
    displays: BTreeMap<u64, HlodDisplaySlot<G>>,
    frame: u64,
    totals: HlodLedgerTotals,
}

struct HlodDisplaySlot<G> {
    level: u32,
    handle: HlodProxyHandle<G>,
}

impl<G: HlodResidentGeometry> Default for HlodDisplayLedger<G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G: HlodResidentGeometry> HlodDisplayLedger<G> {
    /// Creates an empty ledger.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handles: BTreeMap::new(),
            displays: BTreeMap::new(),
            frame: 0,
            totals: HlodLedgerTotals {
                frames: 0,
                switches: 0,
                loads: 0,
                reuse_hits: 0,
                load_failures: 0,
                releases: 0,
                deferrals: 0,
                unload_failures: 0,
            },
        }
    }

    /// Level currently displayed by `cluster_id`.
    #[must_use]
    pub fn display(&self, cluster_id: u64) -> Option<u32> {
        self.displays.get(&cluster_id).map(|slot| slot.level)
    }

    /// Handle currently installed as the display level of `cluster_id`.
    #[must_use]
    pub fn display_handle(&self, cluster_id: u64) -> Option<&HlodProxyHandle<G>> {
        self.displays.get(&cluster_id).map(|slot| &slot.handle)
    }

    /// Handle the ledger holds for one asset, whether displayed or retained.
    #[must_use]
    pub fn handle(&self, key: HlodAssetKey) -> Option<&HlodProxyHandle<G>> {
        self.handles.get(&key)
    }

    /// Handles the ledger holds, in ascending key order.
    pub fn resident_keys(&self) -> impl Iterator<Item = HlodAssetKey> + '_ {
        self.handles.keys().copied()
    }

    /// Number of levels the ledger keeps resident.
    #[must_use]
    pub fn resident_len(&self) -> usize {
        self.handles.len()
    }

    /// Displayed levels, in ascending cluster order.
    #[must_use]
    pub fn displayed_levels(&self) -> Vec<(u64, u32)> {
        self.displays
            .iter()
            .map(|(cluster_id, slot)| (*cluster_id, slot.level))
            .collect()
    }

    /// Cumulative counters.
    #[must_use]
    pub const fn totals(&self) -> HlodLedgerTotals {
        self.totals
    }

    /// Frames applied so far.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frame
    }

    /// Proves that every displayed level still has a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`HlodResidencyError::DisplayWithoutHandle`] when a cluster
    /// displays a level whose handle is missing, which is the residency gap
    /// this module exists to prevent.
    pub fn verify_no_gap(&self) -> Result<(), HlodResidencyError> {
        for (cluster_id, slot) in &self.displays {
            let key = HlodAssetKey::new(*cluster_id, slot.level);
            match self.handles.get(&key) {
                Some(handle) if *handle == slot.handle => {}
                _ => {
                    return Err(HlodResidencyError::DisplayWithoutHandle {
                        cluster_id: *cluster_id,
                        level: slot.level,
                    });
                }
            }
        }
        Ok(())
    }

    /// Applies one frame of display updates.
    ///
    /// The three phases are what makes a switch gap-free:
    ///
    /// 1. **acquire** every level that a cluster is about to display, reading it
    ///    if the ledger does not hold it yet,
    /// 2. **switch** the display slot, which drops the previous display handle
    ///    only after the new one is installed,
    /// 3. **release** every held level that is neither displayed nor retained.
    ///
    /// A failed acquire is reported as [`HlodLedgerAction::LoadFailed`] and the
    /// cluster keeps its previous display level; the frame is never aborted.
    pub fn frame<P>(
        &mut self,
        provider: &mut P,
        tick: u64,
        updates: &[HlodDisplayUpdate<'_>],
    ) -> HlodLedgerFrame
    where
        P: HlodProxyProvider<Geometry = G>,
    {
        let mut ordered: Vec<HlodDisplayUpdate<'_>> = updates.to_vec();
        ordered.sort_by_key(|update| update.cluster_id);
        ordered.dedup_by_key(|update| update.cluster_id);
        let mut actions: Vec<HlodLedgerAction> = Vec::new();

        // Phase 1: acquire the display handle of every switching cluster.
        let mut planned: Vec<(u64, u32)> = Vec::new();
        for update in &ordered {
            let Some(level) = update.display_level else {
                continue;
            };
            let key = HlodAssetKey::new(update.cluster_id, level);
            let displayed = self.display(update.cluster_id);
            let missing = !self.handles.contains_key(&key);
            if displayed == Some(level) && !missing {
                actions.push(HlodLedgerAction::DisplayHeld {
                    cluster_id: update.cluster_id,
                    level,
                });
                continue;
            }
            if missing {
                match provider.load(key) {
                    Ok(outcome) => {
                        let reused = outcome.is_reused();
                        let handle = outcome.handle();
                        self.handles.insert(key, handle);
                        if reused {
                            self.totals.reuse_hits = self.totals.reuse_hits.saturating_add(1);
                            actions.push(HlodLedgerAction::Reused { key });
                        } else {
                            self.totals.loads = self.totals.loads.saturating_add(1);
                            actions.push(HlodLedgerAction::Loaded { key });
                        }
                    }
                    Err(error) => {
                        self.totals.load_failures = self.totals.load_failures.saturating_add(1);
                        actions.push(HlodLedgerAction::LoadFailed { key, error });
                        continue;
                    }
                }
            }
            if displayed == Some(level) {
                actions.push(HlodLedgerAction::DisplayHeld {
                    cluster_id: update.cluster_id,
                    level,
                });
            } else {
                planned.push((update.cluster_id, level));
            }
        }

        // Phase 2: install the new display handles; the previous slot, and with
        // it the previous display handle, is dropped only now.
        for (cluster_id, level) in planned {
            let key = HlodAssetKey::new(cluster_id, level);
            let Some(handle) = self.handles.get(&key).cloned() else {
                continue;
            };
            let from = self
                .displays
                .insert(cluster_id, HlodDisplaySlot { level, handle })
                .map(|slot| slot.level);
            self.totals.switches = self.totals.switches.saturating_add(1);
            actions.push(HlodLedgerAction::DisplaySwitched {
                cluster_id,
                from,
                to: level,
            });
        }

        // Phase 3: release what nobody displays and nobody retains.
        let mut retained: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
        for update in &ordered {
            let levels = retained.entry(update.cluster_id).or_default();
            for level in update.retained_levels {
                levels.insert(*level);
            }
            if let Some(level) = update.display_level {
                levels.insert(level);
            }
        }
        let present: BTreeSet<u64> = ordered.iter().map(|update| update.cluster_id).collect();
        let departed: Vec<u64> = self
            .displays
            .keys()
            .copied()
            .filter(|cluster_id| !present.contains(cluster_id))
            .collect();
        for cluster_id in departed {
            self.displays.remove(&cluster_id);
        }
        let mut releasing: Vec<HlodAssetKey> = Vec::new();
        for key in self.handles.keys() {
            let cluster_present = present.contains(&key.cluster_id);
            let level_retained = retained
                .get(&key.cluster_id)
                .is_some_and(|levels| levels.contains(&key.level));
            if !cluster_present || !level_retained {
                releasing.push(*key);
            }
        }
        for key in releasing {
            self.handles.remove(&key);
            match provider.defer_unload(key) {
                Ok(HlodUnloadOutcome::Released { .. })
                | Ok(HlodUnloadOutcome::AlreadyAbsent { .. }) => {
                    self.totals.releases = self.totals.releases.saturating_add(1);
                    actions.push(HlodLedgerAction::Released { key });
                }
                Ok(HlodUnloadOutcome::Deferred { references, .. }) => {
                    self.totals.deferrals = self.totals.deferrals.saturating_add(1);
                    actions.push(HlodLedgerAction::DeferredUnload { key, references });
                }
                Err(error) => {
                    self.totals.unload_failures = self.totals.unload_failures.saturating_add(1);
                    actions.push(HlodLedgerAction::UnloadFailed { key, error });
                }
            }
        }

        self.frame = self.frame.saturating_add(1);
        self.totals.frames = self.totals.frames.saturating_add(1);
        HlodLedgerFrame {
            tick,
            actions,
            displayed: self.displayed_levels(),
        }
    }
}

/// Why the display ledger refused a frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodResidencyError {
    /// A cluster displays a level whose handle is not resident.
    DisplayWithoutHandle {
        /// Cluster with the gap.
        cluster_id: u64,
        /// Level that is displayed.
        level: u32,
    },
}

impl fmt::Display for HlodResidencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DisplayWithoutHandle { cluster_id, level } => write!(
                f,
                "HLOD cluster {cluster_id} displays level {level} without a resident handle"
            ),
        }
    }
}

impl core::error::Error for HlodResidencyError {}

/// FNV-1a digest of one byte payload.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}
