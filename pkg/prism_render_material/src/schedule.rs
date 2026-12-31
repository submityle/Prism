//! Deterministic CPU-side scheduling for material program compilation.
//!
//! A renderer that compiles material programs on demand needs one authority that
//! answers, for every frame, *which* variants to compile and *in what order*.
//! [`CompileScheduler`] is that authority: it clusters requests by
//! [`ArchetypeKey`], coalesces duplicates, prefers variants the frame can
//! actually see, bounds the work admitted per frame and the compiles left in
//! flight, keeps a bounded LRU cache of finished variants, and reports the whole
//! pipeline through [`SchedulerStats`].
//!
//! # What this is, and what it is not
//!
//! This module owns *policy*, not compilation. It never touches a GPU, never
//! builds code, never reads a clock and never allocates anything it does not
//! bound: a [`SchedulePlan`] is a description of work, and the caller is
//! responsible for actually compiling each [`CompileJob`] and reporting back
//! with [`CompileScheduler::complete`]. Because of that split the scheduler is
//! exhaustively testable on a plain CPU, which is the point: dispatch policy is
//! where "why did this frame hitch" questions are answered, and it must be
//! replayable from a log.
//!
//! # Determinism
//!
//! Same inputs must produce the same plan. Concretely:
//!
//! * every collection whose iteration order reaches the plan is a
//!   [`BTreeMap`] keyed by [`ArchetypeKey`], or a slice sorted by an explicit
//!   total order — never a `HashMap`;
//! * jobs are emitted by `(priority, arrival sequence)`, so a plan is a total
//!   order, not a set;
//! * [`CompileScheduler::request_batch`] admits a *set* of requests in a
//!   canonical `(priority, key)` order, so feeding the same set in any order
//!   produces the same sequence numbers and therefore the same plans. Single
//!   [`CompileScheduler::request`] calls keep arrival-order `FIFO` sequencing,
//!   which is what a per-frame call site wants; the batch entry point exists for
//!   replays, tests and editors, where arrival order is not meaningful.
//!
//! # Observable invariants
//!
//! After every call, and therefore at every point a caller can observe:
//!
//! ```text
//! requested       == cache_hits + coalesced + dropped + scheduled + pending
//! requested       == cache_hits + cache_misses
//! scheduled       == completed + in_flight
//! pending         == pending_len()
//! cached          == cached_variants()
//! in_flight       == in_flight_len()
//! ```
//!
//! `requested`, `coalesced`, `scheduled`, `completed`, `dropped`, `cache_hits`,
//! `cache_misses`, `evicted` and `deferred_total` only ever grow; `pending`,
//! `cached` and `in_flight` are gauges. Cache eviction is counted by `evicted`
//! and never by `dropped`: losing a cached variant is a capacity event, while a
//! drop is a request that never got scheduled, and conflating them would make
//! the admission numbers unreadable.
//!
//! # Defaults
//!
//! [`SchedulerLimits::default`] is the policy a shipping renderer starts from:
//! [`DEFAULT_MAX_PENDING`] queued variants, [`DEFAULT_MAX_PER_FRAME`] compiles
//! started per frame, [`DEFAULT_MAX_IN_FLIGHT`] compiles outstanding and
//! [`DEFAULT_CACHE_CAPACITY`] cached variants.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Default number of distinct variants that may wait for compilation.
pub const DEFAULT_MAX_PENDING: usize = 256;

/// Default number of compilation jobs emitted by one [`CompileScheduler::tick`].
pub const DEFAULT_MAX_PER_FRAME: usize = 4;

/// Default number of issued but unfinished compilation jobs.
pub const DEFAULT_MAX_IN_FLIGHT: usize = 2;

/// Default number of finished variants retained by the LRU cache.
pub const DEFAULT_CACHE_CAPACITY: usize = 512;

/// Frames a [`RequestPriority::Visible`] request may wait: it must be issued in
/// the frame that planned it.
pub const VISIBLE_DEADLINE_FRAMES: u64 = 0;

/// Frames a [`RequestPriority::Prefetch`] request may wait before its deadline.
pub const PREFETCH_DEADLINE_FRAMES: u64 = 8;

/// Bit set describing which material features a variant compiles.
///
/// The set is part of [`ArchetypeKey`]: two variants of the same topology that
/// differ in any feature bit are different programs, so they must never
/// coalesce. Bits are stable ABI — a bit may only be added, never renamed,
/// because a persisted key would otherwise silently change meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialFeatureSet(u32);

impl MaterialFeatureSet {
    /// No optional feature: the base program only.
    pub const NONE: Self = Self(0);
    /// Layered substrate composition.
    pub const LAYERED: Self = Self(1 << 0);
    /// Thin-film interference on at least one interface.
    pub const FILM: Self = Self(1 << 1);
    /// Spectral (hero-wavelength) evaluation instead of three-channel.
    pub const SPECTRAL: Self = Self(1 << 2);
    /// Glint / discrete microflake lobe.
    pub const GLINT: Self = Self(1 << 3);
    /// Anisotropic GGX lobe.
    pub const ANISOTROPY: Self = Self(1 << 4);
    /// Per-pixel normal variance / LEAN moment path.
    pub const NORMAL_VARIANCE: Self = Self(1 << 5);
    /// Participating medium scattering.
    pub const MEDIUM_SCATTERING: Self = Self(1 << 6);
    /// Alpha coverage sidecar.
    pub const COVERAGE: Self = Self(1 << 7);
    /// Every feature bit this version defines.
    pub const ALL: Self = Self(0xFF);

    /// Raw bits, for hashing and persistence.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Builds a set from raw bits, rejecting bits this version does not define.
    ///
    /// Rejecting is deliberate: an unknown bit means the producer speaks a
    /// newer feature set, and silently truncating it would coalesce two
    /// genuinely different programs into one compile.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::ALL.0 == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Builds a set from raw bits, dropping bits this version does not define.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Reports whether every bit of `other` is present in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Reports whether `self` and `other` share at least one bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// Reports whether no feature bit is set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Union of two sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Intersection of two sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Number of feature bits set.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }
}

impl core::ops::BitOr for MaterialFeatureSet {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl core::ops::BitOrAssign for MaterialFeatureSet {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl core::ops::BitAnd for MaterialFeatureSet {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

impl core::ops::Not for MaterialFeatureSet {
    type Output = Self;

    fn not(self) -> Self {
        Self(!self.0 & Self::ALL.0)
    }
}

/// Why a variant is being compiled, in dispatch order.
///
/// The declaration order *is* the dispatch order: `Visible` is emitted before
/// `Prefetch`, which is emitted before `Idle`. The derived `Ord` therefore
/// doubles as the scheduling rank, so a caller can sort by priority without a
/// lookup table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequestPriority {
    /// The variant is on screen (or in the next frame's frustum) this frame.
    Visible,
    /// The variant is expected soon; compiling it early avoids a later stall.
    Prefetch,
    /// The variant is speculative; it only compiles when nothing else waits.
    Idle,
}

impl RequestPriority {
    /// Every priority, most urgent first.
    pub const ALL: [Self; 3] = [Self::Visible, Self::Prefetch, Self::Idle];

    /// Stable rank, `0` for the most urgent priority.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Visible => 0,
            Self::Prefetch => 1,
            Self::Idle => 2,
        }
    }

    /// Stable machine-readable code for diagnostics and logs.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Visible => "visible",
            Self::Prefetch => "prefetch",
            Self::Idle => "idle",
        }
    }

    /// Latest frame at which a request of this priority should have started.
    ///
    /// `Visible` deadlines are the current frame, `Prefetch` requests may slip
    /// by [`PREFETCH_DEADLINE_FRAMES`], and `Idle` work has no deadline at all
    /// because it is by definition work nobody waits for.
    #[must_use]
    pub const fn deadline_frame(self, frame: u64) -> Option<u64> {
        match self {
            Self::Visible => Some(frame.saturating_add(VISIBLE_DEADLINE_FRAMES)),
            Self::Prefetch => Some(frame.saturating_add(PREFETCH_DEADLINE_FRAMES)),
            Self::Idle => None,
        }
    }
}

/// Identity of one compilable material variant.
///
/// Two requests with equal keys are the same program and must share one
/// compilation. Everything that changes the emitted code is part of the key:
/// the optical topology hash, the feature set, and *both* versions, because a
/// compiler upgrade invalidates cached output exactly as an ABI change does.
///
/// Order is lexicographic on `(topology_hash, features, abi_version,
/// compiler_version)`. It is an arbitrary but total order; the scheduler only
/// uses it to keep collections deterministic, never to express preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchetypeKey {
    /// Hash of the optical program topology this variant compiles.
    pub topology_hash: u64,
    /// Feature bits enabled for this variant.
    pub features: MaterialFeatureSet,
    /// Surface ABI version the variant targets.
    pub abi_version: u32,
    /// Compiler version that produced (or will produce) the variant.
    pub compiler_version: u32,
}

impl ArchetypeKey {
    /// Builds a key from its four identity inputs.
    #[must_use]
    pub const fn new(
        topology_hash: u64,
        features: MaterialFeatureSet,
        abi_version: u32,
        compiler_version: u32,
    ) -> Self {
        Self { topology_hash, features, abi_version, compiler_version }
    }

    /// Reports whether two keys address the same program.
    ///
    /// Identical to `==`; it exists so call sites read as intent (coalescing)
    /// rather than as a comparison of a struct's fields.
    #[must_use]
    pub const fn same_variant(self, other: Self) -> bool {
        self.topology_hash == other.topology_hash
            && self.features.bits() == other.features.bits()
            && self.abi_version == other.abi_version
            && self.compiler_version == other.compiler_version
    }
}

/// One request handed to [`CompileScheduler::request`].
///
/// `sequence` is assigned by the scheduler; a value supplied by the caller is
/// ignored and overwritten with the admission order, so a replay cannot forge
/// dispatch order. The field exists because the assigned sequence is the value
/// [`RequestDisposition`] and [`CompileJob`] report back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompileRequest {
    /// Variant to compile.
    pub key: ArchetypeKey,
    /// Why the variant is wanted now.
    pub priority: RequestPriority,
    /// Size of the generated source, in bytes; used for budget reports only.
    pub source_bytes: u64,
    /// Admission order assigned by the scheduler (`0` before admission).
    pub sequence: u64,
}

impl CompileRequest {
    /// Builds an unsequenced request.
    #[must_use]
    pub const fn new(key: ArchetypeKey, priority: RequestPriority, source_bytes: u64) -> Self {
        Self { key, priority, source_bytes, sequence: 0 }
    }
}

/// What happened to one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestDisposition {
    /// New work was queued; `sequence` is its admission order.
    Queued {
        /// Admission order.
        sequence: u64,
    },
    /// The key was already pending or in flight; no new work was created.
    Coalesced {
        /// Admission order of the entry it merged into.
        sequence: u64,
    },
    /// The key was already compiled and still cached; nothing was queued.
    Cached,
}

impl RequestDisposition {
    /// Admission order of the entry the request is attached to, if any.
    #[must_use]
    pub const fn sequence(self) -> Option<u64> {
        match self {
            Self::Queued { sequence } | Self::Coalesced { sequence } => Some(sequence),
            Self::Cached => None,
        }
    }

    /// Stable machine-readable code for diagnostics and logs.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Queued { .. } => "queued",
            Self::Coalesced { .. } => "coalesced",
            Self::Cached => "cached",
        }
    }
}

/// Rejection reasons with stable [`ScheduleError::code`] strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    /// The pending queue is full and the newcomer is not urgent enough to
    /// displace a queued entry.
    TooManyPending {
        /// Configured pending limit.
        limit: usize,
        /// Queue size the request would have produced.
        observed: usize,
    },
    /// [`CompileScheduler::complete`] was called for a key that is already
    /// cached: the variant finished once already.
    DuplicateCompletion {
        /// Key reported as finished twice.
        key: ArchetypeKey,
    },
    /// [`CompileScheduler::complete`] was called for a key that is neither in
    /// flight nor cached: the scheduler has no record of ever issuing it.
    UnknownRequest {
        /// Key that was never issued.
        key: ArchetypeKey,
    },
}

impl ScheduleError {
    /// Stable machine-readable code for diagnostics and cache invalidation.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::TooManyPending { .. } => "too_many_pending",
            Self::DuplicateCompletion { .. } => "duplicate_completion",
            Self::UnknownRequest { .. } => "unknown_request",
        }
    }
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyPending { limit, observed } => {
                write!(f, "pending limit {limit} exceeded: {observed} variants ready")
            }
            Self::DuplicateCompletion { key } => {
                write!(f, "variant {key:?} was already compiled and cached")
            }
            Self::UnknownRequest { key } => {
                write!(f, "variant {key:?} was never issued to a compiler")
            }
        }
    }
}

/// One unit of compilation work emitted by [`CompileScheduler::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileJob {
    /// Variant to compile.
    pub key: ArchetypeKey,
    /// Admission order of the request that created this entry.
    pub request_sequence: u64,
    /// Source size in bytes, as reported by the request (duplicates keep the
    /// largest value seen, so a coalesced duplicate cannot under-report work).
    pub source_bytes: u64,
    /// Latest frame by which the compile should have started.
    pub deadline_frame: Option<u64>,
}

/// Everything [`CompileScheduler::tick`] decided for one frame.
///
/// `coalesced` and `dropped` are *deltas since the previous tick*: they report
/// what happened to requests between two ticks so a frame log can attribute
/// them. `deferred` is the number of ready variants this tick held back because
/// the in-flight limit was reached; work held back by the per-frame limit is
/// *not* counted as deferred, because a per-frame cap is the normal steady
/// state, not a stall.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SchedulePlan {
    /// Jobs to compile, in dispatch order.
    pub jobs: Vec<CompileJob>,
    /// Duplicate requests absorbed since the previous tick.
    pub coalesced: usize,
    /// Ready jobs held back by the in-flight limit.
    pub deferred: usize,
    /// Requests refused or displaced since the previous tick.
    pub dropped: Vec<ArchetypeKey>,
}

impl SchedulePlan {
    /// Reports whether the plan contains no work and recorded no events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty() && self.coalesced == 0 && self.deferred == 0 && self.dropped.is_empty()
    }

    /// Number of jobs in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Total source bytes the plan asks a compiler to read.
    #[must_use]
    pub fn source_bytes(&self) -> u64 {
        self.jobs.iter().map(|job| job.source_bytes).sum()
    }
}

/// Bounds that shape scheduling policy.
///
/// Zero-valued entries are clamped by [`CompileScheduler::new`] except
/// `cache_capacity`, where `0` is meaningful: it disables the finished-variant
/// cache, so every request recompiles. The clamped values are what
/// [`CompileScheduler::limits`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerLimits {
    /// Maximum distinct variants waiting for compilation.
    pub max_pending: usize,
    /// Maximum jobs emitted by one tick.
    pub max_per_frame: usize,
    /// Maximum issued but unfinished jobs.
    pub max_in_flight: usize,
    /// Maximum finished variants retained by the LRU cache.
    pub cache_capacity: usize,
}

impl SchedulerLimits {
    /// Builds limits from all four bounds.
    #[must_use]
    pub const fn new(
        max_pending: usize,
        max_per_frame: usize,
        max_in_flight: usize,
        cache_capacity: usize,
    ) -> Self {
        Self { max_pending, max_per_frame, max_in_flight, cache_capacity }
    }

    /// Same limits with the three must-be-positive bounds raised to `1`.
    #[must_use]
    pub const fn clamped(self) -> Self {
        Self {
            max_pending: if self.max_pending == 0 { 1 } else { self.max_pending },
            max_per_frame: if self.max_per_frame == 0 { 1 } else { self.max_per_frame },
            max_in_flight: if self.max_in_flight == 0 { 1 } else { self.max_in_flight },
            cache_capacity: self.cache_capacity,
        }
    }
}

impl Default for SchedulerLimits {
    fn default() -> Self {
        Self {
            max_pending: DEFAULT_MAX_PENDING,
            max_per_frame: DEFAULT_MAX_PER_FRAME,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            cache_capacity: DEFAULT_CACHE_CAPACITY,
        }
    }
}

/// Observable scheduler counters.
///
/// Cumulative fields are monotone; `pending`, `cached` and `in_flight` are
/// gauges. The invariants documented on the module hold for every snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Requests offered to the scheduler.
    pub requested: u64,
    /// Requests merged into an existing pending or in-flight entry.
    pub coalesced: u64,
    /// Jobs emitted by [`CompileScheduler::tick`].
    pub scheduled: u64,
    /// Jobs reported finished by [`CompileScheduler::complete`].
    pub completed: u64,
    /// Requests refused at admission or displaced from the pending queue.
    pub dropped: u64,
    /// Requests satisfied from the finished-variant cache.
    pub cache_hits: u64,
    /// Requests that were not satisfied from the cache.
    pub cache_misses: u64,
    /// Cached variants evicted by the LRU capacity bound.
    pub evicted: u64,
    /// Ready jobs held back by the in-flight limit, summed over ticks.
    pub deferred_total: u64,
    /// Variants currently waiting for compilation.
    pub pending: usize,
    /// Issued but unfinished jobs.
    pub in_flight: usize,
    /// Finished variants currently cached.
    pub cached: usize,
}

/// Least-recently-used cache of finished variants.
///
/// Two maps share one monotone clock: `by_key` answers membership, and
/// `by_recency` orders eviction. Both are [`BTreeMap`]s so eviction order is a
/// total order and a plan never depends on hashing.
#[derive(Clone, Debug)]
struct VariantCache {
    capacity: usize,
    clock: u64,
    by_key: BTreeMap<ArchetypeKey, u64>,
    by_recency: BTreeMap<u64, ArchetypeKey>,
}

impl VariantCache {
    fn new(capacity: usize) -> Self {
        Self { capacity, clock: 0, by_key: BTreeMap::new(), by_recency: BTreeMap::new() }
    }

    fn len(&self) -> usize {
        self.by_key.len()
    }

    fn contains(&self, key: ArchetypeKey) -> bool {
        self.by_key.contains_key(&key)
    }

    /// Marks `key` as most recently used. Returns `false` when it is not cached.
    fn touch(&mut self, key: ArchetypeKey) -> bool {
        let Some(previous) = self.by_key.remove(&key) else {
            return false;
        };
        self.by_recency.remove(&previous);
        self.clock = self.clock.saturating_add(1);
        self.by_key.insert(key, self.clock);
        self.by_recency.insert(self.clock, key);
        true
    }

    /// Inserts `key` as most recently used, evicting as needed.
    ///
    /// Returns the number of variants evicted (`0` or `1` for a one-at-a-time
    /// insert, but the loop keeps the capacity bound honest for any caller).
    fn insert(&mut self, key: ArchetypeKey) -> usize {
        if self.capacity == 0 {
            return 0;
        }
        if !self.touch(key) {
            self.clock = self.clock.saturating_add(1);
            self.by_key.insert(key, self.clock);
            self.by_recency.insert(self.clock, key);
        }
        let mut evicted = 0;
        while self.by_key.len() > self.capacity {
            let Some(oldest) = self.by_recency.iter().next().map(|(tick, key)| (*tick, *key)) else {
                break;
            };
            self.by_recency.remove(&oldest.0);
            self.by_key.remove(&oldest.1);
            evicted += 1;
        }
        evicted
    }

    /// Cached keys from least to most recently used (eviction order).
    fn keys_by_recency(&self) -> Vec<ArchetypeKey> {
        self.by_recency.values().copied().collect()
    }
}

/// One queued variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingJob {
    priority: RequestPriority,
    source_bytes: u64,
    sequence: u64,
}

/// Pure-CPU compile scheduler: clustering, coalescing, priority, budgets, cache.
///
/// See the module documentation for the semantics and the invariants. All state
/// is private so the invariants cannot be bent from outside; observation goes
/// through [`CompileScheduler::stats`] and the gauge accessors.
#[derive(Clone, Debug)]
pub struct CompileScheduler {
    limits: SchedulerLimits,
    pending: BTreeMap<ArchetypeKey, PendingJob>,
    in_flight: BTreeMap<ArchetypeKey, u64>,
    cache: VariantCache,
    stats: SchedulerStats,
    next_sequence: u64,
    coalesced_since_tick: usize,
    dropped_since_tick: Vec<ArchetypeKey>,
}

impl CompileScheduler {
    /// Builds a scheduler with `limits`, clamping must-be-positive bounds.
    #[must_use]
    pub fn new(limits: SchedulerLimits) -> Self {
        let limits = limits.clamped();
        Self {
            limits,
            pending: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            cache: VariantCache::new(limits.cache_capacity),
            stats: SchedulerStats::default(),
            next_sequence: 0,
            coalesced_since_tick: 0,
            dropped_since_tick: Vec::new(),
        }
    }

    /// Effective limits after clamping.
    #[must_use]
    pub const fn limits(&self) -> SchedulerLimits {
        self.limits
    }

    /// Offers one request.
    ///
    /// A duplicate of a pending or in-flight key is coalesced; a key that is
    /// already cached is a cache hit and queues nothing. A newcomer that would
    /// overflow `max_pending` displaces the least urgent queued entry when it is
    /// strictly more urgent, and is itself refused (and counted as dropped)
    /// otherwise. The refused request is reported *and* recorded, so a frame log
    /// built from the next [`CompileScheduler::tick`] shows it.
    ///
    /// # Errors
    ///
    /// [`ScheduleError::TooManyPending`] when the newcomer cannot displace
    /// anything.
    pub fn request(
        &mut self,
        request: CompileRequest,
    ) -> Result<RequestDisposition, ScheduleError> {
        self.stats.requested += 1;
        let key = request.key;

        if self.cache.contains(key) {
            self.cache.touch(key);
            self.stats.cache_hits += 1;
            return Ok(RequestDisposition::Cached);
        }
        self.stats.cache_misses += 1;

        // Coalesce into an existing entry. Urgency and source size are merged
        // order-independently (best priority, largest size) so the same set of
        // requests yields the same entry however it was fed in.
        if let Some(existing) = self.pending.get_mut(&key) {
            existing.priority = existing.priority.min(request.priority);
            existing.source_bytes = existing.source_bytes.max(request.source_bytes);
            let sequence = existing.sequence;
            self.stats.coalesced += 1;
            self.coalesced_since_tick += 1;
            return Ok(RequestDisposition::Coalesced { sequence });
        }
        if let Some(&sequence) = self.in_flight.get(&key) {
            self.stats.coalesced += 1;
            self.coalesced_since_tick += 1;
            return Ok(RequestDisposition::Coalesced { sequence });
        }

        if self.pending.len() >= self.limits.max_pending {
            let observed = self.pending.len() + 1;
            let weakest = self
                .pending
                .iter()
                .max_by_key(|(_, job)| (job.priority.rank(), job.sequence))
                .map(|(key, job)| (*key, job.priority));
            match weakest {
                Some((victim, victim_priority)) if victim_priority > request.priority => {
                    self.pending.remove(&victim);
                    self.record_drop(victim);
                }
                _ => {
                    self.record_drop(key);
                    return Err(ScheduleError::TooManyPending {
                        limit: self.limits.max_pending,
                        observed,
                    });
                }
            }
        }

        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);
        self.pending.insert(
            key,
            PendingJob { priority: request.priority, source_bytes: request.source_bytes, sequence },
        );
        Ok(RequestDisposition::Queued { sequence })
    }

    /// Offers a set of requests, admitting them in a canonical order.
    ///
    /// The batch is sorted by `(priority, key, source_bytes)` before admission,
    /// a total order over everything that reaches the plan, so a caller that
    /// feeds the same set in any order gets the same sequence numbers, the same
    /// plan and the same drop decisions. Results are returned in *input* order,
    /// so callers keep their own indexing.
    pub fn request_batch(
        &mut self,
        requests: impl IntoIterator<Item = CompileRequest>,
    ) -> Vec<Result<RequestDisposition, ScheduleError>> {
        let requests: Vec<CompileRequest> = requests.into_iter().collect();
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by_key(|&index| {
            let request = requests[index];
            (request.priority.rank(), request.key, request.source_bytes)
        });
        let mut results = vec![None; requests.len()];
        for index in order {
            results[index] = Some(self.request(requests[index]));
        }
        results
            .into_iter()
            .map(|slot| slot.expect("every batch slot is filled exactly once"))
            .collect()
    }

    /// Plans one frame, emitting at most `max_per_frame` jobs.
    ///
    /// Emission order is `(priority, arrival sequence)`. The per-frame limit is
    /// applied before the in-flight limit, and anything left over because the
    /// in-flight limit was hit is reported as [`SchedulePlan::deferred`].
    #[must_use]
    pub fn tick(&mut self, frame: u64) -> SchedulePlan {
        let slots = self.limits.max_in_flight.saturating_sub(self.in_flight.len());
        let mut candidates: Vec<(ArchetypeKey, PendingJob)> =
            self.pending.iter().map(|(key, job)| (*key, *job)).collect();
        // Explicit sort: `BTreeMap` iterates by key, and dispatch order must be
        // priority then arrival, never topology hash order.
        candidates.sort_by_key(|(_, job)| (job.priority.rank(), job.sequence));

        let take = self.limits.max_per_frame.min(slots).min(candidates.len());
        let ready_blocked_by_in_flight =
            candidates.len().saturating_sub(take).min(candidates.len().saturating_sub(slots));

        let mut jobs = Vec::with_capacity(take);
        for (key, job) in candidates.drain(..take) {
            self.pending.remove(&key);
            self.in_flight.insert(key, job.sequence);
            self.stats.scheduled += 1;
            jobs.push(CompileJob {
                key,
                request_sequence: job.sequence,
                source_bytes: job.source_bytes,
                deadline_frame: job.priority.deadline_frame(frame),
            });
        }
        self.stats.deferred_total += ready_blocked_by_in_flight as u64;

        let coalesced = core::mem::take(&mut self.coalesced_since_tick);
        let dropped = core::mem::take(&mut self.dropped_since_tick);
        SchedulePlan { jobs, coalesced, deferred: ready_blocked_by_in_flight, dropped }
    }

    /// Reports that `key` finished compiling, moving it into the LRU cache.
    ///
    /// # Errors
    ///
    /// [`ScheduleError::DuplicateCompletion`] when the key is already cached,
    /// [`ScheduleError::UnknownRequest`] when it was never issued.
    pub fn complete(&mut self, key: ArchetypeKey) -> Result<u64, ScheduleError> {
        let Some(sequence) = self.in_flight.remove(&key) else {
            return if self.cache.contains(key) {
                Err(ScheduleError::DuplicateCompletion { key })
            } else {
                Err(ScheduleError::UnknownRequest { key })
            };
        };
        self.stats.completed += 1;
        self.stats.evicted += self.cache.insert(key) as u64;
        Ok(sequence)
    }

    /// Snapshot of every counter and gauge.
    #[must_use]
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            pending: self.pending.len(),
            in_flight: self.in_flight.len(),
            cached: self.cache.len(),
            ..self.stats
        }
    }

    /// Number of distinct variants waiting for compilation.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Number of issued but unfinished jobs.
    #[must_use]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    /// Number of finished variants the cache holds.
    #[must_use]
    pub fn cached_variants(&self) -> usize {
        self.cache.len()
    }

    /// Reports whether `key` is waiting for compilation.
    #[must_use]
    pub fn is_pending(&self, key: ArchetypeKey) -> bool {
        self.pending.contains_key(&key)
    }

    /// Reports whether `key` has been issued and not yet completed.
    #[must_use]
    pub fn is_in_flight(&self, key: ArchetypeKey) -> bool {
        self.in_flight.contains_key(&key)
    }

    /// Reports whether `key` is a cached finished variant.
    #[must_use]
    pub fn is_cached(&self, key: ArchetypeKey) -> bool {
        self.cache.contains(key)
    }

    /// Pending keys in key order (the scheduler's own deterministic order).
    #[must_use]
    pub fn pending_keys(&self) -> Vec<ArchetypeKey> {
        self.pending.keys().copied().collect()
    }

    /// Cached keys from least to most recently used.
    ///
    /// The first element is the next eviction victim; the last is the most
    /// recently hit variant.
    #[must_use]
    pub fn cached_keys_by_recency(&self) -> Vec<ArchetypeKey> {
        self.cache.keys_by_recency()
    }

    fn record_drop(&mut self, key: ArchetypeKey) {
        self.stats.dropped += 1;
        self.dropped_since_tick.push(key);
    }
}

impl Default for CompileScheduler {
    fn default() -> Self {
        Self::new(SchedulerLimits::default())
    }
}

#[cfg(test)]
#[path = "../text/unit/schedule.rs"]
mod tests;
