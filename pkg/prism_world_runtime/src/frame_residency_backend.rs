//! Real [`ResidencyBackend`] over the runtime's HLOD handle table.
//!
//! [`ResidencyStage`] plans a frame against four ceilings and delegates the work
//! to a [`ResidencyBackend`]: declare how many bytes a key costs, acquire it,
//! release it, and read back what is resident. This module is that backend over
//! [`HlodResidencyProvider`], so a frame's residency and the runtime's proxy
//! residency are the *same* residency instead of two parallel accounts of it.
//!
//! # The three methods
//!
//! The frame's contract and the runtime's contract line up one for one:
//!
//! 1. **acquire** is a proxy load. `ResidencyKey { cluster, level }` becomes
//!    `HlodAssetKey::new(cluster, level)`, [`HlodProxyProvider::load`] performs
//!    the read, and the returned handle is kept in this backend's table next to
//!    the [`ResidencyHandle`] token the frame is handed. Acquiring a key the
//!    table already holds returns the same token and performs no read, which is
//!    the stage's idempotence contract; a key a deferred unload left resident
//!    comes back as `HlodLoadOutcome::Reused` and is counted as a reuse hit.
//! 2. **publish** is the display-slot install. The stage's own commit already
//!    performs it — that is the authoritative order, see
//!    [`FrameResidencyHost::advance_frame`] — and this backend mirrors the
//!    switches the frame published, so a renderer can read "cluster, level,
//!    handle" from one place and
//!    [`verify_no_gap`](FrameResidencyBackend::verify_no_gap) can prove the tie
//!    between the display set and the handle table.
//! 3. **release** destroys a payload only when the frame is its last user. The
//!    provider counts one reference in its own resident table, so
//!    `references() == 2` means "the table plus this backend", i.e. nobody else;
//!    a larger count is a *shared* payload and is deferred instead of failing:
//!    the deferred outcome is counted, and the payload is destroyed by a later
//!    [`drain_unloads`](FrameResidencyBackend::drain_unloads) once the last
//!    consumer drops its handle. A shared payload therefore never turns a frame
//!    into a hard failure unless the unload queue itself is exhausted.
//!
//! # Peak declaration versus frame-end accounting
//!
//! The stage declares the **peak** of a frame and reads back its **end**:
//! `projected` covers the residents of the previous frame together with every
//! key the new frame wants, because a switching frame holds both levels of a
//! cluster at the same instant, while `actual` covers only what is still
//! resident when the frame returns.
//!
//! [`declare`](ResidencyBackend::declare) answers from the handle table first
//! and from the byte source second, so the number the stage projected is exactly
//! the number the load reserves: a resident key reports the bytes it actually
//! occupies, a fresh key reports
//! [`HlodProxyReader::declared_bytes`], which the provider then reserves before
//! it reads. [`usage`](ResidencyBackend::usage) is deliberately scoped to *this*
//! backend's handles instead of the provider's gauges: a payload a consumer still
//! holds is not chargeable to the frame that released it, and a provider shared
//! with another owner must not be able to fabricate an `Overspend`.
//!
//! The consequence is visible in [`provider_budget_for`]: the provider's gauges
//! cover resident payloads *plus* the deferred tail, which can be one whole
//! frame, so the provider budget is derived at twice the frame ceiling. The frame
//! ceilings stay the single authority on what a frame may spend; the provider
//! budget is the fail-closed floor under it.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use prism_world_frame::{
    ResidencyBackend, ResidencyDemand, ResidencyDimension, ResidencyHandle, ResidencyKey,
    ResidencyLimits, ResidencyStage, ResidencyStageError, ResidencyStageReport, ResidencySwitch,
    ResidencyUsage, WorldFramePublished, WorldFrameStageError,
};

use crate::hlod_provider::{
    HlodAssetKey, HlodProviderBudget, HlodProviderError, HlodProviderUsage, HlodProxyHandle,
    HlodProxyProvider, HlodProxyReadError, HlodProxyReader, HlodResidencyProvider, HlodUnloadDrain,
    HlodUnloadOutcome,
};

/// Translates a frame residency key into the runtime's HLOD asset key.
///
/// The two key spaces name the same identity — one cluster and one level of
/// detail inside it — and keeping the conversion in one place makes the mapping
/// auditable instead of repeating it inside acquire, declare and release.
#[must_use]
pub const fn asset_key(key: ResidencyKey) -> HlodAssetKey {
    HlodAssetKey::new(key.cluster(), key.level())
}

/// Translates an HLOD asset key back into the frame's residency key.
#[must_use]
pub const fn residency_key(key: HlodAssetKey) -> ResidencyKey {
    ResidencyKey::new(key.cluster_id, key.level)
}

/// Derives the provider budget a frame ceiling set implies.
///
/// The frame ceilings bound one frame: `handles` resident when it ends and
/// `bytes` those handles cover. The provider's gauges bound something wider —
/// every resident payload, including the ones a deferred unload keeps alive for
/// a consumer that outlives the frame. A frame can defer at most everything it
/// held and then load a complete new set, so twice the ceiling is the exact
/// headroom and anything smaller would refuse a load the frame already admitted.
///
/// `max_in_flight_loads` is `1` because this backend finishes every load before
/// it starts the next one; `max_deferred_unloads` matches the handle ceiling
/// because a shared payload is exactly one deferred entry.
#[must_use]
pub fn provider_budget_for(limits: ResidencyLimits) -> HlodProviderBudget {
    let handles: usize =
        usize::try_from(limits.limit(ResidencyDimension::Handles)).unwrap_or(usize::MAX);
    let bytes = limits.limit(ResidencyDimension::Bytes);
    HlodProviderBudget::new(
        1,
        handles.saturating_mul(2),
        bytes.saturating_mul(2),
        handles.saturating_mul(2),
    )
}

/// One residency this backend holds on the stage's behalf.
struct Held<G> {
    /// Handle kept alive while the frame holds the key resident.
    handle: HlodProxyHandle<G>,
    /// Token the frame was handed for this residency.
    token: ResidencyHandle,
}

/// One published display slot: the level a cluster shows and the token holding it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VisibleSlot {
    /// Level the cluster displays.
    level: u32,
    /// Token of the handle that keeps the level resident.
    token: ResidencyHandle,
}

impl VisibleSlot {
    /// Level the cluster displays.
    #[must_use]
    pub const fn level(self) -> u32 {
        self.level
    }

    /// Token of the handle that keeps the level resident.
    #[must_use]
    pub const fn token(self) -> ResidencyHandle {
        self.token
    }
}

/// Lifetime accounting of one backend, distinct from the resident gauges.
///
/// The counters are what makes "the second identical frame issues no load" and
/// "a shared payload was deferred, not destroyed" assertions instead of
/// impressions: a frame that only re-derives its own ledger leaves `loads`,
/// `releases` and `deferred` untouched.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameResidencyCounters {
    /// Loads that made a payload resident for the first time.
    pub loads: u64,
    /// Acquires answered from the handle table or a resident provider entry.
    pub reuse_hits: u64,
    /// Payloads destroyed when the frame was their last user.
    pub releases: u64,
    /// Releases deferred behind a consumer that still holds the payload.
    pub deferred: u64,
    /// Deferred payloads destroyed by a drain pass.
    pub drained: u64,
    /// Releases of a token this backend never minted.
    pub unknown_handles: u64,
}

/// Increments a lifetime counter, saturating instead of panicking on wrap.
fn bump(counter: &mut u64) {
    *counter = counter.saturating_add(1);
}

/// Why the backend refused a frame's residency request.
///
/// Every variant is a refusal that leaves the handle table, the published
/// display set and the counters unchanged, except for
/// [`Gap`](Self::Gap): a gap is only reported for a display set that was already
/// installed, so it describes state that must be torn down by the owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameResidencyError {
    /// The byte source has no route for the key, or its declared bound is unusable.
    Read(HlodProxyReadError),
    /// The HLOD provider refused the load, the unload, or its own budget.
    Provider(HlodProviderError),
    /// The stage asked to release a token this backend never minted.
    UnknownHandle {
        /// Token that was not in the handle table.
        handle: ResidencyHandle,
    },
    /// The provider answered with a handle for a different key than requested.
    MismatchedHandle {
        /// Key that was asked for.
        wanted: HlodAssetKey,
        /// Key the provider answered with.
        produced: HlodAssetKey,
    },
    /// A published display slot names a key with no handle in this table.
    Gap {
        /// Cluster whose display slot has no handle.
        cluster_id: u64,
        /// Level the slot displays.
        level: u32,
    },
    /// A derived byte or handle count left the representable range.
    ArithmeticOverflow,
}

impl WorldFrameStageError for FrameResidencyError {
    /// One stable code per refusal class, so a host can react without matching
    /// on the runtime error it wraps.
    fn code(&self) -> &'static str {
        match self {
            Self::Read(_) => "frame_residency_read",
            Self::Provider(_) => "frame_residency_provider",
            Self::UnknownHandle { .. } => "frame_residency_unknown_handle",
            Self::MismatchedHandle { .. } => "frame_residency_mismatched_handle",
            Self::Gap { .. } => "frame_residency_gap",
            Self::ArithmeticOverflow => "frame_residency_overflow",
        }
    }

    /// Reports nothing published.
    ///
    /// The backend never owns a published generation: the stage wraps any
    /// adapter error in `ResidencyStageError::Backend { phase, published }` and
    /// reports the retained count from its own ledger, which is the only place
    /// that knows how far the commit got. Claiming a count here would race that
    /// answer with a guess.
    fn published(&self) -> Option<WorldFramePublished> {
        None
    }
}

impl From<HlodProxyReadError> for FrameResidencyError {
    fn from(cause: HlodProxyReadError) -> Self {
        Self::Read(cause)
    }
}

impl From<HlodProviderError> for FrameResidencyError {
    fn from(cause: HlodProviderError) -> Self {
        Self::Provider(cause)
    }
}

impl fmt::Display for FrameResidencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(cause) => write!(formatter, "residency read refused: {cause}"),
            Self::Provider(cause) => write!(formatter, "residency provider refused: {cause}"),
            Self::UnknownHandle { handle } => {
                write!(
                    formatter,
                    "residency released unknown handle {}",
                    handle.raw()
                )
            }
            Self::MismatchedHandle { wanted, produced } => write!(
                formatter,
                "residency handle for cluster {} level {} answered for cluster {} level {}",
                wanted.cluster_id, wanted.level, produced.cluster_id, produced.level
            ),
            Self::Gap { cluster_id, level } => write!(
                formatter,
                "residency displays cluster {cluster_id} level {level} without a handle"
            ),
            Self::ArithmeticOverflow => formatter.write_str("residency accounting overflowed"),
        }
    }
}

impl core::error::Error for FrameResidencyError {}

/// A [`ResidencyBackend`] that loads HLOD proxies through the runtime provider.
///
/// The backend owns the handle table the frame's ledger is reflected in: one
/// handle and one token per resident key, the tokens handed to the stage, and the
/// display slots of the last published frame. It never loads through a second
/// path — every read goes through [`HlodProxyProvider::load`], so the provider's
/// byte budget, deferred-unload queue and counters describe the frame's
/// residency as well.
pub struct FrameResidencyBackend<R: HlodProxyReader> {
    /// Proxy provider that performs the reads and owns the resident table.
    provider: HlodResidencyProvider<R>,
    /// Live handles, keyed by the runtime's asset key.
    held: BTreeMap<HlodAssetKey, Held<R::Geometry>>,
    /// Token to key map, so a release can find the key without scanning.
    by_token: BTreeMap<ResidencyHandle, HlodAssetKey>,
    /// Display slots of the last published frame, keyed by cluster.
    visible: BTreeMap<u64, VisibleSlot>,
    /// Last minted token; tokens are monotonic per backend.
    next_token: u64,
    /// Lifetime accounting.
    counters: FrameResidencyCounters,
}

impl<R: HlodProxyReader> FrameResidencyBackend<R> {
    /// Binds a byte source to the frame ceilings it will be driven with.
    ///
    /// The ceilings are not enforced here — the stage owns them — but they are
    /// the input of [`provider_budget_for`], so the provider fails closed at the
    /// same scale the frame plans at.
    pub fn new(reader: R, limits: ResidencyLimits) -> Self {
        Self::from_provider(HlodResidencyProvider::new(
            reader,
            provider_budget_for(limits),
        ))
    }

    /// Binds an already configured provider.
    ///
    /// A host that shares one provider between several owners keeps its own
    /// budget; the frame ceilings then only bound what the stage plans, and the
    /// provider budget is whatever that host decided.
    pub fn from_provider(provider: HlodResidencyProvider<R>) -> Self {
        Self {
            provider,
            held: BTreeMap::new(),
            by_token: BTreeMap::new(),
            visible: BTreeMap::new(),
            next_token: 0,
            counters: FrameResidencyCounters::default(),
        }
    }

    /// The proxy provider this backend loads through.
    #[must_use]
    pub const fn provider(&self) -> &HlodResidencyProvider<R> {
        &self.provider
    }

    /// The proxy provider, for a host that needs to publish bytes or drain it.
    pub fn provider_mut(&mut self) -> &mut HlodResidencyProvider<R> {
        &mut self.provider
    }

    /// The byte source.
    #[must_use]
    pub const fn reader(&self) -> &R {
        self.provider.reader()
    }

    /// The byte source, for a host that publishes payloads between frames.
    pub fn reader_mut(&mut self) -> &mut R {
        self.provider.reader_mut()
    }

    /// Lifetime counters.
    #[must_use]
    pub const fn counters(&self) -> FrameResidencyCounters {
        self.counters
    }

    /// Handles currently kept alive for the frame.
    #[must_use]
    pub fn held_len(&self) -> usize {
        self.held.len()
    }

    /// Keys currently kept alive for the frame, in stable key order.
    pub fn held_keys(&self) -> impl Iterator<Item = HlodAssetKey> + '_ {
        self.held.keys().copied()
    }

    /// A consumer handle for `key`, or `None` when it is not held.
    ///
    /// Each clone adds a reference, which is exactly what makes the frame's
    /// release *defer* instead of destroy: a payload another subsystem still
    /// displays stays resident until that clone is dropped and a drain pass runs.
    #[must_use]
    pub fn handle(&self, key: HlodAssetKey) -> Option<HlodProxyHandle<R::Geometry>> {
        self.held.get(&key).map(|held| held.handle.clone())
    }

    /// The token the frame holds for `key`, or `None` when it holds none.
    #[must_use]
    pub fn token_of(&self, key: HlodAssetKey) -> Option<ResidencyHandle> {
        self.held.get(&key).map(|held| held.token)
    }

    /// The display slot of `cluster_id` in the last published frame.
    #[must_use]
    pub fn visible(&self, cluster_id: u64) -> Option<VisibleSlot> {
        self.visible.get(&cluster_id).copied()
    }

    /// Displayed `(cluster, level)` pairs, in stable cluster order.
    #[must_use]
    pub fn visible_levels(&self) -> Vec<(u64, u32)> {
        self.visible
            .iter()
            .map(|(cluster_id, slot)| (*cluster_id, slot.level))
            .collect()
    }

    /// Number of clusters showing a level.
    #[must_use]
    pub fn visible_clusters(&self) -> usize {
        self.visible.len()
    }

    /// Payloads waiting for their last consumer to drop before they are freed.
    #[must_use]
    pub fn deferred_len(&self) -> usize {
        self.provider.deferred_len()
    }

    /// The provider's live gauges and cumulative counters.
    #[must_use]
    pub fn provider_usage(&self) -> HlodProviderUsage {
        self.provider.usage()
    }

    /// Destroys every deferred payload whose last consumer is gone.
    ///
    /// A frame defers a shared payload instead of failing, so the bytes stay
    /// charged to the provider until this pass runs. A host calls it once per
    /// frame, after the commit, when it wants the provider's gauges to describe
    /// the frame that just ended rather than the previous one.
    pub fn drain_unloads(&mut self) -> HlodUnloadDrain {
        let drain = self.provider.drain_unloads();
        for _ in 0..drain.released {
            bump(&mut self.counters.drained);
        }
        drain
    }

    /// Installs the display slots a frame published.
    ///
    /// `switches` are the frame's own switch list, so replaying them cannot
    /// invent a display the stage did not publish. Every target is validated
    /// before the first slot changes, which keeps a refused install from leaving
    /// a half-updated mirror behind.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyError::Gap`] when a slot names a key this backend
    /// does not hold. The stage cannot produce that: it publishes a level only
    /// for a key it acquired in the same commit.
    pub fn publish(&mut self, switches: &[ResidencySwitch]) -> Result<(), FrameResidencyError> {
        for switch in switches {
            if let Some(level) = switch.to() {
                let asset = HlodAssetKey::new(switch.cluster(), level);
                if !self.held.contains_key(&asset) {
                    return Err(FrameResidencyError::Gap {
                        cluster_id: switch.cluster(),
                        level,
                    });
                }
            }
        }
        for switch in switches {
            match switch.to() {
                Some(level) => {
                    let asset = HlodAssetKey::new(switch.cluster(), level);
                    let Some(held) = self.held.get(&asset) else {
                        return Err(FrameResidencyError::Gap {
                            cluster_id: switch.cluster(),
                            level,
                        });
                    };
                    let slot = VisibleSlot {
                        level,
                        token: held.token,
                    };
                    self.visible.insert(switch.cluster(), slot);
                }
                None => {
                    self.visible.remove(&switch.cluster());
                }
            }
        }
        Ok(())
    }

    /// Proves every displayed level has a live handle with the same token.
    ///
    /// This is the same no-gap contract
    /// [`HlodDisplayLedger::verify_no_gap`](crate::HlodDisplayLedger::verify_no_gap)
    /// enforces inside the runtime, applied across the seam to the frame's
    /// display set: a level is either displayed *and* resident, or not
    /// displayed. There is no state in which a cluster shows a level the frame
    /// has already released.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyError::Gap`] for the first displayed level without
    /// a matching handle.
    pub fn verify_no_gap(&self) -> Result<(), FrameResidencyError> {
        for (cluster_id, slot) in &self.visible {
            let asset = HlodAssetKey::new(*cluster_id, slot.level);
            match self.held.get(&asset) {
                Some(held) if held.token == slot.token => {}
                _ => {
                    return Err(FrameResidencyError::Gap {
                        cluster_id: *cluster_id,
                        level: slot.level,
                    });
                }
            }
        }
        Ok(())
    }

    /// Mints the next residency token.
    ///
    /// Tokens only ever increase, so a token a refused frame released can never
    /// name a later residency — which is what lets the stage treat a stale
    /// handle as an error instead of an aliasing bug. The counter saturates
    /// rather than wrapping, after which tokens repeat and the backend refuses
    /// the second acquire of the same raw value as an unknown handle.
    fn mint_token(&mut self) -> ResidencyHandle {
        self.next_token = self.next_token.saturating_add(1);
        ResidencyHandle::new(self.next_token)
    }

    /// Destroys `asset` when no handle besides the provider's table holds it.
    fn unload(&mut self, asset: HlodAssetKey) -> Result<(), FrameResidencyError> {
        match self.provider.unload(asset) {
            Ok(HlodUnloadOutcome::Released { .. } | HlodUnloadOutcome::AlreadyAbsent { .. }) => {
                bump(&mut self.counters.releases);
                Ok(())
            }
            Ok(HlodUnloadOutcome::Deferred { .. }) => {
                bump(&mut self.counters.deferred);
                Ok(())
            }
            Err(HlodProviderError::StillReferenced { .. }) => {
                // A consumer appeared between the reference count and the
                // unload; deferring is the answer the shared path gives.
                self.defer(asset)
            }
            Err(cause) => Err(FrameResidencyError::Provider(cause)),
        }
    }

    /// Queues `asset` behind the consumers that still reference it.
    fn defer(&mut self, asset: HlodAssetKey) -> Result<(), FrameResidencyError> {
        match self.provider.defer_unload(asset)? {
            HlodUnloadOutcome::Deferred { .. } => {
                bump(&mut self.counters.deferred);
                Ok(())
            }
            HlodUnloadOutcome::Released { .. } | HlodUnloadOutcome::AlreadyAbsent { .. } => {
                bump(&mut self.counters.releases);
                Ok(())
            }
        }
    }
}

impl<R: HlodProxyReader> ResidencyBackend for FrameResidencyBackend<R> {
    type Error = FrameResidencyError;

    /// Declares the bytes `key` costs, from the handle table or the byte source.
    ///
    /// A resident key answers with the bytes it actually occupies, which is what
    /// makes the projection and the read-back agree; a fresh key answers with the
    /// reader's declared upper bound, which the provider then reserves before
    /// reading, so a payload that grows past its declaration is rejected instead
    /// of overrunning the byte budget.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyError::Read`] when the source has no route for the
    /// key or refuses to declare its size.
    fn declare(&self, key: ResidencyKey) -> Result<u64, Self::Error> {
        let asset = asset_key(key);
        if let Some(held) = self.held.get(&asset) {
            return Ok(held.handle.byte_len());
        }
        self.provider
            .reader()
            .declared_bytes(asset)
            .map_err(FrameResidencyError::Read)
    }

    /// Loads `key` through the provider and holds it for the frame.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyError::Provider`] when the provider refuses the
    /// load, and [`FrameResidencyError::MismatchedHandle`] when it answers for a
    /// different key — the one shape of provider bug that would silently alias two
    /// frame keys onto one payload.
    fn acquire(&mut self, key: ResidencyKey) -> Result<ResidencyHandle, Self::Error> {
        let asset = asset_key(key);
        if let Some(held) = self.held.get(&asset) {
            let token = held.token;
            bump(&mut self.counters.reuse_hits);
            return Ok(token);
        }
        let outcome = self.provider.load(asset)?;
        let reused = outcome.is_reused();
        let handle = outcome.handle();
        let produced = handle.key();
        if produced != asset {
            return Err(FrameResidencyError::MismatchedHandle {
                wanted: asset,
                produced,
            });
        }
        let token = self.mint_token();
        if reused {
            bump(&mut self.counters.reuse_hits);
        } else {
            bump(&mut self.counters.loads);
        }
        self.by_token.insert(token, asset);
        self.held.insert(asset, Held { handle, token });
        Ok(token)
    }

    /// Releases `handle`, deferring the payload when a consumer still holds it.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyError::UnknownHandle`] for a token this backend
    /// never minted, and [`FrameResidencyError::Provider`] when the provider
    /// refuses to unload or the deferred queue is exhausted.
    fn release(&mut self, handle: ResidencyHandle) -> Result<(), Self::Error> {
        let Some(asset) = self.by_token.get(&handle).copied() else {
            bump(&mut self.counters.unknown_handles);
            return Err(FrameResidencyError::UnknownHandle { handle });
        };
        let Some(held) = self.held.remove(&asset) else {
            // The two maps are written together, so this cannot happen; refusing
            // is still better than a panic on a hot path.
            self.by_token.remove(&handle);
            bump(&mut self.counters.unknown_handles);
            return Err(FrameResidencyError::UnknownHandle { handle });
        };
        self.by_token.remove(&handle);
        // One reference in the provider's resident table plus this one: nobody
        // else can see the payload, so it may be destroyed.
        let shared = held.handle.references() > 2;
        drop(held);
        if shared {
            self.defer(asset)
        } else {
            self.unload(asset)
        }
    }

    /// Bytes and handles this backend holds when the frame ends.
    ///
    /// Scoped to the backend's own table rather than the provider's gauges: a
    /// payload a consumer still holds after the frame released it is not a
    /// resident of that frame, and a provider shared with another owner must not
    /// fabricate an `Overspend` here.
    fn usage(&self) -> ResidencyUsage {
        let handles = u32::try_from(self.held.len()).unwrap_or(u32::MAX);
        let bytes = self
            .held
            .values()
            .fold(0u64, |sum, held| sum.saturating_add(held.handle.byte_len()));
        ResidencyUsage::new(handles, bytes)
    }
}

/// Why a host frame did not complete.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FrameResidencyHostError {
    /// The stage refused the frame; the wrapped phase says how far the commit got.
    Stage(ResidencyStageError<FrameResidencyError>),
    /// The residency commit succeeded but mirroring its display slots failed.
    ///
    /// Unreachable through [`FrameResidencyHost::advance_frame`], which only
    /// mirrors keys the commit just acquired; the variant exists so the host can
    /// report the retained payloads instead of panicking if the seam ever breaks.
    Publish {
        /// The refusal the serialization step raised.
        cause: FrameResidencyError,
        /// Payloads the committed frame kept resident.
        retained: u32,
    },
}

impl FrameResidencyHostError {
    /// The backend refusal behind this error, if the stage got that far.
    #[must_use]
    pub fn cause(&self) -> Option<FrameResidencyError> {
        match self {
            Self::Stage(error) => error.cause().copied(),
            Self::Publish { cause, .. } => Some(*cause),
        }
    }
}

impl WorldFrameStageError for FrameResidencyHostError {
    fn code(&self) -> &'static str {
        match self {
            Self::Stage(error) => error.code(),
            Self::Publish { .. } => "frame_residency_publish",
        }
    }

    fn published(&self) -> Option<WorldFramePublished> {
        match self {
            Self::Stage(error) => error.published(),
            Self::Publish { retained, .. } if *retained > 0 => Some(WorldFramePublished {
                cells: 0,
                trees: *retained,
            }),
            Self::Publish { .. } => None,
        }
    }
}

impl fmt::Display for FrameResidencyHostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stage(error) => write!(formatter, "residency frame refused: {error}"),
            Self::Publish { cause, retained } => write!(
                formatter,
                "residency display install refused ({cause}) with {retained} payloads retained"
            ),
        }
    }
}

impl core::error::Error for FrameResidencyHostError {}

/// Drives one frame's residency through the HLOD backend, one line per frame.
///
/// The host owns the [`ResidencyStage`] the frame plans with, so a host does not
/// have to remember the stage's ledger, its limits or the backend's table between
/// frames — [`advance_frame`](Self::advance_frame) is the whole frame.
///
/// # Frame order
///
/// [`advance_frame`](Self::advance_frame) runs the order the runtime's own HLOD
/// host runs, and it runs it in the only place it can: inside the stage's commit.
///
/// 1. **acquire** every key the frame wants, through the provider (the load),
/// 2. **install** the display slots, from the handles step 1 just took,
/// 3. **release** the keys the frame no longer displays or retains,
/// 4. **verify** that every displayed level still has its handle.
///
/// Steps 1-3 are the stage's `plan_frame` commit and step 4 is
/// [`FrameResidencyBackend::verify_no_gap`] over the mirrored slots, so a frame
/// is one call and the ordering rule is enforced by the code that owns the
/// ledger instead of by this host remembering it.
pub struct FrameResidencyHost<R: HlodProxyReader> {
    /// The stage the frame plans with.
    stage: ResidencyStage<FrameResidencyBackend<R>>,
    /// Frames that completed.
    frames: u64,
}

impl<R: HlodProxyReader> FrameResidencyHost<R> {
    /// Binds a byte source to the frame ceilings the host plans under.
    pub fn new(reader: R, limits: ResidencyLimits) -> Self {
        Self::from_backend(FrameResidencyBackend::new(reader, limits), limits)
    }

    /// Binds an already built backend, keeping its handles and counters.
    pub fn from_backend(backend: FrameResidencyBackend<R>, limits: ResidencyLimits) -> Self {
        Self {
            stage: ResidencyStage::new(backend, limits),
            frames: 0,
        }
    }

    /// The stage, for its ledger and report queries.
    #[must_use]
    pub fn stage(&self) -> &ResidencyStage<FrameResidencyBackend<R>> {
        &self.stage
    }

    /// The stage, for a host that changes limits or reads the last report.
    pub fn stage_mut(&mut self) -> &mut ResidencyStage<FrameResidencyBackend<R>> {
        &mut self.stage
    }

    /// The HLOD backend.
    #[must_use]
    pub fn backend(&self) -> &FrameResidencyBackend<R> {
        self.stage.backend()
    }

    /// The HLOD backend, for publishing bytes or draining deferred unloads.
    pub fn backend_mut(&mut self) -> &mut FrameResidencyBackend<R> {
        self.stage.backend_mut()
    }

    /// Frames that completed since the host was built.
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// What the frame holds when it ends.
    #[must_use]
    pub fn usage(&self) -> ResidencyUsage {
        self.stage.backend().usage()
    }

    /// The display slot of `cluster_id` in the last published frame.
    #[must_use]
    pub fn visible(&self, cluster_id: u64) -> Option<VisibleSlot> {
        self.stage.backend().visible(cluster_id)
    }

    /// Displayed `(cluster, level)` pairs of the last published frame.
    #[must_use]
    pub fn visible_levels(&self) -> Vec<(u64, u32)> {
        self.stage.backend().visible_levels()
    }

    /// Destroys the deferred payloads whose last consumer is gone.
    #[must_use]
    pub fn drain_deferred(&mut self) -> HlodUnloadDrain {
        self.stage.backend_mut().drain_unloads()
    }

    /// Advances one frame.
    ///
    /// The report is the stage's own — projected peak, actual end, loaded and
    /// released keys, switches, usage and digest — so the frame's accounting and
    /// the handle table's contents are the same fact, and a caller can compare
    /// two runs of the same demand by digest.
    ///
    /// # Errors
    ///
    /// Returns [`FrameResidencyHostError::Stage`] when the stage refuses the
    /// demand or the backend refuses a load or a release, and
    /// [`FrameResidencyHostError::Publish`] when the published slots cannot be
    /// mirrored. A refused frame changes nothing that a previous frame
    /// published: the stage plans and validates before it mutates, and the
    /// backend's errors are raised before the table changes.
    pub fn advance_frame(
        &mut self,
        frame: u64,
        demand: &ResidencyDemand,
    ) -> Result<ResidencyStageReport, FrameResidencyHostError> {
        let report = self
            .stage
            .plan_frame(frame, demand)
            .map_err(FrameResidencyHostError::Stage)?;
        let switches = report.switches();
        if let Err(cause) = self.stage.backend_mut().publish(switches) {
            let retained = self.stage.resident_count();
            return Err(FrameResidencyHostError::Publish { cause, retained });
        }
        if let Err(cause) = self.stage.backend().verify_no_gap() {
            let retained = self.stage.resident_count();
            return Err(FrameResidencyHostError::Publish { cause, retained });
        }
        self.frames = self.frames.saturating_add(1);
        Ok(report)
    }
}
