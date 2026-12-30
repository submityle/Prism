//! Bridging HLOD proxy residency into `prism_world`'s HLOD tick section.
//!
//! [`HlodTickHost`] is the runtime half of the host entry
//! (`hlod_mut`/`complete`/`seed_ready`): it drains the section's pending load
//! queue through an [`HlodProxyProvider`], reports every completion back with
//! [`HlodTickSection::complete`], and applies the levels the section publishes
//! as displayed through the no-gap [`HlodDisplayLedger`].
//!
//! # Frame order
//!
//! One frame is exactly one pass over the section:
//!
//! 1. **load** every pending queue entry in stable key order, completing it in
//!    the section only when the provider produced a handle,
//! 2. **adopt** the section's published display levels, reading a level only if
//!    an earlier frame did not already load it,
//! 3. **release** the levels the section no longer keeps.
//!
//! Because a level is only *displayed* by the section once it is *ready*, and a
//! level only becomes ready through step 1 of an earlier frame, the ledger
//! always holds the handle before the section can display it. A load that fails
//! or is skipped therefore leaves the displayed level exactly where it was:
//! the section never completes the level, never marks it ready, and never
//! switches to it.
//!
//! # Failure and backoff
//!
//! A failing read is not retried on every frame: [`HlodHostConfig`] caps the
//! attempts per asset and spaces them by [`HlodHostConfig::retry_backoff_ticks`].
//! That is the runtime's timeout policy — an asset that never arrives keeps the
//! previous display level forever instead of thrashing the byte source, and the
//! frame reports the keys it skipped so a host can log the stall.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use prism_world::{HlodLoadState, HlodTickSection};
use prism_world_residency::{HlodStreamingCluster, HlodStreamingError};

use crate::hlod_provider::{
    HlodAssetKey, HlodDisplayLedger, HlodDisplayUpdate, HlodLedgerAction, HlodLedgerFrame,
    HlodProviderError, HlodProxyProvider, HlodResidencyError,
};

/// Whether a host frame drains the loads a driver already admitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AdmittedPass {
    /// Only untouched pending entries are loaded, the hand-driven contract.
    Skip,
    /// Admitted in-flight entries are loaded too, the composed contract.
    Drain,
}

/// Retry policy of the tick host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodHostConfig {
    /// Attempts allowed per asset before it is considered unavailable; `0`
    /// retries forever.
    pub max_load_attempts: u32,
    /// Ticks to wait before retrying a failed asset.
    pub retry_backoff_ticks: u64,
    /// Whether a budget denial stops the frame's load pass.
    ///
    /// With the default `true` the pass stops at the first denied admission, so
    /// a frame never issues a load it already knows cannot fit. This is the
    /// fail-closed half of the four budgets.
    pub stop_on_budget: bool,
}

impl Default for HlodHostConfig {
    fn default() -> Self {
        Self {
            max_load_attempts: 0,
            retry_backoff_ticks: 0,
            stop_on_budget: true,
        }
    }
}

impl HlodHostConfig {
    /// Creates a host policy from its three knobs.
    #[must_use]
    pub const fn new(
        max_load_attempts: u32,
        retry_backoff_ticks: u64,
        stop_on_budget: bool,
    ) -> Self {
        Self {
            max_load_attempts,
            retry_backoff_ticks,
            stop_on_budget,
        }
    }
}

/// One queue entry the host loaded during a frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodHostLoad {
    /// Asset that was loaded.
    pub key: HlodAssetKey,
    /// Whether the provider already had it resident.
    pub reused: bool,
}

/// One queue entry the host could not load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodHostFailure {
    /// Asset whose load failed.
    pub key: HlodAssetKey,
    /// Cause reported by the provider.
    pub error: HlodProviderError,
}

/// Result of one host frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodHostFrame {
    /// Tick the frame was applied for.
    pub tick: u64,
    /// Loads that completed and were reported to the section.
    pub loads: Vec<HlodHostLoad>,
    /// Loads that failed, in queue order.
    pub failures: Vec<HlodHostFailure>,
    /// Keys the host skipped because their attempt budget or backoff was not
    /// due yet.
    pub skipped: Vec<HlodAssetKey>,
    /// Whether a budget denial ended the load pass early.
    pub stopped_by_budget: bool,
    /// Ledger actions of the same frame.
    pub ledger: HlodLedgerFrame,
}

impl HlodHostFrame {
    /// Reports whether the frame did anything at all.
    ///
    /// A frame that merely keeps a level displayed is idle: holding a display
    /// is not work, so it must not look like a load to a caller that skips idle
    /// frames.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        let worked = self
            .ledger
            .actions
            .iter()
            .any(|action| !matches!(action, HlodLedgerAction::DisplayHeld { .. }));
        self.loads.is_empty() && self.failures.is_empty() && self.skipped.is_empty() && !worked
    }
}

/// Attempt bookkeeping for one asset.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct HlodAttempt {
    attempts: u32,
    next_tick: u64,
}

/// Executes an [`HlodProxyProvider`] against a live [`HlodTickSection`].
pub struct HlodTickHost<P: HlodProxyProvider> {
    provider: P,
    ledger: HlodDisplayLedger<P::Geometry>,
    config: HlodHostConfig,
    attempts: BTreeMap<HlodAssetKey, HlodAttempt>,
}

impl<P: HlodProxyProvider> HlodTickHost<P> {
    /// Wraps `provider` with the default retry policy.
    #[must_use]
    pub fn new(provider: P) -> Self {
        Self::with_config(provider, HlodHostConfig::default())
    }

    /// Wraps `provider` with an explicit retry policy.
    #[must_use]
    pub fn with_config(provider: P, config: HlodHostConfig) -> Self {
        Self {
            provider,
            ledger: HlodDisplayLedger::new(),
            config,
            attempts: BTreeMap::new(),
        }
    }

    /// Borrows the residency provider.
    #[must_use]
    pub const fn provider(&self) -> &P {
        &self.provider
    }

    /// Mutably borrows the residency provider.
    pub fn provider_mut(&mut self) -> &mut P {
        &mut self.provider
    }

    /// Borrows the display ledger.
    #[must_use]
    pub const fn ledger(&self) -> &HlodDisplayLedger<P::Geometry> {
        &self.ledger
    }

    /// Retry policy of this host.
    #[must_use]
    pub const fn config(&self) -> HlodHostConfig {
        self.config
    }

    /// Seeds an initial display level into the section.
    ///
    /// The handle is loaded and installed in the ledger *before*
    /// [`HlodTickSection::seed_ready`] publishes the level, so the very first
    /// displayed frame already has a resident handle.
    ///
    /// # Errors
    ///
    /// Returns [`HlodHostError::Provider`] when the proxy cannot be loaded and
    /// [`HlodHostError::Section`] when the section rejects the level. Nothing is
    /// seeded in either case.
    pub fn seed(
        &mut self,
        section: &mut HlodTickSection,
        cluster: &HlodStreamingCluster,
        level: u32,
    ) -> Result<(), HlodHostError> {
        let cluster_id = cluster.id();
        let key = HlodAssetKey::new(cluster_id, level);
        let handle = self.provider.load(key)?.handle();
        if handle.key() != key {
            return Err(HlodHostError::MismatchedHandle { key });
        }
        drop(handle);
        section.seed_ready(cluster, level)?;
        let updates = [HlodDisplayUpdate {
            cluster_id,
            display_level: Some(level),
            retained_levels: &[level],
        }];
        let frame = self.ledger.frame(&mut self.provider, 0, &updates);
        self.ledger.verify_no_gap()?;
        if frame.is_empty() {
            return Err(HlodHostError::LedgerRefusedSeed { key });
        }
        Ok(())
    }

    /// Applies one host frame: load the pending queue, adopt the published
    /// display levels, release what is no longer retained.
    ///
    /// # Errors
    ///
    /// Returns [`HlodResidencyError`] only if the ledger would have to display
    /// a level without a resident handle, which by construction cannot happen;
    /// every other failure is reported inside [`HlodHostFrame`].
    pub fn frame(
        &mut self,
        section: &mut HlodTickSection,
        tick: u64,
        clusters: &[HlodStreamingCluster],
    ) -> Result<HlodHostFrame, HlodResidencyError> {
        self.run_frame(section, tick, clusters, AdmittedPass::Skip)
    }

    /// Applies one host frame to a section whose loads were *admitted by a
    /// [`prism_world::StreamingTickDriver`]*.
    ///
    /// The driver's phase ② hands every cluster load it admitted to the
    /// section's queue already marked [`HlodLoadState::InFlight`], because the
    /// hand-off is the cluster twin of `io.submit`: the driver owns the
    /// admission decision, the host owns the read. [`Self::frame`] deliberately
    /// skips those entries — for a hand-driven section they belong to another
    /// loader — so a composed session needs this pass to turn an admitted
    /// level into a resident one.
    ///
    /// Adoption and release are identical to [`Self::frame`]: the levels the
    /// section publishes as displayed are installed in the no-gap ledger.
    ///
    /// # Errors
    ///
    /// Returns [`HlodResidencyError`] only if the ledger would have to display
    /// a level without a resident handle; every other failure is reported inside
    /// [`HlodHostFrame`].
    pub fn frame_admitted(
        &mut self,
        section: &mut HlodTickSection,
        tick: u64,
        clusters: &[HlodStreamingCluster],
    ) -> Result<HlodHostFrame, HlodResidencyError> {
        self.run_frame(section, tick, clusters, AdmittedPass::Drain)
    }

    /// The shared body of [`Self::frame`] and [`Self::frame_admitted`].
    fn run_frame(
        &mut self,
        section: &mut HlodTickSection,
        tick: u64,
        clusters: &[HlodStreamingCluster],
        admitted: AdmittedPass,
    ) -> Result<HlodHostFrame, HlodResidencyError> {
        let mut loads: Vec<HlodHostLoad> = Vec::new();
        let mut failures: Vec<HlodHostFailure> = Vec::new();
        let mut skipped: Vec<HlodAssetKey> = Vec::new();
        let mut stopped_by_budget = false;

        for entry in section.queue() {
            let wanted = match entry.state {
                HlodLoadState::Pending => true,
                HlodLoadState::InFlight => admitted == AdmittedPass::Drain,
            };
            if !wanted {
                continue;
            }
            let key = HlodAssetKey::new(entry.cluster_id, entry.level);
            if !self.due(key, tick) {
                skipped.push(key);
                continue;
            }
            match self.provider.begin_load(key) {
                Ok(ticket) => match self.provider.finish_load(ticket) {
                    Ok(outcome) => {
                        let reused = outcome.is_reused();
                        let handle = outcome.handle();
                        if handle.key() != key {
                            failures.push(HlodHostFailure {
                                key,
                                error: HlodProviderError::UnknownAsset { key },
                            });
                            continue;
                        }
                        drop(handle);
                        self.attempts.remove(&key);
                        section.complete(entry.cluster_id, entry.level);
                        loads.push(HlodHostLoad { key, reused });
                    }
                    Err(error) => {
                        self.note_failure(key, tick);
                        failures.push(HlodHostFailure { key, error });
                    }
                },
                Err(error) => {
                    if error.is_budget_denial() && self.config.stop_on_budget {
                        stopped_by_budget = true;
                        failures.push(HlodHostFailure { key, error });
                        break;
                    }
                    self.note_failure(key, tick);
                    failures.push(HlodHostFailure { key, error });
                }
            }
        }

        let mut catalog: Vec<&HlodStreamingCluster> = clusters.iter().collect();
        catalog.sort_by_key(|cluster| cluster.id());
        catalog.dedup_by_key(|cluster| cluster.id());
        let plans: Vec<(u64, Option<u32>, Vec<u32>)> = catalog
            .iter()
            .map(|cluster| {
                let cluster_id = cluster.id();
                let display = section.display_level(cluster_id);
                let retained = section
                    .state()
                    .cluster(cluster_id)
                    .map(|residency| residency.residence().keys().copied().collect())
                    .unwrap_or_default();
                (cluster_id, display, retained)
            })
            .collect();
        let updates: Vec<HlodDisplayUpdate<'_>> = plans
            .iter()
            .map(|(cluster_id, display_level, retained)| HlodDisplayUpdate {
                cluster_id: *cluster_id,
                display_level: *display_level,
                retained_levels: retained,
            })
            .collect();
        let ledger = self.ledger.frame(&mut self.provider, tick, &updates);
        self.ledger.verify_no_gap()?;
        Ok(HlodHostFrame {
            tick,
            loads,
            failures,
            skipped,
            stopped_by_budget,
            ledger,
        })
    }

    /// Reports whether `key` may be attempted on `tick`.
    fn due(&self, key: HlodAssetKey, tick: u64) -> bool {
        match self.attempts.get(&key) {
            None => true,
            Some(attempt) => {
                let exhausted = self.config.max_load_attempts != 0
                    && attempt.attempts >= self.config.max_load_attempts;
                !exhausted && tick >= attempt.next_tick
            }
        }
    }

    /// Records one failed attempt for `key`.
    fn note_failure(&mut self, key: HlodAssetKey, tick: u64) {
        let attempt = self.attempts.entry(key).or_default();
        attempt.attempts = attempt.attempts.saturating_add(1);
        attempt.next_tick = tick.saturating_add(self.config.retry_backoff_ticks);
    }
}

/// Why a host entry refused to act.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodHostError {
    /// The proxy could not be loaded.
    Provider(HlodProviderError),
    /// The section rejected the seed level.
    Section(HlodStreamingError),
    /// The provider handed back a handle for a different asset.
    MismatchedHandle {
        /// Asset that was requested.
        key: HlodAssetKey,
    },
    /// The ledger did not adopt the seeded level.
    LedgerRefusedSeed {
        /// Asset that was seeded.
        key: HlodAssetKey,
    },
    /// The display ledger lost a handle it should still hold.
    Residency(HlodResidencyError),
}

impl From<HlodProviderError> for HlodHostError {
    fn from(error: HlodProviderError) -> Self {
        Self::Provider(error)
    }
}

impl From<HlodStreamingError> for HlodHostError {
    fn from(error: HlodStreamingError) -> Self {
        Self::Section(error)
    }
}

impl From<HlodResidencyError> for HlodHostError {
    fn from(error: HlodResidencyError) -> Self {
        Self::Residency(error)
    }
}

impl fmt::Display for HlodHostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(error) => write!(f, "HLOD host provider failed: {error}"),
            Self::Section(error) => write!(f, "HLOD host section rejected the seed: {error}"),
            Self::MismatchedHandle { key } => write!(
                f,
                "HLOD host received a handle for the wrong asset while loading ({}, {})",
                key.cluster_id, key.level
            ),
            Self::LedgerRefusedSeed { key } => write!(
                f,
                "HLOD host ledger did not adopt the seeded level ({}, {})",
                key.cluster_id, key.level
            ),
            Self::Residency(error) => write!(f, "HLOD host residency gap: {error}"),
        }
    }
}

impl core::error::Error for HlodHostError {}
