//! The frame's residency stage: one frame's loads, switches and releases as a
//! transaction.
//!
//! The frame order already gives residency a slot after streaming publishes the
//! world; what it did not have is an adapter that turns a host's residency demand
//! into a frame's worth of backend work with a single commit point. This module
//! is that adapter, and it is deliberately ignorant of HLOD: the engine's provider
//! binds to [`ResidencyBackend`] on its own side of the dependency edge, and this
//! crate only holds the seam (see `docs/residency_stage_design_zh.md`).
//!
//! ## The three phases of one frame
//!
//! 1. **Derive** — sort the demand, reject what is incoherent, declare the byte
//!    length of everything the frame will hold, and compute the whole plan
//!    (displays, loads, releases, switches) without touching the resident set.
//! 2. **Acquire** — load everything the new display set needs. A failure here
//!    unloads the frame's own partial work, and because nothing has been released
//!    yet the resident set is exactly what it was.
//! 3. **Release** — install the new display set in one step, then unload what the
//!    frame drops. A failure here is reported as retained, because the display set
//!    is already published and rolling it back would be a second publish.
//!
//! Loads happen before the publish and releases happen after it, which is the
//! ordering that makes the invariant hold *at every point of the frame*: the old
//! display set always has its handles until the new one exists, and the new one
//! never appears before its handles do. The price is that a frame's peak resident
//! set can exceed the set it ends with, which is why the handle and byte
//! projections are peaks rather than final counts.
//!
//! ## Failure
//!
//! A refusal (derive or budget) touches nothing. A load failure rolls the frame's
//! own acquires back. A failure after the publish is retained and reported. The
//! stage classifies both cases itself — [`ResidencyStageError::rollback`] and
//! [`ResidencyStageError::recovery`] — instead of leaving the host to infer them
//! from the frame's substep accounting.
//!
//! ## Budget
//!
//! A frame is sized in four dimensions: backend requests, resident handles,
//! resident bytes and display switches. The stage projects all four before the
//! first mutating backend call, refuses a plan that breaks a ceiling, and then
//! reads the handle and byte counts back from the backend so an overrun is
//! reported in the frame that caused it.

pub mod error;
pub mod types;

pub use error::{ResidencyPhase, ResidencyStageError};
pub use types::{
    ResidencyBackend, ResidencyDemand, ResidencyDimension, ResidencyHandle, ResidencyKey,
    ResidencyLimits, ResidencyRequest, ResidencySnapshot, ResidencySpend, ResidencyStageReport,
    ResidencySwitch, ResidencyUsage,
};

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::traits::{ResidencyReceipt, WorldFrameResidency};

/// One display slot: what a cluster shows and the handle that makes it showable.
///
/// The handle is stored beside the level so a gap is detectable by comparing two
/// numbers instead of by trusting that the resident map was updated in step with
/// the display map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Slot {
    level: u32,
    handle: ResidencyHandle,
}

/// What one residency stage holds: its display set and its resident payloads.
///
/// Both maps are ordered, so every iteration — and therefore every plan, report
/// and refusal — is in a total order that does not depend on insertion history.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Ledger {
    slots: BTreeMap<u64, Slot>,
    residents: BTreeMap<ResidencyKey, ResidencyHandle>,
}

/// The plan a demand derives, before a single mutating backend call.
///
/// This is the pure part of a frame: everything here is a function of the demand
/// and the ledger, so a refusal computed from it cannot have had a side effect.
struct Outline {
    acquires: Vec<ResidencyKey>,
    releases: Vec<ResidencyKey>,
    changes: Vec<ResidencySwitch>,
    /// What the frame holds while it holds the most: the old and new resident sets
    /// together, because a load precedes every release.
    peak: BTreeSet<ResidencyKey>,
}

impl Outline {
    /// The frame's spend, once the bytes of the peak set are known.
    fn spend(&self, bytes: u64) -> ResidencySpend {
        ResidencySpend::new(
            self.requests_u32(),
            saturate(self.peak.len()),
            bytes,
            saturate(self.changes.len()),
        )
    }

    /// Backend requests this plan will issue, for the driver's work declaration.
    fn requests(&self) -> u64 {
        saturate(self.acquires.len() + self.releases.len()).into()
    }

    /// Backend requests as a `u32`, for the frame's read-back.
    fn requests_u32(&self) -> u32 {
        saturate(self.acquires.len() + self.releases.len())
    }
}

/// What the commit step actually did.
struct Commit {
    acquired: Vec<ResidencyKey>,
    released: Vec<ResidencyKey>,
}

/// The residency adapter: a ledger, a backend and four ceilings.
///
/// The stage is the only owner of the ledger. A host asks for a residency shape by
/// handing over a [`ResidencyDemand`]; it never inserts a handle or a display on
/// its own, because a display without a handle is exactly the hole this stage
/// exists to make unrepresentable.
pub struct ResidencyStage<B> {
    backend: B,
    limits: ResidencyLimits,
    ledger: Ledger,
    last: Option<ResidencyStageReport>,
}

impl<B: ResidencyBackend> ResidencyStage<B> {
    /// Builds a stage over `backend` with the given ceilings.
    pub fn new(backend: B, limits: ResidencyLimits) -> Self {
        Self {
            backend,
            limits,
            ledger: Ledger::default(),
            last: None,
        }
    }

    /// Builds a stage that refuses nothing.
    pub fn unlimited(backend: B) -> Self {
        Self::new(backend, ResidencyLimits::UNLIMITED)
    }

    /// The backend this stage drives.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The backend, for a host that has to reconfigure it between frames.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// The ceilings this stage enforces.
    pub fn limits(&self) -> ResidencyLimits {
        self.limits
    }

    /// Replaces the ceilings; they apply to the next frame.
    pub fn set_limits(&mut self, limits: ResidencyLimits) {
        self.limits = limits;
    }

    /// The last frame's report, once this stage has committed one.
    pub fn last_report(&self) -> Option<&ResidencyStageReport> {
        self.last.as_ref()
    }

    /// The ledger as a comparable value, for "nothing changed" assertions.
    pub fn snapshot(&self) -> ResidencySnapshot {
        let displays = self
            .ledger
            .slots
            .iter()
            .map(|(cluster, slot)| (*cluster, slot.level))
            .collect();
        let residents = self
            .ledger
            .residents
            .iter()
            .map(|(key, handle)| (*key, *handle))
            .collect();
        ResidencySnapshot::new(displays, residents)
    }

    /// The level `cluster` displays, if any.
    pub fn displayed(&self, cluster: u64) -> Option<u32> {
        self.ledger.slots.get(&cluster).map(|slot| slot.level)
    }

    /// The handle that makes `key` resident, if it is.
    pub fn handle_of(&self, key: ResidencyKey) -> Option<ResidencyHandle> {
        self.ledger.residents.get(&key).copied()
    }

    /// How many payloads are resident.
    pub fn resident_count(&self) -> u32 {
        saturate(self.ledger.residents.len())
    }

    /// Runs one residency frame and reports what it did.
    ///
    /// # Errors
    ///
    /// Returns a [`ResidencyStageError`] when the demand is incoherent, when the
    /// projection breaks a ceiling, when the backend fails, when the frame outspends
    /// its projection, or when the display set would end the frame with a slot that
    /// has no handle. The ledger is unchanged for the first two, and is left
    /// consistent for the rest.
    pub fn plan_frame(
        &mut self,
        frame: u64,
        demand: &ResidencyDemand,
    ) -> Result<ResidencyStageReport, ResidencyStageError<B::Error>> {
        let outline = self.outline(demand)?;
        let bytes = self.declare_all(&outline.peak)?;
        let projected = outline.spend(bytes);
        Self::check_limits(self.limits, projected)?;
        let commit = self.commit(&outline)?;
        self.verify_no_gap()?;
        let usage = self.backend.usage();
        let actual = ResidencySpend::new(
            outline.requests_u32(),
            usage.handles(),
            usage.bytes(),
            saturate(outline.changes.len()),
        );
        self.check_overspend(projected, actual)?;
        let mut released = commit.released;
        released.sort();
        let mut acquired = commit.acquired;
        acquired.sort();
        let digest = digest_of(
            frame,
            projected,
            actual,
            &acquired,
            &released,
            &outline.changes,
            usage,
        );
        let report = ResidencyStageReport::new(
            frame,
            projected,
            actual,
            acquired,
            released,
            outline.changes.clone(),
            usage,
            digest,
        );
        self.last = Some(report.clone());
        Ok(report)
    }

    /// Derives the frame's plan from the demand and the ledger, touching nothing.
    fn outline(&self, demand: &ResidencyDemand) -> Result<Outline, ResidencyStageError<B::Error>> {
        let mut requests: Vec<&ResidencyRequest> = demand.requests().iter().collect();
        requests.sort_by_key(|request| request.cluster());
        if let Some(pair) = requests
            .windows(2)
            .find(|pair| pair[0].cluster() == pair[1].cluster())
        {
            return Err(ResidencyStageError::DuplicateCluster {
                cluster: pair[0].cluster(),
            });
        }
        let mut displays: BTreeMap<u64, u32> = BTreeMap::new();
        let mut wanted: BTreeSet<ResidencyKey> = BTreeSet::new();
        for request in &requests {
            if let Some(level) = request.level() {
                displays.insert(request.cluster(), level);
                wanted.insert(ResidencyKey::new(request.cluster(), level));
            }
            for level in request.retained() {
                wanted.insert(ResidencyKey::new(request.cluster(), *level));
            }
        }
        self.apply_host_releases(demand, &displays, &mut wanted)?;
        let acquires = wanted
            .iter()
            .filter(|key| !self.ledger.residents.contains_key(key))
            .copied()
            .collect();
        let releases = self
            .ledger
            .residents
            .keys()
            .filter(|key| !wanted.contains(key))
            .copied()
            .collect();
        let mut peak: BTreeSet<ResidencyKey> = self.ledger.residents.keys().copied().collect();
        peak.extend(wanted.iter().copied());
        let mut clusters: BTreeSet<u64> = self.ledger.slots.keys().copied().collect();
        clusters.extend(displays.keys().copied());
        let mut changes = Vec::new();
        for cluster in &clusters {
            let from = self.ledger.slots.get(cluster).map(|slot| slot.level);
            let to = displays.get(cluster).copied();
            if from != to {
                changes.push(ResidencySwitch::new(*cluster, from, to));
            }
        }
        Ok(Outline {
            acquires,
            releases,
            changes,
            peak,
        })
    }

    /// Honours the host's explicit releases by removing them from the wanted set.
    ///
    /// The handles are sorted before they are checked, so a demand with two bad
    /// releases reports the same one every run instead of whichever came first. A
    /// release of a payload the frame displays is refused: a display without a
    /// handle is the one shape this stage must never publish.
    fn apply_host_releases(
        &self,
        demand: &ResidencyDemand,
        displays: &BTreeMap<u64, u32>,
        wanted: &mut BTreeSet<ResidencyKey>,
    ) -> Result<(), ResidencyStageError<B::Error>> {
        let mut handles: Vec<ResidencyHandle> = demand.releases().to_vec();
        handles.sort();
        handles.dedup();
        let by_handle: BTreeMap<ResidencyHandle, ResidencyKey> = self
            .ledger
            .residents
            .iter()
            .map(|(key, handle)| (*handle, *key))
            .collect();
        for handle in handles {
            let Some(key) = by_handle.get(&handle).copied() else {
                return Err(ResidencyStageError::UnknownHandle { handle });
            };
            if displays.get(&key.cluster()) == Some(&key.level()) {
                return Err(ResidencyStageError::ReleaseInUse { handle });
            }
            wanted.remove(&key);
        }
        Ok(())
    }

    /// Declares the byte length of everything the frame will hold at its peak.
    ///
    /// The peak is declared rather than the final set: a frame holds the old payload
    /// until the new one is loaded, so the peak is the memory the frame really needs.
    /// Re-asking the backend for a payload it already holds is a pure query.
    fn declare_all(
        &self,
        peak: &BTreeSet<ResidencyKey>,
    ) -> Result<u64, ResidencyStageError<B::Error>> {
        let mut total: u64 = 0;
        for key in peak {
            let bytes =
                self.backend
                    .declare(*key)
                    .map_err(|cause| ResidencyStageError::Backend {
                        phase: ResidencyPhase::Derive,
                        cause,
                        published: 0,
                    })?;
            total = total.saturating_add(bytes);
        }
        Ok(total)
    }

    /// Refuses a projection that breaks one of the four ceilings.
    ///
    /// The dimensions are checked in [`ResidencyDimension::ORDER`], so a demand that
    /// would break two ceilings always names the same one.
    fn check_limits(
        limits: ResidencyLimits,
        projected: ResidencySpend,
    ) -> Result<(), ResidencyStageError<B::Error>> {
        for dimension in ResidencyDimension::ORDER {
            let limit = limits.limit(dimension);
            let value = projected.value(dimension);
            if value > limit {
                return Err(ResidencyStageError::Budget {
                    dimension,
                    projected: value,
                    limit,
                });
            }
        }
        Ok(())
    }

    /// Refuses a frame that spent more than it projected.
    ///
    /// Only an overrun is a failure: a backend that shares payloads between
    /// clusters, or releases more than the projection before the read-back,
    /// legitimately ends a frame smaller than its peak, and reporting that as a
    /// failure would punish the optimisation it just made.
    fn check_overspend(
        &self,
        projected: ResidencySpend,
        actual: ResidencySpend,
    ) -> Result<(), ResidencyStageError<B::Error>> {
        for dimension in ResidencyDimension::ORDER {
            let declared = projected.value(dimension);
            let value = actual.value(dimension);
            if value > declared {
                return Err(ResidencyStageError::Overspend {
                    dimension,
                    declared,
                    actual: value,
                    published: self.resident_count(),
                });
            }
        }
        Ok(())
    }

    /// Executes the outline: acquire, publish, release.
    fn commit(&mut self, outline: &Outline) -> Result<Commit, ResidencyStageError<B::Error>> {
        let mut staged = Vec::new();
        for key in &outline.acquires {
            match self.backend.acquire(*key) {
                Ok(handle) => staged.push((*key, handle)),
                Err(cause) => {
                    self.rollback(staged);
                    return Err(ResidencyStageError::Backend {
                        phase: ResidencyPhase::Acquire,
                        cause,
                        published: self.resident_count(),
                    });
                }
            }
        }
        let mut acquired = Vec::with_capacity(staged.len());
        for (key, handle) in staged {
            self.ledger.residents.insert(key, handle);
            acquired.push(key);
        }
        if let Err(error) = self.publish(outline) {
            // The publish is a defensive check that the acquire set covers every
            // displayed key; if it ever fires, the frame's own loads come back out
            // so the resident set is the set the frame started with.
            for key in &acquired {
                if let Some(handle) = self.ledger.residents.remove(key) {
                    let _ignored = self.backend.release(handle);
                }
            }
            return Err(error);
        }
        let mut released = Vec::new();
        for key in &outline.releases {
            let Some(handle) = self.ledger.residents.get(key).copied() else {
                continue;
            };
            self.backend
                .release(handle)
                .map_err(|cause| ResidencyStageError::Backend {
                    phase: ResidencyPhase::Release,
                    cause,
                    published: self.resident_count(),
                })?;
            self.ledger.residents.remove(key);
            released.push(*key);
        }
        Ok(Commit { acquired, released })
    }

    /// Installs the frame's display set in one step.
    fn publish(&mut self, outline: &Outline) -> Result<(), ResidencyStageError<B::Error>> {
        for change in &outline.changes {
            match change.to() {
                Some(level) => {
                    let key = ResidencyKey::new(change.cluster(), level);
                    let Some(handle) = self.ledger.residents.get(&key).copied() else {
                        return Err(ResidencyStageError::Gap {
                            cluster: change.cluster(),
                            published: self.resident_count(),
                        });
                    };
                    self.ledger
                        .slots
                        .insert(change.cluster(), Slot { level, handle });
                }
                None => {
                    self.ledger.slots.remove(&change.cluster());
                }
            }
        }
        Ok(())
    }

    /// Unloads the acquires of a frame that is being refused.
    ///
    /// This is best effort by construction: the frame is already failing, and a
    /// rollback unload that also fails has no better answer than the backend's own
    /// repair. The first failure is the one reported.
    fn rollback(&mut self, staged: Vec<(ResidencyKey, ResidencyHandle)>) {
        for (_, handle) in staged.into_iter().rev() {
            let _ignored = self.backend.release(handle);
        }
    }

    /// Proves the invariant the stage exists for: every display slot has a handle.
    ///
    /// The check runs after the publish and after the frame's releases, so a slot
    /// that survived the frame with a released or replaced handle is a failure
    /// instead of a hole the renderer would discover.
    fn verify_no_gap(&self) -> Result<(), ResidencyStageError<B::Error>> {
        for (cluster, slot) in &self.ledger.slots {
            let key = ResidencyKey::new(*cluster, slot.level);
            let resident =
                matches!(self.ledger.residents.get(&key), Some(handle) if *handle == slot.handle);
            if !resident {
                return Err(ResidencyStageError::Gap {
                    cluster: *cluster,
                    published: self.resident_count(),
                });
            }
        }
        Ok(())
    }

    /// The work a frame's plan will charge, declared before it runs.
    ///
    /// This is the request count of the outline, computed without asking the backend
    /// anything: the driver charges it to the frame's residency work budget, and the
    /// frame's receipt reports the same number back.
    pub fn declared_work(&self, demand: &ResidencyDemand) -> u64 {
        match self.outline(demand) {
            Ok(outline) => outline.requests(),
            Err(_) => 0,
        }
    }
}

impl<B: ResidencyBackend> WorldFrameResidency for ResidencyStage<B> {
    type Error = ResidencyStageError<B::Error>;
    type View = ResidencyDemand;

    fn plan_work(&self, view: &ResidencyDemand) -> u64 {
        self.declared_work(view)
    }

    fn plan(
        &mut self,
        frame: u64,
        view: &ResidencyDemand,
    ) -> Result<ResidencyReceipt, Self::Error> {
        let report = self.plan_frame(frame, view)?;
        Ok(ResidencyReceipt {
            clusters: saturate(self.ledger.slots.len()),
            switches: report.actual().switches(),
            requests: report.actual().requests(),
            work_units: u64::from(report.actual().requests()),
            digest: report.digest(),
        })
    }
}

/// Widens a length to a `u32`, saturating instead of failing.
///
/// A count that saturates is already far past any ceiling the frame enforces, so a
/// saturated value is refused by the budget rather than reaching a cast.
fn saturate(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// FNV-1a over the frame's plan and outcome.
///
/// The digest covers what the frame intended and what it achieved, in a fixed
/// order, so two runs over the same demand produce the same number and any
/// difference in the plan changes it.
fn digest_of(
    frame: u64,
    projected: ResidencySpend,
    actual: ResidencySpend,
    loaded: &[ResidencyKey],
    released: &[ResidencyKey],
    switches: &[ResidencySwitch],
    usage: ResidencyUsage,
) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for value in [
        frame,
        u64::from(projected.requests()),
        u64::from(projected.handles()),
        projected.bytes(),
        u64::from(projected.switches()),
        u64::from(actual.requests()),
        u64::from(actual.handles()),
        actual.bytes(),
        u64::from(actual.switches()),
        u64::from(usage.handles()),
        usage.bytes(),
    ] {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    for key in loaded.iter().chain(released.iter()) {
        for byte in key.cluster().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
        for byte in key.level().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    for change in switches {
        for byte in change.cluster().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
        for value in [
            change.from().map_or(u64::MAX, u64::from),
            change.to().map_or(u64::MAX, u64::from),
        ] {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(PRIME);
            }
        }
    }
    hash
}
