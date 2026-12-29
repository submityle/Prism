//! The synchronous [`AssetServer`]: the front door that turns an
//! [`AssetPath`] into a resident, reference-counted [`Handle`] (design §9.2).
//!
//! # What the server marries together
//! The kernel is built from independent, individually tested pieces — a loader
//! selection + execution table ([`AssetLoaders`]), a byte-source overlay
//! ([`AssetSources`]), a set of type-erased arenas ([`AssetStores`]), a
//! dependency graph ([`DependencyGraph`]), and an error registry
//! ([`ErrorRegistry`]). The `AssetServer` is the one object that drives all of
//! them through a single load pipeline:
//!
//! 1. resolve the path to a produced [`AssetTypeId`] (either requested by the
//!    caller via [`AssetServer::load`] or inferred from loader selection),
//! 2. reserve a slot in the matching arena *before* reading bytes so a
//!    dependency that cycles back finds an in-flight handle instead of
//!    recursing forever,
//! 3. read bytes through the source overlay, decode them through the selected
//!    loader, intern every labeled sub-asset, recursively load every declared
//!    dependency, wire the dependency graph, and finally fulfill the reserved
//!    slot.
//!
//! # Why this first cut is synchronous
//! The async [`LoadScheduler`](crate) of design §9.3/§9.4 (I/O vs CPU worker
//! pools, priority inheritance, backpressure, epoch-based reload supersede)
//! layers *on top of* this pipeline; it does not replace it. Keeping a fully
//! synchronous, deterministic path first means the entire load/dedup/dependency
//! /reload/GC contract is exercisable without a runtime and is the oracle the
//! async scheduler's regression tests check against (§25); exhaustive loom
//! validation remains a separate acceptance gate. The server
//! takes `&self` and guards all mutable state behind a `std::sync::Mutex`, so it
//! is already `Send + Sync` and shareable as an `Arc<AssetServer>` exactly as
//! the ECS resource will be.
//!
//! # Liveness and reclamation
//! A freshly loaded asset's *only* strong handle is the one [`AssetServer::load`]
//! returns to the caller; the server itself holds only `Weak` references in its
//! intern table so deduplication never pins memory. The transitive sub-assets
//! and dependencies of an asset are kept alive by a `retained` table keyed by
//! the owning asset's id. When the caller drops the top-level handle, the arena
//! reclaims that slot, the server prunes the dead `retained` entry, and the
//! sub-assets and dependencies it was keeping alive become reclaimable in turn —
//! a fixpoint that [`AssetServer::collect_releases`] runs to quiescence. A
//! dependency edge that would close a cycle is rejected by the graph and its
//! handle is deliberately *not* retained, so a cyclic reference can never form a
//! reference-counting leak.

#![cfg(feature = "std")]

use crate::cycle_collector;
use crate::dependency::{DependencyError, DependencyGraph};
use crate::error::{AssetError, ErrorRegistry};
use crate::guid::StableGuid;
use crate::handle::{Handle, SoftHandle, UntypedHandle, UntypedWeakHandle};
use crate::id::UntypedAssetId;
use crate::load_state::{LoadState, RecursiveDependencyLoadState};
use crate::loader_exec::{
    AssetLoader, AssetLoaders, DepRequest, ErasedLoadedAsset, FullLoadOutput,
};
use crate::path::AssetPath;
use crate::reload::{ReloadCommit, ReloadCommitGuard, ReloadEpoch};
use crate::reload_plan::ReloadPlan;
use crate::source::{AssetReader, AssetSources};
use crate::stores::AssetStores;
use crate::type_id::AssetTypeId;
use crate::watch::{AssetChangeKind, ChangeBatch};
#[cfg(feature = "file_watcher")]
use crate::watch::{AssetWatchHandle, WatchStartError};
use crate::{Asset, Assets, LoaderId, SuffixConflict};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

#[cfg(test)]
#[path = "server_retry_tests.rs"]
mod server_retry_tests;

#[cfg(test)]
#[path = "server_commit_drop_tests.rs"]
mod server_commit_drop_tests;

#[cfg(test)]
#[path = "server_reclaim_drop_tests.rs"]
mod server_reclaim_drop_tests;

#[cfg(test)]
#[path = "server_sync_drop_tests.rs"]
mod server_sync_drop_tests;

#[cfg(all(test, panic = "unwind"))]
#[path = "server_panic_drop_tests.rs"]
mod server_panic_drop_tests;

/// Identity/catalog refusal returned before a soft-reference load starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SoftLoadError {
    /// The reference contains the reserved null GUID.
    Null,
    /// The persisted or currently resident type disagrees with the request.
    TypeMismatch {
        /// Requested Rust asset type.
        expected: AssetTypeId,
        /// Persisted/resident type tag.
        actual: AssetTypeId,
    },
    /// No path has been registered for this persistent identity.
    UnknownGuid {
        /// Unresolved identity.
        guid: StableGuid,
    },
    /// No loader can produce the requested primary type (or owning source).
    NoLoader {
        /// Unloadable path.
        path: AssetPath,
        /// Requested type.
        type_id: AssetTypeId,
    },
    /// Registering this path would replace a different path with the same GUID.
    CatalogCollision {
        /// Colliding stable identity.
        guid: StableGuid,
        /// Previously registered path.
        existing: AssetPath,
        /// New path which was refused.
        requested: AssetPath,
    },
}

impl core::fmt::Display for SoftLoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Null => f.write_str("soft handle is null"),
            Self::TypeMismatch { expected, actual } => write!(
                f,
                "soft handle type mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::UnknownGuid { guid } => {
                write!(f, "soft handle guid is not in the catalog: {guid:?}")
            }
            Self::NoLoader { path, type_id } => {
                write!(f, "no loader for soft asset {path} of type {type_id:?}")
            }
            Self::CatalogCollision {
                guid,
                existing,
                requested,
            } => write!(
                f,
                "soft catalog identity collision {guid:?}: {existing} versus {requested}"
            ),
        }
    }
}

impl std::error::Error for SoftLoadError {}

/// A runtime publication refused before changing the resident value or graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimePublicationError {
    /// The handle is not a live allocation owned by this server. Slot ids alone
    /// are insufficient: independent servers and arenas can mint equal ids.
    ForeignHandle {
        /// The rejected handle's arena-local id.
        id: UntypedAssetId,
    },
    /// The target belongs to this server, but was not created by
    /// [`AssetServer::insert_runtime`]. Path-loaded assets cannot be overwritten.
    NotRuntimeAsset {
        /// The rejected target.
        id: UntypedAssetId,
    },
    /// The stable type identity is already registered for another Rust type,
    /// or the target handle was retyped to a different Rust type.
    TypeMismatch {
        /// The type identity requested for publication.
        type_id: AssetTypeId,
    },
    /// A strong reference disclosed by the value has no supplied owned handle.
    MissingDependency {
        /// The dependency missing from the explicit handle list.
        id: UntypedAssetId,
    },
    /// A runtime value cannot retain its own allocation.
    SelfDependency {
        /// The target that would own itself.
        id: UntypedAssetId,
    },
    /// The replacement dependency set would introduce a cycle.
    DependencyCycle(DependencyError),
    /// The value's dependency visitor panicked. It runs before locking or
    /// mutating the server, so the previous publication remains usable.
    DependencyVisitorPanicked,
}

impl core::fmt::Display for RuntimePublicationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ForeignHandle { id } => {
                write!(
                    f,
                    "runtime publication handle is not owned by this server: {id:?}"
                )
            }
            Self::NotRuntimeAsset { id } => {
                write!(
                    f,
                    "runtime publication cannot replace a path-loaded asset: {id:?}"
                )
            }
            Self::TypeMismatch { type_id } => {
                write!(
                    f,
                    "runtime publication type does not match its arena: {type_id:?}"
                )
            }
            Self::MissingDependency { id } => {
                write!(
                    f,
                    "runtime publication is missing a dependency handle: {id:?}"
                )
            }
            Self::SelfDependency { id } => {
                write!(f, "runtime publication cannot retain itself: {id:?}")
            }
            Self::DependencyCycle(error) => write!(f, "runtime publication {error}"),
            Self::DependencyVisitorPanicked => {
                f.write_str("runtime publication dependency visitor panicked")
            }
        }
    }
}

impl std::error::Error for RuntimePublicationError {}

fn runtime_references<A: Asset>(
    value: &A,
) -> Result<BTreeSet<UntypedAssetId>, RuntimePublicationError> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut references = BTreeSet::new();
        value.visit_references(&mut |dependency| {
            if let Some(id) = dependency.strong_id() {
                references.insert(id);
            }
        });
        references
    }))
    .map_err(|_| RuntimePublicationError::DependencyVisitorPanicked)
}

/// The runtime asset front door (design §9.2).
///
/// Register loaders and mount byte sources, then call [`AssetServer::load`] to
/// turn an [`AssetPath`] into a [`Handle`]. All mutable state lives behind an
/// internal `std::sync::Mutex`, so the server takes `&self` throughout and is
/// freely shareable as an `Arc<AssetServer>`.
pub struct AssetServer {
    inner: Mutex<AssetServerInner>,
}

pub(crate) enum AsyncLoadPreparation {
    Existing(UntypedHandle),
    New(Box<AsyncLoadPlan>),
}

pub(crate) struct AsyncReloadPlan {
    pub(crate) requested_path: AssetPath,
    pub(crate) requested_handle: UntypedHandle,
    pub(crate) path: AssetPath,
    pub(crate) id: UntypedAssetId,
    pub(crate) type_id: AssetTypeId,
    pub(crate) handle: UntypedHandle,
    pub(crate) sources: AssetSources,
    pub(crate) loaders: AssetLoaders,
    pub(crate) epoch: ReloadCommitGuard,
    pub(crate) source_revision: u64,
}

pub(crate) struct AsyncReloadCandidate {
    pub(crate) assets: Vec<AsyncReloadCandidateAsset>,
}

pub(crate) struct AsyncReloadCandidateAsset {
    pub(crate) path: AssetPath,
    pub(crate) type_id: AssetTypeId,
    pub(crate) output: FullLoadOutput,
}

pub(crate) enum AsyncReloadCommitError {
    Superseded,
    Rejected(String),
}

pub(crate) struct AsyncLoadPlan {
    pub(crate) path: AssetPath,
    pub(crate) id: UntypedAssetId,
    pub(crate) type_id: AssetTypeId,
    pub(crate) handle: UntypedHandle,
    pub(crate) sources: AssetSources,
    pub(crate) loaders: AssetLoaders,
}

/// The lock-guarded interior of an [`AssetServer`]. Every public method locks
/// the mutex and delegates to a `&mut self` method here, so the invariants
/// (intern/catalog consistency, graph wiring, retained liveness) are maintained
/// under a single critical section.
struct AssetServerInner {
    loaders: AssetLoaders,
    sources: AssetSources,
    stores: AssetStores,
    /// Values displaced during publication. The outer guard takes this queue
    /// and unlocks before destroying it, including during unwinding.
    retired_payloads: Vec<Box<dyn core::any::Any + Send>>,
    /// Candidates, indexed across recursive dependency loads. A
    /// successful commit takes its slots; rejected candidates remain owned by
    /// this queue until the outer guard unlocks, including during unwinding.
    staged_payloads: Vec<Option<Box<dyn core::any::Any + Send>>>,
    graph: DependencyGraph,
    errors: ErrorRegistry,
    /// `path -> weak handle` dedup table. Weak so interning never pins an asset
    /// in memory; a dead entry is pruned by [`AssetServer::collect_releases`].
    interned: BTreeMap<AssetPath, UntypedWeakHandle>,
    /// `guid -> path` catalog, populated as paths are loaded, so a
    /// [`SoftHandle`] (which stores only a [`StableGuid`]) can be resolved back
    /// to the concrete path to load (design §9.2 soft references).
    catalog: BTreeMap<StableGuid, AssetPath>,
    /// `owner -> strong handles it keeps alive` (its labeled sub-assets and its
    /// successfully wired dependencies, transitively). Replacing an entry on
    /// reload drops the previous closure's strong refs. Every reserved slot has
    /// an entry, even with no dependencies, so graph cleanup follows arena
    /// reclamation rather than path visibility or ownership promotion.
    retained: BTreeMap<UntypedAssetId, Vec<UntypedHandle>>,
    /// `asset id -> weak owner handle`, used to distinguish external roots
    /// whose allocation is not currently present in another retained vector.
    owner_weaks: BTreeMap<UntypedAssetId, UntypedWeakHandle>,
    /// Pathless allocations created by insert_runtime. Weak ownership remains
    /// in owner_weaks; this provenance set never pins an allocation.
    runtime_assets: BTreeSet<UntypedAssetId>,
    /// Labels whose lifetime has been promoted from their source revision to
    /// the label itself. This records promotions that happen recursively while
    /// the source is still assembling, before its retained closure is
    /// published.
    promoted_labels: BTreeMap<UntypedAssetId, UntypedAssetId>,
    /// Ownership transfers made while the current synchronous candidate is
    /// being assembled. A failed candidate rolls back only its own suffix.
    promotion_journal: Vec<PromotionRecord>,
    promotion_depth: usize,
    /// Epoch arbitration for reload results. It is also useful to async
    /// callers that decode outside this server's state mutex.
    reload_epoch: ReloadEpoch,
    /// Per-source arbitration so unrelated assets can reload concurrently.
    reload_epochs: BTreeMap<AssetPath, ReloadEpoch>,
    /// Incremented whenever the source overlay changes.
    source_revision: u64,
}

struct ServerGuard<'a>(Option<std::sync::MutexGuard<'a, AssetServerInner>>);

impl core::ops::Deref for ServerGuard<'_> {
    type Target = AssetServerInner;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("server guard is held")
    }
}

impl core::ops::DerefMut for ServerGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("server guard is held")
    }
}

impl Drop for ServerGuard<'_> {
    fn drop(&mut self) {
        let retired = core::mem::take(&mut self.retired_payloads);
        let staged = core::mem::take(&mut self.staged_payloads);
        drop(self.0.take());
        drop(staged);
        drop(retired);
    }
}

/// A labeled value held outside storage until the complete reload assembly has
/// passed dependency, cycle, identity, and type validation. Keeping this
/// staging record separate from [`AssetServerInner::graph`] prevents one bad
/// label from committing a partially revised sub-asset set.
struct StagedLabeledAsset<V = Box<dyn core::any::Any + Send>> {
    path: AssetPath,
    id: UntypedAssetId,
    value: V,
    dependencies: Vec<UntypedHandle>,
    handle: UntypedHandle,
}

/// Payload-free staging metadata, also reused by async commits. Values belong to the
/// server guard, not local early-return or unwind scopes.
struct SyncDecodedAsset {
    type_id: AssetTypeId,
    value: usize,
    dependencies: Vec<DepRequest>,
    label: String,
    make_store: fn() -> Box<dyn crate::stores::ErasedAssetStore>,
}

/// Captures one source/label ownership transfer while a candidate revision is
/// being assembled. A failed candidate must undo only transfers made by that
/// candidate; nested loads that successfully commit own their own journal
/// scope and discard it at their commit boundary.
struct PromotionRecord {
    label_id: UntypedAssetId,
    source_id: UntypedAssetId,
    label: UntypedHandle,
    previous_promoted: Option<UntypedAssetId>,
    source_had_label: bool,
    label_had_source: bool,
}

impl AssetServer {
    /// Adds a typed soft-reference catalog entry without reading or decoding.
    ///
    /// A loader must already be registered. Labels may be registered before
    /// their source is loaded, but their emitted type is checked at load time.
    /// Catalog entries follow the server's existing path-reclamation lifecycle;
    /// this is not a persistent external manifest installation API.
    #[expect(
        clippy::result_large_err,
        reason = "structured soft-load diagnostics preserve path and type context"
    )]
    pub fn register_soft_path<A: Asset>(
        &self,
        path: impl Into<AssetPath>,
    ) -> Result<SoftHandle<A>, SoftLoadError> {
        let path = path.into();
        let mut inner = self.lock();
        let type_id = AssetTypeId::of::<A>();
        inner.validate_soft_path(&path, type_id)?;
        let guid = StableGuid::from_path(&path.to_string());
        if let Some(existing) = inner.catalog.get(&guid)
            && existing != &path
        {
            return Err(SoftLoadError::CatalogCollision {
                guid,
                existing: existing.clone(),
                requested: path,
            });
        }
        inner.stores.register::<A>();
        inner.catalog.insert(guid, path);
        Ok(SoftHandle::new(guid, type_id))
    }

    /// Resolves and validates a soft reference without allocating a live asset
    /// or invoking a source reader. Unlike `load_soft`, refusal is a typed error.
    #[expect(
        clippy::result_large_err,
        reason = "structured soft-load diagnostics preserve path and type context"
    )]
    pub fn resolve_soft<A: Asset>(&self, soft: &SoftHandle<A>) -> Result<AssetPath, SoftLoadError> {
        self.lock().resolve_soft(soft)
    }

    #[expect(
        clippy::result_large_err,
        reason = "batch diagnostics retain the failing input index and full error"
    )]
    pub(crate) fn resolve_soft_batch<A: Asset>(
        &self,
        soft: &[SoftHandle<A>],
    ) -> Result<Vec<AssetPath>, (usize, SoftLoadError)> {
        // One catalog snapshot, no I/O, and no mutation on a rejected batch.
        let inner = self.lock();
        soft.iter()
            .enumerate()
            .map(|(index, soft)| inner.resolve_soft(soft).map_err(|error| (index, error)))
            .collect()
    }

    pub(crate) fn inferred_asset_type(&self, path: &AssetPath) -> Option<AssetTypeId> {
        let inner = self.lock();
        inner
            .loaders
            .policy()
            .resolve_untyped(path)
            .and_then(|id| inner.loaders.policy().produced_type(id))
    }

    pub(crate) fn prepare_async_load(
        &self,
        path: AssetPath,
        requested: Option<AssetTypeId>,
    ) -> Result<AsyncLoadPreparation, String> {
        let mut inner = self.lock();
        if path.has_label() {
            return Err("async assembly must start from a primary asset path".into());
        }
        let type_id = match requested {
            Some(ty) => ty,
            None => inner
                .loaders
                .policy()
                .resolve_untyped(&path)
                .and_then(|id| inner.loaders.policy().produced_type(id))
                .ok_or_else(|| format!("no loader for {path}"))?,
        };
        if let Some(handle) = inner
            .interned
            .get(&path)
            .and_then(UntypedWeakHandle::upgrade)
        {
            if handle.id().type_id() != type_id {
                return Err(format!(
                    "asset path is already interned with another type: {path}"
                ));
            }
            if !inner.stores.load_state(handle.id()).is_failed() {
                return Ok(AsyncLoadPreparation::Existing(handle));
            }
            // A terminal failed allocation may still have diagnostic strong
            // handles. Keep that slot (and its failure) intact, but let a new
            // scheduler flight reserve a fresh allocation for this path.
            // Assets has no failed-to-pending transition; merely changing the
            // graph would disagree with the arena's observable load state.
            // Reservation and replacement of the weak intern entry happen
            // under this same lock, so concurrent preparations still dedup.
        }
        let handle = inner
            .stores
            .reserve_by_type(type_id)
            .ok_or_else(|| format!("asset arena unavailable for {path}"))?;
        let id = handle.id();
        inner.retained.entry(id).or_default();
        inner.owner_weaks.insert(id, handle.downgrade());
        inner.interned.insert(path.clone(), handle.downgrade());
        inner
            .catalog
            .insert(StableGuid::from_path(&path.to_string()), path.clone());
        inner.graph.add_asset(id);
        let _ = inner.graph.set_self_state(id, LoadState::Loading);
        Ok(AsyncLoadPreparation::New(Box::new(AsyncLoadPlan {
            path,
            id,
            type_id,
            handle,
            sources: inner.sources.clone(),
            loaders: inner.loaders.clone(),
        })))
    }

    pub(crate) fn prepare_async_reload(
        &self,
        path: AssetPath,
        requested: Option<AssetTypeId>,
    ) -> Result<AsyncReloadPlan, String> {
        let mut inner = self.lock();
        let requested_path = path;
        let requested_handle = inner
            .interned
            .get(&requested_path)
            .and_then(UntypedWeakHandle::upgrade)
            .ok_or_else(|| format!("asset is not resident for async reload: {requested_path}"))?;
        if requested.is_some_and(|type_id| requested_handle.id().type_id() != type_id) {
            return Err(format!(
                "asset path is already interned with another type: {requested_path}"
            ));
        }
        if !matches!(
            inner.stores.load_state(requested_handle.id()),
            LoadState::Loaded
        ) {
            return Err(format!(
                "asset is not ready for async reload: {requested_path}"
            ));
        }
        // A label's type selects its output, never the loader for the source's
        // primary value. The resident source also remains authoritative when
        // it was originally loaded using a non-default typed loader.
        let path = requested_path.clone().without_label();
        let handle = inner
            .interned
            .get(&path)
            .and_then(UntypedWeakHandle::upgrade)
            .ok_or_else(|| format!("asset is not resident for async reload: {path}"))?;
        let type_id = handle.id().type_id();
        if !matches!(inner.stores.load_state(handle.id()), LoadState::Loaded) {
            return Err(format!("asset is not ready for async reload: {path}"));
        }
        let epoch = inner
            .reload_epochs
            .entry(path.clone())
            .or_default()
            .try_begin()
            .ok_or_else(|| "async reload epoch space exhausted".to_string())?;
        Ok(AsyncReloadPlan {
            requested_path,
            requested_handle,
            path,
            id: handle.id(),
            type_id,
            handle,
            sources: inner.sources.clone(),
            loaders: inner.loaders.clone(),
            epoch,
            source_revision: inner.source_revision,
        })
    }

    pub(crate) fn commit_async_load(
        &self,
        plan: AsyncLoadPlan,
        output: FullLoadOutput,
        dependencies: Vec<UntypedHandle>,
        labeled_dependencies: Vec<Vec<UntypedHandle>>,
    ) -> Result<UntypedHandle, String> {
        if output.labeled.len() != labeled_dependencies.len() {
            self.fail_async_load(&plan, "async labeled dependency staging is incomplete");
            return Err("async labeled dependency staging is incomplete".into());
        }
        if output.primary.type_id != plan.type_id {
            self.fail_async_load(&plan, "loader produced an unexpected asset type");
            return Err("loader produced an unexpected asset type".into());
        }
        let FullLoadOutput { primary, labeled } = output;
        let mut inner = self.lock();
        // Reuse the synchronous payload queue before invoking any erased
        // callback. Only indices cross the unwind boundary, so the current
        // label, staged labels and unvisited tail all survive until unlock.
        let primary = inner.stage_sync_asset(primary);
        let labeled: Vec<_> = labeled
            .into_iter()
            .map(|asset| inner.stage_sync_asset(asset))
            .collect();
        if !matches!(inner.stores.load_state(plan.id), LoadState::Loading) {
            let reason = format!("async load slot is no longer loading: {}", plan.path);
            inner.fail(plan.id, &plan.path, reason.clone());
            return Err(reason);
        }

        // Reservations must survive a factory panic after earlier labels have
        // been interned. Catch inside the guard to finish rollback and failure
        // publication without poisoning the mutex or running user Drop code.
        let mut provisional_labels = Vec::new();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut staged_labels = VecDeque::with_capacity(labeled.len());
            let mut label_paths = BTreeSet::new();
            for (sub, sub_dependencies) in labeled.into_iter().zip(labeled_dependencies) {
                let sub_path = plan.path.clone().with_label(sub.label.clone());
                if !label_paths.insert(sub_path.clone()) {
                    return Err("async load emitted a duplicate labeled asset".to_string());
                }
                let handle = if let Some(existing) = inner
                    .interned
                    .get(&sub_path)
                    .and_then(UntypedWeakHandle::upgrade)
                {
                    if existing.id().type_id() != sub.type_id {
                        return Err(format!(
                            "async load labeled asset type changed at {sub_path}"
                        ));
                    }
                    existing
                } else {
                    inner.stores.register_erased(sub.type_id, sub.make_store);
                    let Some(handle) = inner.stores.reserve_by_type(sub.type_id) else {
                        return Err("async load labeled asset arena unavailable".to_string());
                    };
                    inner.retained.entry(handle.id()).or_default();
                    inner.owner_weaks.insert(handle.id(), handle.downgrade());
                    inner.interned.insert(sub_path.clone(), handle.downgrade());
                    inner.catalog.insert(
                        StableGuid::from_path(&sub_path.to_string()),
                        sub_path.clone(),
                    );
                    provisional_labels.push((sub_path.clone(), handle.id()));
                    handle
                };
                staged_labels.push_back(StagedLabeledAsset {
                    path: sub_path,
                    id: handle.id(),
                    value: sub.value,
                    dependencies: sub_dependencies,
                    handle,
                });
            }

            let dependency_ids: Vec<_> = dependencies.iter().map(UntypedHandle::id).collect();
            let mut candidate = inner.graph.clone();
            candidate
                .replace_dependencies(plan.id, dependency_ids)
                .map_err(|error| format!("dependency cycle: {error:?}"))?;
            for staged in &staged_labels {
                let label_dependencies = staged
                    .dependencies
                    .iter()
                    .map(UntypedHandle::id)
                    .chain(core::iter::once(plan.id));
                candidate
                    .replace_dependencies(staged.id, label_dependencies)
                    .map_err(|error| format!("async labeled dependency cycle: {error:?}"))?;
            }

            inner.validate_staged_fulfill(plan.id, primary.value)?;
            for staged in &staged_labels {
                inner.validate_staged_fulfill(staged.id, staged.value)?;
            }

            let mut retained: Vec<UntypedHandle> = dependencies
                .into_iter()
                .filter(|dependency| dependency.id() != plan.id)
                .collect();
            while let Some(staged) = staged_labels.pop_front() {
                inner
                    .fulfill_staged(staged.id, staged.value)
                    .map_err(|error| error.to_string())?;
                let _ = candidate.set_self_state(staged.id, LoadState::Loaded);
                retained.extend(staged.dependencies.into_iter().filter(|dependency| {
                    dependency.id() != plan.id && dependency.id() != staged.id
                }));
                if inner.promoted_labels.get(&staged.id) != Some(&plan.id) {
                    retained.push(staged.handle);
                }
            }
            inner
                .fulfill_staged(plan.id, primary.value)
                .map_err(|error| error.to_string())?;
            inner.graph = candidate;
            let _ = inner.graph.set_self_state(plan.id, LoadState::Loaded);
            inner.retained.insert(plan.id, retained);
            Ok(())
        }));
        let result = match result {
            Ok(result) => result,
            Err(payload) => {
                // A panic_any box may itself reenter or panic during Drop.
                inner.retired_payloads.push(payload);
                Err("asset source or loader panicked".to_string())
            }
        };
        if let Err(reason) = result {
            inner.rollback_staged_labels(&provisional_labels);
            inner.fail(plan.id, &plan.path, reason.clone());
            return Err(reason);
        }
        Ok(plan.handle)
    }

    pub(crate) fn commit_async_reload(
        &self,
        plan: AsyncReloadPlan,
        candidate: AsyncReloadCandidate,
    ) -> Result<UntypedHandle, AsyncReloadCommitError> {
        let AsyncReloadPlan {
            requested_path,
            requested_handle,
            path,
            id,
            type_id,
            handle,
            sources: _,
            loaders: _,
            epoch,
            source_revision,
        } = plan;
        // The closure borrows these iterators. Its rejection or supersession
        // must not destroy candidate payloads while either the server mutex
        // or the epoch gate is held.
        let mut pending_assets = candidate.assets.into_iter();
        let mut pending_labels = Vec::new().into_iter();
        let mut inner = self.lock();
        let mut staged_for_rollback = Vec::new();
        let mut factory_panicked = false;
        let committed = epoch.commit(|| {
            // Catch before unwinding either publication lock. The reservation
            // journal and pending payload iterators live outside this scope,
            // so a factory panic cannot discard the rollback record or run
            // candidate Drop under the server mutex or epoch gate.
            let result = catch_unwind(AssertUnwindSafe(|| {
                if inner.source_revision != source_revision {
                    return Err(AsyncReloadCommitError::Rejected(
                        "async reload source overlay changed".into(),
                    ));
                }
                if !matches!(inner.stores.load_state(id), LoadState::Loaded) {
                    return Err(AsyncReloadCommitError::Rejected(format!(
                        "async reload target is no longer ready: {path}"
                    )));
                }

                let Some(root_asset) = pending_assets
                    .as_slice()
                    .iter()
                    .find(|asset| asset.path == path)
                else {
                    return Err(AsyncReloadCommitError::Rejected(
                        "async reload candidate is missing its root".into(),
                    ));
                };
                if root_asset.type_id != type_id || root_asset.output.primary.type_id != type_id {
                    return Err(AsyncReloadCommitError::Rejected(
                        "loader produced an unexpected asset type".into(),
                    ));
                }
                // Reject before publishing if the exact requested output no longer
                // exists. A source reload can still explicitly retire that label.
                if let Some(label) = requested_path.label() {
                    let sub = root_asset
                        .output
                        .labeled
                        .iter()
                        .find(|sub| sub.label == label)
                        .ok_or_else(|| {
                            AsyncReloadCommitError::Rejected(format!(
                                "labeled asset was not emitted by {path}: {requested_path}"
                            ))
                        })?;
                    if sub.type_id != requested_handle.id().type_id() {
                        return Err(AsyncReloadCommitError::Rejected(format!(
                            "async reload labeled asset type changed at {requested_path}"
                        )));
                    }
                }

                // Every primary in the candidate is reassembled from the same
                // source snapshot. Keep the old label set for each one so a
                // successful closure commit can retire labels removed from an
                // ordinary dependency as well as labels removed from the root.
                let previous_labels_by_source: BTreeMap<
                    AssetPath,
                    Vec<(AssetPath, UntypedAssetId)>,
                > = pending_assets
                    .as_slice()
                    .iter()
                    .map(|asset| (asset.path.clone(), inner.labels_for_source(&asset.path)))
                    .collect();
                let mut handles = BTreeMap::new();
                handles.insert(path.clone(), handle.clone());
                let mut source_assets = BTreeMap::new();
                for asset in pending_assets.as_slice() {
                    if source_assets.insert(asset.path.clone(), ()).is_some() {
                        return Err(AsyncReloadCommitError::Rejected(
                            "async reload candidate contains a duplicate source".into(),
                        ));
                    }
                    if asset.path == path {
                        continue;
                    }
                    if asset.path.has_label() {
                        return Err(AsyncReloadCommitError::Rejected(
                            "async reload candidate contains a labeled source".into(),
                        ));
                    }
                    if let Some(existing) = inner
                        .interned
                        .get(&asset.path)
                        .and_then(UntypedWeakHandle::upgrade)
                    {
                        if existing.id().type_id() != asset.type_id {
                            return Err(AsyncReloadCommitError::Rejected(format!(
                                "async reload dependency type changed at {}",
                                asset.path
                            )));
                        }
                        handles.insert(asset.path.clone(), existing);
                        continue;
                    }
                    inner
                        .stores
                        .register_erased(asset.type_id, asset.output.primary.make_store);
                    let Some(new_handle) = inner.stores.reserve_by_type(asset.type_id) else {
                        return Err(AsyncReloadCommitError::Rejected(
                            "async reload dependency arena unavailable".into(),
                        ));
                    };
                    let new_id = new_handle.id();
                    inner.retained.entry(new_id).or_default();
                    inner.owner_weaks.insert(new_id, new_handle.downgrade());
                    inner
                        .interned
                        .insert(asset.path.clone(), new_handle.downgrade());
                    inner.catalog.insert(
                        StableGuid::from_path(&asset.path.to_string()),
                        asset.path.clone(),
                    );
                    inner.graph.add_asset(new_id);
                    let _ = inner.graph.set_self_state(new_id, LoadState::Loading);
                    staged_for_rollback.push((asset.path.clone(), new_id));
                    handles.insert(asset.path.clone(), new_handle);
                }

                let mut label_paths = BTreeSet::new();
                let mut label_paths_by_source: BTreeMap<AssetPath, BTreeSet<AssetPath>> =
                    BTreeMap::new();
                let mut label_handles = BTreeMap::new();
                let mut staged_labels = Vec::new();
                for asset in pending_assets.as_slice() {
                    let source_handle = handles.get(&asset.path).cloned().ok_or_else(|| {
                        AsyncReloadCommitError::Rejected(
                            "async reload source handle missing".into(),
                        )
                    })?;
                    for sub in &asset.output.labeled {
                        let sub_path = asset.path.clone().with_label(sub.label.clone());
                        if !label_paths.insert(sub_path.clone()) {
                            return Err(AsyncReloadCommitError::Rejected(
                                "async reload emitted a duplicate labeled asset".into(),
                            ));
                        }
                        label_paths_by_source
                            .entry(asset.path.clone())
                            .or_default()
                            .insert(sub_path.clone());
                        let sub_handle = if let Some(existing) = inner
                            .interned
                            .get(&sub_path)
                            .and_then(UntypedWeakHandle::upgrade)
                        {
                            if existing.id().type_id() != sub.type_id {
                                return Err(AsyncReloadCommitError::Rejected(format!(
                                    "async reload labeled asset type changed at {sub_path}"
                                )));
                            }
                            existing
                        } else {
                            inner.stores.register_erased(sub.type_id, sub.make_store);
                            let Some(new_handle) = inner.stores.reserve_by_type(sub.type_id) else {
                                return Err(AsyncReloadCommitError::Rejected(
                                    "async reload labeled asset arena unavailable".into(),
                                ));
                            };
                            let new_id = new_handle.id();
                            inner.retained.entry(new_id).or_default();
                            inner.owner_weaks.insert(new_id, new_handle.downgrade());
                            inner
                                .interned
                                .insert(sub_path.clone(), new_handle.downgrade());
                            inner.catalog.insert(
                                StableGuid::from_path(&sub_path.to_string()),
                                sub_path.clone(),
                            );
                            inner.graph.add_asset(new_id);
                            let _ = inner.graph.set_self_state(new_id, LoadState::Loading);
                            staged_for_rollback.push((sub_path.clone(), new_id));
                            new_handle
                        };
                        label_handles.insert(sub_path.clone(), sub_handle.clone());
                        staged_labels.push((
                            sub_path,
                            sub_handle,
                            source_handle.clone(),
                            sub.type_id,
                        ));
                    }
                }

                let resolve = |dependency: &DepRequest| {
                    let dependency_path = dependency.path.clone();
                    let resolved = label_handles
                        .get(&dependency_path)
                        .or_else(|| handles.get(&dependency_path))
                        .cloned()
                        .or_else(|| {
                            // This candidate owns the complete label set of each
                            // source it stages; old removed labels cannot satisfy
                            // dependencies of its replacement revision.
                            if source_assets.contains_key(&dependency_path.clone().without_label())
                            {
                                return None;
                            }
                            inner
                                .interned
                                .get(&dependency_path)
                                .and_then(UntypedWeakHandle::upgrade)
                        })
                        .ok_or_else(|| {
                            AsyncReloadCommitError::Rejected(format!(
                                "async reload dependency is not resident: {dependency_path}"
                            ))
                        })?;
                    if dependency
                        .expected_type
                        .is_some_and(|expected| resolved.id().type_id() != expected)
                    {
                        return Err(AsyncReloadCommitError::Rejected(format!(
                            "async reload dependency has an unexpected type: {dependency_path}"
                        )));
                    }
                    Ok(resolved)
                };

                let mut graph = inner.graph.clone();
                let mut retained_by_owner = BTreeMap::new();
                for asset in pending_assets.as_slice() {
                    let owner = handles[&asset.path].id();
                    let mut retained = Vec::new();
                    let primary_dependencies = asset
                        .output
                        .primary
                        .dependencies
                        .iter()
                        .map(resolve)
                        .collect::<Result<Vec<_>, _>>()?;
                    graph
                        .replace_dependencies(
                            owner,
                            primary_dependencies.iter().map(UntypedHandle::id),
                        )
                        .map_err(|error| {
                            AsyncReloadCommitError::Rejected(format!(
                                "async reload dependency cycle: {error:?}"
                            ))
                        })?;
                    retained.extend(
                        primary_dependencies
                            .iter()
                            .filter(|dependency| dependency.id() != owner)
                            .cloned(),
                    );
                    for (sub_path, sub_handle, source_handle, _) in &staged_labels {
                        if sub_path.clone().without_label() != asset.path {
                            continue;
                        }
                        let sub = asset
                            .output
                            .labeled
                            .iter()
                            .find(|candidate| {
                                asset.path.clone().with_label(candidate.label.clone()) == *sub_path
                            })
                            .expect("staged label has matching output");
                        let dependencies = sub
                            .dependencies
                            .iter()
                            .map(resolve)
                            .collect::<Result<Vec<_>, _>>()?;
                        graph
                            .replace_dependencies(
                                sub_handle.id(),
                                dependencies
                                    .iter()
                                    .map(UntypedHandle::id)
                                    .chain(core::iter::once(source_handle.id())),
                            )
                            .map_err(|error| {
                                AsyncReloadCommitError::Rejected(format!(
                                    "async reload labeled dependency cycle: {error:?}"
                                ))
                            })?;
                        retained.extend(
                            dependencies
                                .iter()
                                .filter(|dependency| {
                                    dependency.id() != owner && dependency.id() != sub_handle.id()
                                })
                                .cloned(),
                        );
                        if inner.promoted_labels.get(&sub_handle.id()) != Some(&owner) {
                            retained.push(sub_handle.clone());
                        }
                    }
                    retained_by_owner.insert(owner, retained);
                }

                // Check actual Any types as well as the loader's declared tags
                // before changing any payload. No other thread can invalidate
                // these slots between preflight and publication under this lock.
                for asset in pending_assets.as_slice() {
                    inner
                        .validate_fulfill(
                            handles[&asset.path].id(),
                            asset.output.primary.value.as_ref(),
                        )
                        .map_err(AsyncReloadCommitError::Rejected)?;
                    for sub in &asset.output.labeled {
                        let sub_path = asset.path.clone().with_label(sub.label.clone());
                        inner
                            .validate_fulfill(label_handles[&sub_path].id(), sub.value.as_ref())
                            .map_err(AsyncReloadCommitError::Rejected)?;
                    }
                }

                for asset in pending_assets.by_ref() {
                    let owner = handles[&asset.path].id();
                    pending_labels = asset.output.labeled.into_iter();
                    inner
                        .fulfill(owner, asset.output.primary.value)
                        .map_err(|error| AsyncReloadCommitError::Rejected(error.to_string()))?;
                    let _ = graph.set_self_state(owner, LoadState::Loaded);
                    for sub in pending_labels.by_ref() {
                        let sub_path = asset.path.clone().with_label(sub.label.clone());
                        let sub_handle = label_handles[&sub_path].clone();
                        inner
                            .fulfill(sub_handle.id(), sub.value)
                            .map_err(|error| AsyncReloadCommitError::Rejected(error.to_string()))?;
                        let _ = graph.set_self_state(sub_handle.id(), LoadState::Loaded);
                    }
                }
                inner.graph = graph;
                for (owner, retained) in retained_by_owner {
                    inner.retained.insert(owner, retained);
                }
                for (source_path, previous_labels) in previous_labels_by_source {
                    let current_labels = label_paths_by_source
                        .get(&source_path)
                        .cloned()
                        .unwrap_or_default();
                    inner.retire_removed_labels(&source_path, &previous_labels, &current_labels);
                }
                if requested_path.has_label() {
                    inner.promote_label_ownership(&requested_handle, &handle);
                }
                Ok(requested_handle.clone())
            }));
            match result {
                Ok(result) => result,
                Err(payload) => {
                    // panic_any payloads can reenter (or panic) on Drop too.
                    // The guard drains this only after epoch.commit returns
                    // and the server mutex has been released.
                    inner.retired_payloads.push(payload);
                    factory_panicked = true;
                    let reason = "asset source or loader panicked";
                    Err(AsyncReloadCommitError::Rejected(reason.into()))
                }
            }
        });
        match committed {
            ReloadCommit::Committed(Ok(handle)) => Ok(handle),
            ReloadCommit::Committed(Err(error)) => {
                inner.rollback_staged_reload(&staged_for_rollback);
                if factory_panicked {
                    // Preserve the old Ready revision, but publish the panic
                    // diagnostic only after provisional rollback diagnostics.
                    inner.fail(id, &path, "asset source or loader panicked");
                }
                Err(error)
            }
            ReloadCommit::Superseded => Err(AsyncReloadCommitError::Superseded),
        }
    }

    pub(crate) fn fail_async_load(&self, plan: &AsyncLoadPlan, reason: &str) {
        let mut inner = self.lock();
        inner.fail(plan.id, &plan.path, reason.to_string());
    }

    /// Unwind cleanup targets only the original prepared allocation. Its
    /// caller must retain the original strong handle until cleanup completes.
    pub(crate) fn fail_async_load_if_loading(
        &self,
        id: UntypedAssetId,
        path: &AssetPath,
        reason: &str,
    ) {
        let mut inner = self.lock();
        if matches!(inner.graph.self_state(id), LoadState::Loading) {
            inner.fail(id, path, reason.to_string());
        }
    }

    /// Creates an empty server with no loaders registered and no sources
    /// mounted.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(AssetServerInner {
                loaders: AssetLoaders::new(),
                sources: AssetSources::new(),
                stores: AssetStores::new(),
                retired_payloads: Vec::new(),
                staged_payloads: Vec::new(),
                graph: DependencyGraph::new(),
                errors: ErrorRegistry::new(),
                interned: BTreeMap::new(),
                catalog: BTreeMap::new(),
                retained: BTreeMap::new(),
                owner_weaks: BTreeMap::new(),
                runtime_assets: BTreeSet::new(),
                promoted_labels: BTreeMap::new(),
                promotion_journal: Vec::new(),
                promotion_depth: 0,
                reload_epoch: ReloadEpoch::new(),
                reload_epochs: BTreeMap::new(),
                source_revision: 0,
            }),
        }
    }

    fn lock(&self) -> ServerGuard<'_> {
        ServerGuard(Some(match self.inner.lock() {
            Ok(guard) => guard,
            // A loader/source is third-party code and must not permanently
            // brick the server if it panics at the boundary. The load path
            // catches such panics and records a failure; this recovery also
            // makes diagnostics and subsequent requests usable if a panic
            // escaped an older/custom entry point.
            Err(poisoned) => poisoned.into_inner(),
        }))
    }

    /// Registers a typed [`AssetLoader`] and the arena for the asset type it
    /// produces, so a later [`AssetServer::load`] of a matching suffix can both
    /// select the loader and route the decoded value into storage. Returns the
    /// assigned [`LoaderId`] and any advisory suffix [`SuffixConflict`]s.
    pub fn register_loader<L: AssetLoader>(&self, loader: L) -> (LoaderId, Vec<SuffixConflict>) {
        let mut inner = self.lock();
        inner.stores.register::<L::Asset>();
        inner.loaders.register::<L>(loader)
    }

    /// Publishes an owned runtime value in the same typed arena as loaded
    /// assets, without creating a path, loader, or persistent catalog entry.
    /// Returns the sole initial strong handle and emits [`crate::AssetEvent::Added`].
    ///
    /// `dependencies` supplies same-server strong handles for every strong
    /// reference disclosed by [`Asset::visit_references`]. Extra dependencies
    /// are allowed for values that use an input without embedding its handle.
    /// Duplicates are retained once. Soft references are neither resolved nor
    /// retained. Pending and failed dependencies are valid: the new value's own
    /// state is Loaded, while [`Self::recursive_state`] reflects their states.
    ///
    /// Validation runs before inserting any value, graph node, or event. The
    /// server holds only a weak owner reference; dropping the returned handle
    /// and its clones allows normal reclamation of the whole dependency closure.
    pub fn insert_runtime<A: Asset>(
        &self,
        value: A,
        dependencies: impl IntoIterator<Item = UntypedHandle>,
    ) -> Result<Handle<A>, RuntimePublicationError> {
        let references = runtime_references(&value)?;
        let dependencies: Vec<_> = dependencies.into_iter().collect();
        let mut inner = self.lock();
        let dependencies = inner.runtime_dependencies(&references, dependencies, None)?;
        if inner.stores.contains_type_of::<A>() && inner.stores.arena::<A>().is_none() {
            return Err(RuntimePublicationError::TypeMismatch {
                type_id: AssetTypeId::of::<A>(),
            });
        }
        let handle = inner.stores.insert(value);
        let id = handle.id();
        inner.owner_weaks.insert(id, handle.downgrade());
        inner.runtime_assets.insert(id);
        inner.graph.add_asset(id);
        // A freshly minted node has no incoming edges. Every dependency was
        // validated as an existing allocation, so none can reach this node.
        for dependency in &dependencies {
            inner.graph.add_dependency(id, dependency.id());
        }
        let _ = inner.graph.set_self_state(id, LoadState::Loaded);
        inner.retained.insert(id, dependencies);
        Ok(handle
            .typed::<A>()
            .expect("inserted the requested Rust type"))
    }

    /// Atomically replaces a runtime value and its complete dependency set.
    /// The stable asset id and handle allocation are unchanged; success emits
    /// exactly one [`crate::AssetEvent::Modified`]. The value remains Loaded
    /// independently of its dependency closure's recursive readiness.
    ///
    /// The target must have been created by this server's [`Self::insert_runtime`].
    /// Foreign allocations, path-loaded targets, omitted strong dependencies,
    /// self references and dependency cycles are rejected without changing the
    /// old value, dependency ownership, readiness, or event queue. Dependencies
    /// have the same semantics as in insert_runtime. Removed dependencies are
    /// released after commit, and old value destructors run outside the mutex.
    pub fn replace_runtime<A: Asset>(
        &self,
        handle: &Handle<A>,
        value: A,
        dependencies: impl IntoIterator<Item = UntypedHandle>,
    ) -> Result<(), RuntimePublicationError> {
        let references = runtime_references(&value)?;
        let dependencies: Vec<_> = dependencies.into_iter().collect();
        let mut inner = self.lock();
        let id = handle.untyped_id();
        inner.validate_owned_handle(&handle.untyped())?;
        if !inner.runtime_assets.contains(&id) {
            return Err(RuntimePublicationError::NotRuntimeAsset { id });
        }
        if !inner
            .stores
            .arena::<A>()
            .is_some_and(|arena| arena.owns_handle(handle))
        {
            return Err(RuntimePublicationError::TypeMismatch {
                type_id: AssetTypeId::of::<A>(),
            });
        }
        let dependencies = inner.runtime_dependencies(&references, dependencies, Some(id))?;
        inner
            .graph
            .replace_dependencies(id, dependencies.iter().map(UntypedHandle::id))
            .map_err(RuntimePublicationError::DependencyCycle)?;
        // Runtime allocations always contain ready values, and only this API
        // can write them. All fallible checks precede this commit point.
        let previous_value = core::mem::replace(
            inner
                .stores
                .arena_mut::<A>()
                .expect("validated runtime arena")
                .get_mut(handle.id())
                .expect("owned runtime allocation is ready"),
            value,
        );
        let _ = inner.graph.set_self_state(id, LoadState::Loaded);
        inner.graph.clear_stale(id);
        let previous_dependencies = inner.retained.insert(id, dependencies);
        drop(inner);
        drop(previous_value);
        drop(previous_dependencies);
        Ok(())
    }

    /// Mounts a byte [`AssetReader`] under `name` at the given overlay
    /// `priority` (higher wins when the same path exists in several sources).
    pub fn mount(&self, name: &str, reader: Arc<dyn AssetReader>, priority: i32) {
        let mut inner = self.lock();
        inner.sources.mount(name, reader, priority);
        inner.source_revision = inner.source_revision.wrapping_add(1);
    }

    /// Starts a managed platform watcher for a filesystem source.
    ///
    /// The returned handle owns the watcher consumer and must be retained for
    /// as long as hot reload is desired. Dropping it synchronously stops the
    /// consumer and the underlying debouncer. Event collection and batch
    /// application happen off the caller thread; unknown paths remain ignored
    /// by [`Self::apply_change_batch`].
    #[cfg(feature = "file_watcher")]
    pub fn watch(
        self: &Arc<Self>,
        root: impl Into<std::path::PathBuf>,
        source: impl Into<String>,
        window: std::time::Duration,
    ) -> Result<AssetWatchHandle, WatchStartError> {
        AssetWatchHandle::spawn(Arc::clone(self), root, source, window)
    }

    /// Unmounts the source previously mounted under `name`, returning whether a
    /// source was removed.
    pub fn unmount(&self, name: &str) -> bool {
        let mut inner = self.lock();
        let removed = inner.sources.unmount(name);
        if removed {
            inner.source_revision = inner.source_revision.wrapping_add(1);
        }
        removed
    }

    /// Loads the asset at `path` as type `A`, returning a strong [`Handle`]
    /// immediately. The returned handle is live right away; its
    /// [`LoadState`](crate::LoadState) progresses to
    /// [`Loaded`](crate::LoadState::Loaded) once decoding and dependency
    /// resolution finish, or [`Failed`](crate::LoadState::Failed) if anything in
    /// the pipeline errors. Repeated loads of the same path return handles to
    /// the same slot (deduplicated through the intern table).
    #[must_use]
    pub fn load<A: Asset>(&self, path: impl Into<AssetPath>) -> Handle<A> {
        let path = path.into();
        let mut inner = self.lock();
        inner.stores.register::<A>();
        match inner.load_path(path, Some(AssetTypeId::of::<A>())) {
            Some(handle) => handle.typed::<A>().unwrap_or_else(|| {
                inner.reserve_failed::<A>("asset path is already interned with another type")
            }),
            // Only reachable if the arena vanished between registration and
            // reservation, which cannot happen under the held lock; fail
            // defensively rather than panic.
            None => inner.reserve_failed::<A>("asset arena unavailable"),
        }
    }

    /// Loads the asset at `path` without a statically known type, inferring the
    /// produced type from loader selection. Returns `None` if no registered
    /// loader claims the path (so no arena can be chosen).
    #[must_use]
    pub fn load_untyped(&self, path: impl Into<AssetPath>) -> Option<UntypedHandle> {
        let path = path.into();
        self.lock().load_path(path, None)
    }

    /// Resolves a [`SoftHandle`] to a concrete load. A null soft handle, a guid
    /// absent from the catalog, or a type that disagrees with `A` yields a
    /// [`Failed`](crate::LoadState::Failed) handle carrying the reason rather
    /// than panicking, so persisted references survive missing or retyped
    /// targets gracefully (design §9.2).
    #[must_use]
    pub fn load_soft<A: Asset>(&self, soft: &SoftHandle<A>) -> Handle<A> {
        let mut inner = self.lock();
        if soft.is_null() {
            return inner.reserve_failed::<A>("soft handle is null");
        }
        if soft.type_id() != AssetTypeId::of::<A>() {
            return inner.reserve_failed::<A>("soft handle type does not match requested type");
        }
        let Some(path) = inner.catalog.get(&soft.guid()).cloned() else {
            return inner.reserve_failed::<A>("soft handle guid is not in the catalog");
        };
        inner.stores.register::<A>();
        match inner.load_path(path, Some(AssetTypeId::of::<A>())) {
            Some(handle) => handle.typed::<A>().unwrap_or_else(|| {
                inner.reserve_failed::<A>("soft asset path is already interned with another type")
            }),
            None => inner.reserve_failed::<A>("asset arena unavailable"),
        }
    }

    /// Forces the asset at `path` to be re-read and re-decoded in place,
    /// overwriting the existing slot and emitting a modification event, if it is
    /// currently resident; otherwise behaves like [`AssetServer::load_untyped`].
    /// This is the manual counterpart to the §12 hot-reload watcher. Returns the
    /// handle to the (re)loaded asset, or `None` if it was neither resident nor
    /// loadable.
    pub fn reload(&self, path: impl Into<AssetPath>) -> Option<UntypedHandle> {
        let requested_path = path.into();
        let mut inner = self.lock();
        // A label is an output of its source loader, not an independently
        // reloadable file. Reloading `scene.gltf#Mesh0` must therefore use the
        // primary source as the transaction root; otherwise the old code
        // marked the label stale, skipped it in the reload loop, and left the
        // source loader's complete labeled revision untouched.
        let path = requested_path.clone().without_label();
        let guard = inner.reload_epoch.begin();
        match guard.commit(|| {
            if let Some(handle) = inner
                .interned
                .get(&path)
                .and_then(UntypedWeakHandle::upgrade)
            {
                let id = handle.id();
                let affected = inner.graph.invalidate(id);
                let affected: BTreeSet<_> = affected.into_iter().collect();
                let order = ReloadPlan::build(&inner.graph, affected.iter().copied())
                    .expect("the live dependency graph is acyclic");
                for affected_id in order {
                    if !affected.contains(&affected_id) {
                        continue;
                    }
                    // Labeled sub-assets are committed by reloading their
                    // owning source asset; decoding a label directly would
                    // route the source loader's primary value into the wrong
                    // typed slot. The owning source is included in the graph
                    // closure when it depends on this sub-asset.
                    let Some((affected_path, affected_handle)) =
                        inner.interned.iter().find_map(|(candidate, weak)| {
                            weak.upgrade()
                                .filter(|candidate_handle| candidate_handle.id() == affected_id)
                                .map(|candidate_handle| (candidate.clone(), candidate_handle))
                        })
                    else {
                        continue;
                    };
                    if affected_path.has_label() {
                        inner.graph.clear_stale(affected_id);
                        continue;
                    }
                    inner.graph.clear_stale(affected_id);
                    let _ = inner.graph.set_self_state(affected_id, LoadState::Loading);
                    inner.finalize_safe(affected_path, affected_id, affected_id.type_id());
                    drop(affected_handle);
                }
                Some(handle)
            } else {
                // Preserve the public contract for an unknown label: loading
                // the source is allowed to intern the label, but the return
                // value is the exact requested handle when it exists.
                let source_handle = inner.load_path(path.clone(), None)?;
                if requested_path.has_label() {
                    inner
                        .interned
                        .get(&requested_path)
                        .and_then(UntypedWeakHandle::upgrade)
                } else {
                    Some(source_handle)
                }
            }
        }) {
            ReloadCommit::Committed(handle) => handle.and_then(|handle| {
                if requested_path.has_label() {
                    inner
                        .interned
                        .get(&requested_path)
                        .and_then(UntypedWeakHandle::upgrade)
                } else {
                    Some(handle)
                }
            }),
            ReloadCommit::Superseded => None,
        }
    }

    /// Applies one debounced watcher batch to resident assets.
    ///
    /// The watcher deliberately does not own an [`AssetServer`], which keeps
    /// platform event collection independent from loader execution. This
    /// method is the concrete hand-off between the two: every change is
    /// processed in stable batch order and each affected source is reloaded
    /// through the same dependency-aware, atomic assembly path as manual
    /// [`AssetServer::reload`]. Unknown paths are ignored because a filesystem
    /// watcher must not implicitly load every file in a project. A rename
    /// reloads both the old resident path (so a removed source is diagnosed)
    /// and the new resident path; it does not silently change stable identity.
    pub fn apply_change_batch(&self, batch: &ChangeBatch) -> Vec<UntypedHandle> {
        let mut handles = Vec::new();
        for change in batch.changes() {
            let path = qualify_change_path(&change.source, &change.path);
            match &change.kind {
                AssetChangeKind::Created | AssetChangeKind::Modified | AssetChangeKind::Removed => {
                    if self.is_resident_source(&path)
                        && let Some(handle) = self.reload(path)
                    {
                        handles.push(handle);
                    }
                }
                AssetChangeKind::Renamed { from, to } => {
                    let from = qualify_change_path(&change.source, from);
                    let to = qualify_change_path(&change.source, to);
                    if self.is_resident_source(&from)
                        && let Some(handle) = self.reload(from)
                    {
                        handles.push(handle);
                    }
                    if self.is_resident_source(&to)
                        && let Some(handle) = self.reload(to)
                    {
                        handles.push(handle);
                    }
                }
            }
        }
        handles
    }

    fn is_resident_source(&self, path: &AssetPath) -> bool {
        let source_path = path.clone().without_label();
        let inner = self.lock();
        inner.interned.iter().any(|(candidate, weak)| {
            candidate.clone().without_label() == source_path && weak.strong_count() > 0
        })
    }

    /// The [`LoadState`] of `id` (its own state, not its dependency closure).
    #[must_use]
    pub fn load_state(&self, id: UntypedAssetId) -> LoadState {
        self.lock().stores.load_state(id)
    }

    /// The recursive load state of `id`'s full dependency closure (design §8).
    #[must_use]
    pub fn recursive_state(&self, id: UntypedAssetId) -> RecursiveDependencyLoadState {
        self.lock().graph.recursive_state(id)
    }

    /// Whether `id` has finished loading successfully.
    #[must_use]
    pub fn is_loaded(&self, id: UntypedAssetId) -> bool {
        matches!(self.lock().stores.load_state(id), LoadState::Loaded)
    }

    /// The number of resident asset slots across all arenas.
    #[must_use]
    pub fn total_assets(&self) -> usize {
        self.lock().stores.total_assets()
    }

    /// The number of registered loaders.
    #[must_use]
    pub fn loader_count(&self) -> usize {
        self.lock().loaders.len()
    }

    /// Reads an asset by value through a closure while the lock is held. Returns
    /// `None` if the asset is not resident as type `A`. The closure form avoids
    /// handing out a reference whose lifetime would outlive the lock.
    #[must_use]
    pub fn with_asset<A: Asset, R>(
        &self,
        id: crate::id::AssetId<A>,
        f: impl FnOnce(&A) -> R,
    ) -> Option<R> {
        let inner = self.lock();
        inner.stores.get::<A>(id).map(f)
    }

    /// Reads a typed arena under the server lock without consuming its events.
    ///
    /// `None` means the arena is absent, not that a particular asset is missing.
    /// This distinction lets extraction observers select the same authoritative
    /// source as the event-draining extractor. The closure must not reenter this
    /// server while its lock is held.
    #[must_use]
    pub fn with_asset_arena<A: Asset, R>(&self, f: impl FnOnce(&Assets<A>) -> R) -> Option<R> {
        let inner = self.lock();
        inner.stores.arena::<A>().map(f)
    }

    /// Atomically drains one typed arena's events and snapshots its current
    /// ready values for added/modified events.
    ///
    /// The returned ids are the server arena's original generational ids; no
    /// second render-side asset identity is minted. The event queue and the
    /// source snapshots are obtained while the server mutex is held, so a
    /// reload cannot interleave between the two operations. `None` means the
    /// server has not registered an arena for `A`.
    #[must_use]
    pub fn drain_events_with_snapshots<A: Asset + Clone>(
        &self,
    ) -> Option<(Vec<crate::AssetEvent<A>>, Vec<(crate::AssetId<A>, A)>)> {
        let mut inner = self.lock();
        inner
            .stores
            .arena_mut::<A>()
            .map(Assets::drain_events_with_snapshots)
    }

    /// Runs the reclamation fixpoint: advances every arena's grace frame,
    /// prunes dead intern entries, drops the retained closures of reclaimed
    /// owners, and repeats until nothing more can be freed. Returns the total
    /// number of asset slots reclaimed. See the module docs for the liveness
    /// model. Payload destructors run between passes, outside the server lock;
    /// handles owned by those payloads participate in the same fixpoint.
    pub fn collect_releases(&self) -> usize {
        let mut total = 0;
        let mut advance = true;
        loop {
            let (reclaimed, pruned) = {
                let mut inner = self.lock();
                inner.collect_releases_pass(advance)
            };
            total += reclaimed;
            if reclaimed == 0 && !pruned {
                return total;
            }
            advance = false;
        }
    }

    /// Reclaims abandoned slots once without advancing grace frames, then prunes
    /// the server's dead bookkeeping. Prefer [`AssetServer::collect_releases`]
    /// for the full deferred-reclaim semantics (design §6.2).
    pub fn remove_unused(&self) -> usize {
        let mut inner = self.lock();
        let AssetServerInner {
            stores,
            retired_payloads,
            ..
        } = &mut *inner;
        let reclaimed = stores.remove_unused_deferred(retired_payloads);
        inner.prune_dead();
        reclaimed
    }
}

fn qualify_change_path(source: &str, path: &AssetPath) -> AssetPath {
    if source.is_empty() || path.has_scheme() {
        path.clone()
    } else {
        path.clone().with_scheme(source)
    }
}

impl Default for AssetServer {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetServerInner {
    fn stage_sync_asset(&mut self, asset: ErasedLoadedAsset) -> SyncDecodedAsset {
        let ErasedLoadedAsset {
            type_id,
            value,
            dependencies,
            label,
            make_store,
        } = asset;
        let index = self.staged_payloads.len();
        self.staged_payloads.push(Some(value));
        SyncDecodedAsset {
            type_id,
            value: index,
            dependencies,
            label,
            make_store,
        }
    }

    fn validate_staged_fulfill(&self, id: UntypedAssetId, index: usize) -> Result<(), String> {
        let value = self.staged_payloads[index]
            .as_deref()
            .expect("staged candidate has not been published");
        self.validate_fulfill(id, value)
    }

    fn fulfill_staged(
        &mut self,
        id: UntypedAssetId,
        index: usize,
    ) -> Result<bool, crate::stores::StoreError> {
        let value = self.staged_payloads[index]
            .take()
            .expect("staged candidate is published only once");
        self.fulfill(id, value)
    }

    fn validate_fulfill(
        &self,
        id: UntypedAssetId,
        value: &(dyn core::any::Any + Send),
    ) -> Result<(), String> {
        match self.stores.validate_fulfill_erased(id, value) {
            Ok(true) => Ok(()),
            Ok(false) => Err("asset publication target is stale".into()),
            Err(error) => Err(error.to_string()),
        }
    }

    fn fulfill(
        &mut self,
        id: UntypedAssetId,
        value: Box<dyn core::any::Any + Send>,
    ) -> Result<bool, crate::stores::StoreError> {
        self.stores
            .fulfill_erased_deferred(id, value, &mut self.retired_payloads)
    }

    fn fail_payload(&mut self, id: UntypedAssetId, error: crate::error::AssetErrorId) -> bool {
        self.stores
            .fail_erased_deferred(id, error, &mut self.retired_payloads)
    }
    fn validate_owned_handle(&self, handle: &UntypedHandle) -> Result<(), RuntimePublicationError> {
        let owned = self.stores.contains(handle.id())
            && self
                .owner_weaks
                .get(&handle.id())
                .and_then(UntypedWeakHandle::upgrade)
                .is_some_and(|owner| owner.handle_id() == handle.handle_id());
        if owned {
            Ok(())
        } else {
            Err(RuntimePublicationError::ForeignHandle { id: handle.id() })
        }
    }

    fn runtime_dependencies(
        &self,
        references: &BTreeSet<UntypedAssetId>,
        dependencies: Vec<UntypedHandle>,
        owner: Option<UntypedAssetId>,
    ) -> Result<Vec<UntypedHandle>, RuntimePublicationError> {
        let mut owned = BTreeMap::new();
        for dependency in dependencies {
            // Check every allocation before deduplicating: a foreign handle
            // can have the same arena-local id as a valid local dependency.
            self.validate_owned_handle(&dependency)?;
            if owner == Some(dependency.id()) {
                return Err(RuntimePublicationError::SelfDependency {
                    id: dependency.id(),
                });
            }
            owned.entry(dependency.id()).or_insert(dependency);
        }
        for &id in references {
            if owner == Some(id) {
                return Err(RuntimePublicationError::SelfDependency { id });
            }
            if !owned.contains_key(&id) {
                return Err(RuntimePublicationError::MissingDependency { id });
            }
        }
        Ok(owned.into_values().collect())
    }

    #[expect(
        clippy::result_large_err,
        reason = "structured soft-load diagnostics preserve path and type context"
    )]
    fn validate_soft_path(
        &self,
        path: &AssetPath,
        expected: AssetTypeId,
    ) -> Result<(), SoftLoadError> {
        if let Some(handle) = self.interned.get(path).and_then(UntypedWeakHandle::upgrade) {
            let actual = handle.id().type_id();
            if actual != expected {
                return Err(SoftLoadError::TypeMismatch { expected, actual });
            }
            // A resident label does not need a separately registered loader.
            return Ok(());
        }
        let loadable = if path.has_label() {
            self.loaders
                .policy()
                .resolve_untyped(&path.clone().without_label())
                .is_some()
        } else {
            self.loaders
                .policy()
                .resolve_for_type(path, expected)
                .is_some()
        };
        if !loadable {
            return Err(SoftLoadError::NoLoader {
                path: path.clone(),
                type_id: expected,
            });
        }
        Ok(())
    }

    #[expect(
        clippy::result_large_err,
        reason = "structured soft-load diagnostics preserve path and type context"
    )]
    fn resolve_soft<A: Asset>(&self, soft: &SoftHandle<A>) -> Result<AssetPath, SoftLoadError> {
        if soft.is_null() {
            return Err(SoftLoadError::Null);
        }
        let expected = AssetTypeId::of::<A>();
        if soft.type_id() != expected {
            return Err(SoftLoadError::TypeMismatch {
                expected,
                actual: soft.type_id(),
            });
        }
        let path = self
            .catalog
            .get(&soft.guid())
            .ok_or(SoftLoadError::UnknownGuid { guid: soft.guid() })?;
        self.validate_soft_path(path, expected)?;
        Ok(path.clone())
    }

    /// The core load pipeline. Returns a strong handle to the (reserved and
    /// then fulfilled) asset, or `None` if no type could be resolved for an
    /// untyped load or no arena exists for the resolved type.
    fn load_path(
        &mut self,
        path: AssetPath,
        requested: Option<AssetTypeId>,
    ) -> Option<UntypedHandle> {
        // A label names an output produced by its source asset's loader, not a
        // file with an independently selectable suffix. Resolve an existing
        // label before suffix dispatch, or load the source first so its labels
        // are registered, then return the exact interned sub-asset handle.
        if let Some(handle) = self
            .interned
            .get(&path)
            .and_then(UntypedWeakHandle::upgrade)
        {
            // A label is a revision output, not an independently persistent
            // asset.  Once a source revision removed it, the old slot is
            // deliberately failed so existing consumers can observe the
            // invalidation.  Do not let a later `load_soft`/`load_untyped`
            // request keep returning that failed historical slot: remove the
            // weak catalog entry and let the source revision decide whether a
            // replacement label exists.
            if path.has_label() && self.stores.load_state(handle.id()).is_failed() {
                self.interned.remove(&path);
                let guid = StableGuid::from_path(&path.to_string());
                if self.catalog.get(&guid) == Some(&path) {
                    self.catalog.remove(&guid);
                }
            } else {
                let handle = requested
                    .is_none_or(|type_id| handle.id().type_id() == type_id)
                    .then_some(handle)?;
                if path.has_label()
                    && let Some(source) = self
                        .interned
                        .get(&path.clone().without_label())
                        .and_then(UntypedWeakHandle::upgrade)
                {
                    self.promote_label_ownership(&handle, &source);
                }
                return Some(handle);
            }
        }
        if path.has_label() {
            let source_path = path.clone().without_label();
            // Keep the source handle alive while transferring ownership to the
            // label. The source loader may have been reached only recursively;
            // dropping this temporary before promotion would make the weak
            // intern entry look dead and lose the source->label hand-off.
            let source_handle = self.load_path(source_path, None)?;
            let handle = self
                .interned
                .get(&path)
                .and_then(UntypedWeakHandle::upgrade)?;
            let handle = requested
                .is_none_or(|type_id| handle.id().type_id() == type_id)
                .then_some(handle)?;
            self.promote_label_ownership(&handle, &source_handle);
            return Some(handle);
        }

        // Resolve the requested type before deduplication. A path may be
        // requested through two typed APIs; returning the first path's handle
        // and letting a later typed downcast panic would turn a content error
        // into process failure.
        let type_id = match requested {
            Some(ty) => ty,
            None => {
                let lid = self.loaders.policy().resolve_untyped(&path)?;
                self.loaders.policy().produced_type(lid)?
            }
        };

        // 1. Dedup / cycle guard: an already-interned path (resident or
        //    in-flight) short-circuits to the existing handle.
        // 3. Reserve the slot before any I/O so a dependency cycling back to
        //    this path finds the in-flight handle in step 1.
        let handle = self.stores.reserve_by_type(type_id)?;
        let id = handle.id();
        self.retained.entry(id).or_default();
        self.owner_weaks.insert(id, handle.downgrade());

        // 4. Intern (weak) and catalog before decoding.
        self.interned.insert(path.clone(), handle.downgrade());
        self.catalog
            .insert(StableGuid::from_path(&path.to_string()), path.clone());

        // 5. Register the graph node and mark it loading.
        self.graph.add_asset(id);
        let _ = self.graph.set_self_state(id, LoadState::Loading);

        // 6. Read, decode, wire dependencies and sub-assets, fulfill.
        self.finalize_safe(path, id, type_id);
        Some(handle)
    }

    /// Transfers the temporary source-owned reference for a labeled output to
    /// the label once a caller actually requests that output. The source keeps
    /// labels alive until they are first resolved so nested loads can observe
    /// them; after transfer the label keeps its source revision alive instead.
    /// This avoids both a weak-label race during initial assembly and a
    /// permanent source <-> label strong-reference cycle.
    fn promote_label_ownership(&mut self, label: &UntypedHandle, source: &UntypedHandle) {
        let source_id = source.id();
        let label_id = label.id();
        // A later resolution must not remove a reference installed as a real
        // dependency after the initial source-owned reference was transferred.
        if self.promoted_labels.get(&label_id) == Some(&source_id) {
            return;
        }
        let source_had_label = self
            .retained
            .get(&source_id)
            .is_some_and(|retained| retained.iter().any(|handle| handle.id() == label_id));
        let label_had_source = self
            .retained
            .get(&label_id)
            .is_some_and(|retained| retained.iter().any(|handle| handle.id() == source_id));
        if self.promotion_depth != 0 {
            self.promotion_journal.push(PromotionRecord {
                label_id,
                source_id,
                label: label.clone(),
                previous_promoted: self.promoted_labels.get(&label_id).copied(),
                source_had_label,
                label_had_source,
            });
        }
        if let Some(retained) = self.retained.get_mut(&source_id) {
            retained.retain(|handle| handle.id() != label_id);
        }
        self.promoted_labels.insert(label_id, source_id);
        let label_retained = self.retained.entry(label_id).or_default();
        if !label_retained.iter().any(|handle| handle.id() == source_id) {
            label_retained.push(source.clone());
        }
    }

    /// Executes format/plugin code behind a panic boundary. A panic is a load
    /// failure, never a reason to poison the server mutex or leave a reserved
    /// slot looking permanently in-flight.
    fn finalize_safe(&mut self, path: AssetPath, id: UntypedAssetId, type_id: AssetTypeId) {
        let failure_path = path.clone();
        let checkpoint = self.promotion_journal.len();
        // Keep reservations outside the unwind scope too: an erased label's
        // store factory can panic after earlier labels have reserved slots.
        let mut provisional_labels = Vec::new();
        self.promotion_depth += 1;
        let (committed, panicked) = match catch_unwind(AssertUnwindSafe(|| {
            self.finalize(path, id, type_id, &mut provisional_labels)
        })) {
            Ok(committed) => (committed, false),
            Err(payload) => {
                // panic_any may carry user Drop code, just like an asset. Do
                // not implicitly destroy the caught box under this mutex.
                self.retired_payloads.push(payload);
                (false, true)
            }
        };
        if !committed {
            self.rollback_promotions(checkpoint);
        } else {
            self.promotion_journal.truncate(checkpoint);
        }
        if panicked {
            self.rollback_staged_labels(&provisional_labels);
            self.fail(id, &failure_path, "asset source or loader panicked");
        }
        self.promotion_depth -= 1;
    }

    fn rollback_promotions(&mut self, checkpoint: usize) {
        while self.promotion_journal.len() > checkpoint {
            let record = self
                .promotion_journal
                .pop()
                .expect("journal length checked");
            if let Some(previous) = record.previous_promoted {
                self.promoted_labels.insert(record.label_id, previous);
            } else {
                self.promoted_labels.remove(&record.label_id);
            }
            if record.source_had_label
                && let Some(source_retained) = self.retained.get_mut(&record.source_id)
                && !source_retained
                    .iter()
                    .any(|handle| handle.id() == record.label_id)
            {
                source_retained.push(record.label.clone());
            }
            if !record.label_had_source
                && let Some(label_retained) = self.retained.get_mut(&record.label_id)
            {
                label_retained.retain(|handle| handle.id() != record.source_id);
            }
        }
    }

    /// Reads bytes for `path`, decodes them as `type_id`, interns labeled
    /// sub-assets, recursively loads dependencies and wires the graph, then
    /// fulfills the reserved slot `id`. A first-load failure transitions the
    /// slot to [`LoadState::Failed`] with a recorded [`AssetError`]; a reload
    /// failure keeps the existing ready payload and restores `Loaded` state.
    fn finalize(
        &mut self,
        path: AssetPath,
        id: UntypedAssetId,
        type_id: AssetTypeId,
        provisional_labels: &mut Vec<(AssetPath, UntypedAssetId)>,
    ) -> bool {
        let had_ready_value = matches!(self.stores.load_state(id), LoadState::Loaded);
        let previous_labels = self.labels_for_source(&path);
        let bytes = match self.loaders.read_for_type(&self.sources, &path, type_id) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.fail(id, &path, error);
                return false;
            }
        };

        // Always decode via the requested type so the produced value lands in
        // exactly the arena we reserved against.
        let output = match self.loaders.load_for_type_deferred(
            &path,
            type_id,
            &bytes,
            &mut self.retired_payloads,
        ) {
            Ok(output) => output,
            Err(err) => {
                self.fail(id, &path, err.to_string());
                return false;
            }
        };
        let FullLoadOutput { primary, labeled } = output;
        // Move every payload under the guard before any validation or recursive
        // loading. Recursive calls only append, so candidate indices remain
        // stable and every rejected iterator tail survives until unlock.
        let primary = self.stage_sync_asset(primary);
        let labeled: Vec<_> = labeled
            .into_iter()
            .map(|asset| self.stage_sync_asset(asset))
            .collect();
        if primary.type_id != type_id {
            self.fail(id, &path, "loader produced an unexpected asset type");
            return false;
        }
        let SyncDecodedAsset {
            value,
            dependencies,
            ..
        } = primary;

        // Everything this asset must keep alive: its sub-assets and its wired
        // dependencies (and, transitively, their closures via their own
        // retained entries).
        let mut retained: Vec<UntypedHandle> = Vec::new();

        // Resolve all dependencies first, but do not mutate graph edges one by
        // one. Reloads may remove dependencies, so the edge set is committed
        // as one replacement after every dependency has been resolved.
        let mut dependency_handles: Vec<UntypedHandle> = Vec::new();
        let mut dependency_ids: Vec<UntypedAssetId> = Vec::new();
        for dep in dependencies {
            let Some(dep_handle) = self.load_path(dep.path.clone(), dep.expected_type) else {
                self.fail(
                    id,
                    &path,
                    alloc::format!("dependency could not be resolved: {}", dep.path),
                );
                return false;
            };
            if self.stores.load_state(dep_handle.id()).is_failed() {
                self.fail(
                    id,
                    &path,
                    alloc::format!("dependency failed to load: {}", dep.path),
                );
                return false;
            }
            dependency_ids.push(dep_handle.id());
            dependency_handles.push(dep_handle);
        }
        // Stage every labeled value and its dependency set before changing the
        // real graph or replacing any existing labeled payload. In
        // particular, a type change at `path#label` must reject the complete
        // parent revision instead of silently retaining the old typed handle.
        let mut staged_labels = Vec::with_capacity(labeled.len());
        let mut label_paths = BTreeSet::new();
        for sub in labeled {
            let sub_path = path.clone().with_label(sub.label.clone());
            if !label_paths.insert(sub_path.clone()) {
                self.rollback_staged_labels(provisional_labels);
                self.fail(id, &path, "loader emitted a duplicate labeled asset");
                return false;
            }
            let handle = if let Some(existing) = self
                .interned
                .get(&sub_path)
                .and_then(UntypedWeakHandle::upgrade)
            {
                if existing.id().type_id() != sub.type_id {
                    self.rollback_staged_labels(provisional_labels);
                    self.fail(
                        id,
                        &path,
                        alloc::format!("labeled asset type changed at {} during reload", sub_path),
                    );
                    return false;
                }
                existing
            } else {
                self.stores.register_erased(sub.type_id, sub.make_store);
                let Some(handle) = self.stores.reserve_by_type(sub.type_id) else {
                    self.rollback_staged_labels(provisional_labels);
                    self.fail(id, &path, "labeled asset arena unavailable");
                    return false;
                };
                self.retained.entry(handle.id()).or_default();
                self.owner_weaks.insert(handle.id(), handle.downgrade());
                self.interned.insert(sub_path.clone(), handle.downgrade());
                self.catalog.insert(
                    StableGuid::from_path(&sub_path.to_string()),
                    sub_path.clone(),
                );
                provisional_labels.push((sub_path.clone(), handle.id()));
                handle
            };

            let mut label_dependencies = Vec::new();
            let mut label_dependency_ids = Vec::new();
            for dep in sub.dependencies {
                let Some(dep_handle) = self.load_path(dep.path.clone(), dep.expected_type) else {
                    self.rollback_staged_labels(provisional_labels);
                    self.fail(
                        id,
                        &path,
                        alloc::format!("labeled dependency could not be resolved: {}", dep.path),
                    );
                    return false;
                };
                if self.stores.load_state(dep_handle.id()).is_failed() {
                    self.rollback_staged_labels(provisional_labels);
                    self.fail(
                        id,
                        &path,
                        alloc::format!("labeled dependency failed to load: {}", dep.path),
                    );
                    return false;
                }
                label_dependency_ids.push(dep_handle.id());
                label_dependencies.push(dep_handle);
            }
            staged_labels.push(StagedLabeledAsset {
                path: sub_path,
                id: handle.id(),
                value: sub.value,
                dependencies: label_dependencies,
                handle,
            });
        }

        // Nested dependency loads may have extended the live graph while the
        // values above were being decoded. Clone only now, then apply the
        // complete candidate revision to that latest graph snapshot.
        let mut candidate_graph = self.graph.clone();
        match candidate_graph.replace_dependencies(id, dependency_ids.clone()) {
            Ok(()) => retained.extend(
                dependency_handles
                    .into_iter()
                    .filter(|dependency| dependency.id() != id),
            ),
            Err(DependencyError::Cycle { participants }) if had_ready_value => {
                self.rollback_staged_labels(provisional_labels);
                self.fail(
                    id,
                    &path,
                    alloc::format!(
                        "dependency cycle rejected during reload assembly ({} asset(s))",
                        participants.len()
                    ),
                );
                return false;
            }
            Err(DependencyError::Cycle { .. }) => {
                // Initial loads tolerate a cycle by dropping offending edges;
                // reloads above reject the new revision transactionally.
                for (dependency_id, dependency_handle) in
                    dependency_ids.iter().copied().zip(dependency_handles)
                {
                    if dependency_id != id
                        && candidate_graph
                            .try_add_dependency(id, dependency_id)
                            .is_ok()
                    {
                        retained.push(dependency_handle);
                    }
                }
            }
        }
        for staged in &staged_labels {
            // A labeled output is owned by this source revision. Represent
            // that ownership in the dependency graph so invalidating the
            // source also reaches consumers of the label, and the reload
            // plan orders the source before the label's consumers.
            let label_dependencies = staged
                .dependencies
                .iter()
                .map(UntypedHandle::id)
                .chain(core::iter::once(id));
            if let Err(DependencyError::Cycle { participants }) =
                candidate_graph.replace_dependencies(staged.id, label_dependencies)
            {
                self.rollback_staged_labels(provisional_labels);
                self.fail(
                    id,
                    &path,
                    alloc::format!(
                        "labeled asset dependency cycle rejected ({} asset(s))",
                        participants.len()
                    ),
                );
                return false;
            }
        }

        // Validate concrete Any types and live slots for the entire revision
        // before publishing any graph edge or payload. Metadata type IDs alone
        // are not a sufficient erased-storage publication precondition.
        let validation = self.validate_staged_fulfill(id, value).and_then(|()| {
            staged_labels
                .iter()
                .try_for_each(|staged| self.validate_staged_fulfill(staged.id, staged.value))
        });
        if let Err(reason) = validation {
            self.rollback_staged_labels(provisional_labels);
            self.fail(id, &path, reason);
            return false;
        }

        // All graph changes and payloads are valid. Nothing can invalidate
        // these slots between preflight and publication under this mutex.
        self.graph = candidate_graph;
        for staged in staged_labels {
            if self.fulfill_staged(staged.id, staged.value).is_err() {
                self.fail(
                    staged.id,
                    &staged.path,
                    "staged labeled asset type mismatch",
                );
                self.fail(id, &path, "staged labeled asset could not be committed");
                return false;
            }
            let _ = self.graph.set_self_state(staged.id, LoadState::Loaded);
            // Label dependencies are hoisted to their source's closure. A
            // dependency on that source must not become a source self-ref.
            retained.extend(
                staged
                    .dependencies
                    .into_iter()
                    .filter(|dependency| dependency.id() != id && dependency.id() != staged.id),
            );
            // Keep the label alive through its source until a real label
            // consumer takes ownership via `promote_label_ownership`. This is
            // required because the intern table is intentionally weak.
            if self.promoted_labels.get(&staged.id) != Some(&id) {
                retained.push(staged.handle);
            }
        }

        match self.fulfill_staged(id, value) {
            Ok(_) => {
                let _ = self.graph.set_self_state(id, LoadState::Loaded);
                // Replace (not merge): on reload this drops the previous
                // closure's strong references deterministically.
                self.retained.insert(id, retained);
                self.retire_removed_labels(&path, &previous_labels, &label_paths);
                true
            }
            Err(err) => {
                self.fail(id, &path, err.to_string());
                false
            }
        }
    }

    /// Discards labels created while assembling a source revision that never
    /// reached the graph/storage commit point.  A failed revision must not
    /// publish ghost paths through either the weak interning table or the soft
    /// reference catalog.  The failed slots remain observable through any
    /// temporary handles until the normal release collector reclaims them.
    fn rollback_staged_labels(&mut self, labels: &[(AssetPath, UntypedAssetId)]) {
        for (path, id) in labels {
            let same_id = self
                .interned
                .get(path)
                // Candidate-local handles may already have been released on
                // rejection. A dead intern entry cannot name a live replacement
                // and must disappear along with the candidate's catalog entry.
                .is_some_and(|weak| weak.upgrade().is_none_or(|handle| handle.id() == *id));
            if same_id {
                self.interned.remove(path);
            }
            let guid = StableGuid::from_path(&path.to_string());
            if self.catalog.get(&guid) == Some(path) {
                self.catalog.remove(&guid);
            }
            let error = self.errors.record(AssetError::new(
                path.path(),
                "labeled asset staging rolled back",
            ));
            let _ = self.fail_payload(*id, error);
            let _ = self.graph.set_self_state(*id, LoadState::Failed(error));
            self.promoted_labels.remove(id);
        }
    }

    /// Discards source and labeled slots allocated while assembling an async
    /// reload candidate that never reached the graph/storage commit point.
    ///
    /// Unlike [`Self::rollback_staged_labels`], these slots were not part of a
    /// previously published revision. Remove every server-side index and graph
    /// node immediately, then leave the failed arena slots to the normal
    /// reclamation path. This keeps a rejected candidate from leaking a ghost
    /// source or dependency into future loads while preserving the storage
    /// generation semantics for any temporary handles held by diagnostics.
    fn rollback_staged_reload(&mut self, staged: &[(AssetPath, UntypedAssetId)]) {
        for (path, id) in staged {
            let same_id = self
                .interned
                .get(path)
                .is_some_and(|weak| weak.upgrade().is_none_or(|handle| handle.id() == *id));
            if same_id {
                self.interned.remove(path);
            }
            let guid = StableGuid::from_path(&path.to_string());
            if self.catalog.get(&guid) == Some(path) {
                self.catalog.remove(&guid);
            }
            self.retained.entry(*id).or_default().clear();
            self.owner_weaks.remove(id);
            self.promoted_labels.remove(id);
            self.promoted_labels.retain(|_, source| source != id);
            let error = self.errors.record(AssetError::new(
                path.path(),
                "async reload candidate staging rolled back",
            ));
            let _ = self.fail_payload(*id, error);
            self.graph.remove_asset(*id);
        }
    }

    /// Returns the currently interned labeled outputs of `source`, including
    /// their stable slot ids. The weak intern table is the source of truth for
    /// labels that belong to the previous source revision.
    fn labels_for_source(&self, source: &AssetPath) -> Vec<(AssetPath, UntypedAssetId)> {
        self.interned
            .iter()
            .filter(|(candidate, _)| {
                candidate.has_label() && (*candidate).clone().without_label() == *source
            })
            .filter_map(|(candidate, weak)| {
                weak.upgrade()
                    .map(|handle| (candidate.clone(), handle.id()))
            })
            .collect()
    }

    /// Invalidates labels that disappeared from a successfully committed
    /// source revision. Existing external handles keep their identity, but
    /// they must no longer expose the old ready value or remain resolvable via
    /// the soft-reference catalog.
    fn retire_removed_labels(
        &mut self,
        source: &AssetPath,
        previous: &[(AssetPath, UntypedAssetId)],
        current: &BTreeSet<AssetPath>,
    ) {
        let Some(source_handle) = self
            .interned
            .get(source)
            .and_then(UntypedWeakHandle::upgrade)
        else {
            return;
        };
        let source_id = source_handle.id();
        for (label_path, label_id) in previous {
            if current.contains(label_path) {
                continue;
            }
            if let Some(retained) = self.retained.get_mut(&source_id) {
                retained.retain(|handle| handle.id() != *label_id);
            }
            // Release the old ownership closure now, but keep the GC key:
            // external handles must observe Failed until their slot is freed.
            self.retained.entry(*label_id).or_default().clear();
            self.promoted_labels.remove(label_id);
            let guid = StableGuid::from_path(&label_path.to_string());
            if self.catalog.get(&guid) == Some(label_path) {
                self.catalog.remove(&guid);
            }
            self.interned.remove(label_path);
            let error = self.errors.record(AssetError::new(
                label_path.path(),
                "labeled asset was removed from the source revision",
            ));
            let _ = self.fail_payload(*label_id, error);
            let _ = self
                .graph
                .set_self_state(*label_id, LoadState::Failed(error));
        }
    }

    /// Records an [`AssetError`] and transitions `id` to
    /// [`LoadState::Failed`].
    fn fail(&mut self, id: UntypedAssetId, path: &AssetPath, reason: impl Into<String>) {
        let eid = self.errors.record(AssetError::new(path.path(), reason));
        // A failed reload must not destroy the last known-good payload. The
        // graph was marked Loading before reassembly, but the storage slot is
        // still Ready until a successful fulfill replaces it.
        if matches!(self.stores.load_state(id), LoadState::Loaded) {
            let _ = self.graph.set_self_state(id, LoadState::Loaded);
            return;
        }
        self.fail_payload(id, eid);
        let _ = self.graph.set_self_state(id, LoadState::Failed(eid));
    }

    /// Reserves a slot for type `A`, immediately fails it with `reason`, and
    /// returns the typed handle. Used by the public API to surface a load that
    /// could not even begin (null/unknown soft handle, missing arena) as a
    /// first-class [`Failed`](crate::LoadState::Failed) handle rather than a
    /// panic or a silent `None`.
    fn reserve_failed<A: Asset>(&mut self, reason: impl Into<String>) -> Handle<A> {
        self.stores.register::<A>();
        let handle = self.stores.reserve::<A>();
        let id = handle.id();
        self.retained.entry(id).or_default();
        self.owner_weaks.insert(id, handle.downgrade());
        self.graph.add_asset(id);
        let eid = self.errors.record(AssetError::new("<unresolved>", reason));
        self.fail_payload(id, eid);
        let _ = self.graph.set_self_state(id, LoadState::Failed(eid));
        handle
            .typed::<A>()
            .expect("reserved slot carries the requested type")
    }

    /// Prunes dead intern entries and the retained closures of reclaimed
    /// owners. Returns whether any bookkeeping entry was removed (used to drive
    /// the [`AssetServer::collect_releases`] fixpoint).
    fn prune_dead(&mut self) -> bool {
        let dead_paths: Vec<AssetPath> = self
            .interned
            .iter()
            .filter(|(_, weak)| weak.strong_count() == 0)
            .map(|(path, _)| path.clone())
            .collect();
        for path in &dead_paths {
            self.interned.remove(path);
        }

        let dead_owners: Vec<UntypedAssetId> = self
            .retained
            .keys()
            .copied()
            .filter(|id| !self.stores.contains(*id))
            .collect();
        for id in &dead_owners {
            self.retained.remove(id);
            self.owner_weaks.remove(id);
            self.runtime_assets.remove(id);
            self.graph.remove_asset(*id);
        }

        self.promoted_labels
            .retain(|label, source| self.stores.contains(*label) && self.stores.contains(*source));

        !dead_paths.is_empty() || !dead_owners.is_empty()
    }

    /// One fixpoint pass. The public coordinator releases its guard and drains
    /// ready payloads before running the next pass, so user Drop never executes
    /// while this mutex is held.
    fn collect_releases_pass(&mut self, advance: bool) -> (usize, bool) {
        let collected_cycle = cycle_collector::collect_promoted_cycles(
            &mut self.retained,
            &self.promoted_labels,
            &self.owner_weaks,
            &self.stores,
        );
        let reclaimed = if advance {
            self.stores
                .collect_releases_deferred(&mut self.retired_payloads)
        } else {
            self.stores
                .collect_releases_without_advancing_deferred(&mut self.retired_payloads)
        };
        let pruned = self.prune_dead();
        (reclaimed, pruned || collected_cycle)
    }
}
