//! Terrain write-back and region rebuild as one frame stage.
//!
//! The engine already knows how to turn a stroke into a committed edit
//! (`HeightfieldEditStore::prepare`/`apply`) and how to turn that edit's
//! invalidation into rebuilt bricks, seams, collision tiles and nav tiles
//! (`region_rebuild::rebuild_regions`). What it did not have was a place where
//! the two happen in one frame, in that order, under the frame's budget.
//!
//! This module is that place. It owns the pipeline — *prepare the frame's
//! erosion, plan the rebuild, charge the budget, apply the edit, install the
//! republished tiles, rebuild the regions, report* — and nothing else:
//!
//! - the erosion mapping itself is a host concern. A simulation's carve delta is
//!   turned into a `HeightEditPlan` by the host, through
//!   [`WorldFrameErosionSource`]; this crate does not re-derive a mapping that
//!   already exists (`pkg/prism_world_runtime/src/carve_bridge.rs`), it only
//!   requires the mapping to be a *pure preparation* so a budget refusal can
//!   happen before the first change;
//! - the rebuild itself is `rebuild_regions`, called once, with the invalidation
//!   the commit published. No stage of the rebuild is re-implemented here.
//!
//! ## Why the stage is split in three
//!
//! [`WorldFrameRegionRebuild`] has `prepare`, `prepared_work` and `commit`
//! instead of one `run`, because the frame's budget must be checked *before* the
//! first mutation. `prepare` derives the whole write-back and the whole rebuild
//! plan without touching the world; `prepared_work` reports the plan's own work
//! sum; the driver charges it; only then does `commit` apply anything. A refused
//! frame therefore leaves the store, the region state and both fingerprints
//! byte-identical.
//!
//! ## Resumption
//!
//! A rebuild that fails after the edit was applied leaves the world in a state
//! the next frame must repair: the store holds the new heights, and the bricks,
//! seams, collision and nav of the touched regions are at best partially
//! rebuilt. The stage keeps that invalidation as [`Self::pending`] and retries it
//! on the next frame *before* mapping new erosion, so the rebuild catches up
//! instead of compounding. This is the same handover `RegionRebuildError::
//! is_resumable` describes, extended to the budget case, which is refused before
//! any stage ran but after the edit was applied — the invalidation is still
//! owed, so it is still kept.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use prism_world_terrain::{
    rebuild_regions, HeightEditError, HeightEditInvalidation, HeightEditPlan, HeightfieldEditStore,
    RebuildLimits, RebuildPlan, RegionRebuildError, RegionRebuildReport, RegionRebuildState,
    StageError,
};

use crate::traits::{
    RegionRebuildReceipt, WorldFramePublished, WorldFrameRegionRebuild, WorldFrameRegionStage,
    WorldFrameStageError,
};

/// The host's erosion mapping: this frame's simulation output as a terrain edit.
///
/// An implementation turns whatever the simulation produced — a carve delta, a
/// brush stroke, a scripted edit — into a [`HeightEditPlan`] against the frame's
/// store. It must be pure with respect to the store: it may read it and call
/// [`HeightfieldEditStore::prepare`], and it must not apply anything. The frame
/// applies, installs and rebuilds only after the budget admitted the plan.
pub trait WorldFrameErosionSource {
    /// Failure surface of the mapping.
    type Error: WorldFrameStageError;

    /// Derives this frame's write-back, or `None` when there is nothing to write.
    ///
    /// # Errors
    ///
    /// Returns the host's own error; the frame reports it at
    /// [`crate::WorldFrameStage::Region`] with the mapping's own code.
    fn prepare_erosion(
        &mut self,
        store: &HeightfieldEditStore,
        frame: u64,
    ) -> Result<Option<ErosionWriteback>, Self::Error>;
}

/// One frame's erosion, already planned against the store.
///
/// The plan is the store's own [`HeightEditPlan`], not a description of one: the
/// frame applies exactly what the mapping prepared, so the work the mapping
/// declares and the work the store charges are the same number.
#[derive(Clone, Debug)]
pub struct ErosionWriteback {
    edit: HeightEditPlan,
    mapping_work: u64,
    samples: u32,
    skipped: u32,
}

impl ErosionWriteback {
    /// Wraps a planned edit with the mapping's own accounting.
    ///
    /// `mapping_work` is what the host spent turning simulation output into this
    /// plan (and is charged, not guessed); `samples` is how many samples the plan
    /// writes; `skipped` is how many samples the mapping dropped, for example
    /// because they fell outside the loaded tiles.
    pub const fn new(edit: HeightEditPlan, mapping_work: u64, samples: u32, skipped: u32) -> Self {
        Self {
            edit,
            mapping_work,
            samples,
            skipped,
        }
    }

    /// The planned edit.
    pub const fn edit(&self) -> &HeightEditPlan {
        &self.edit
    }

    /// Work units the mapping itself spent.
    pub const fn mapping_work(&self) -> u64 {
        self.mapping_work
    }

    /// Samples the plan writes.
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// Samples the mapping dropped.
    pub const fn skipped(&self) -> u32 {
        self.skipped
    }
}

/// One frame's prepared write-back: an edit to apply, or rebuild work still owed.
///
/// Obtained from [`WorldFrameRegionRebuild::prepare`] and consumed by
/// [`WorldFrameRegionRebuild::commit`]; the driver only carries it between the
/// two so the budget can be charged in between. It is deliberately opaque: the
/// frame must not run any part of it out of order.
#[derive(Debug)]
pub struct PreparedWriteback {
    frame: u64,
    work_units: u64,
    plan: RebuildPlan,
    kind: PreparedKind,
}

#[derive(Debug)]
enum PreparedKind {
    /// Apply this edit, then rebuild what it invalidated.
    Edit(Box<ErosionWriteback>),
    /// Rebuild an invalidation a previous frame could not finish.
    Retry(HeightEditInvalidation),
}

impl PreparedWriteback {
    /// Frame the plan belongs to.
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Work units the plan declares.
    ///
    /// Sum of the numbers the parts report for themselves — the mapping's own
    /// work, the edit plan's charged work, and the rebuild plan's work — never a
    /// constant and never an estimate.
    pub const fn work_units(&self) -> u64 {
        self.work_units
    }

    /// Whether this frame applies a new edit, rather than retrying an old one.
    pub const fn applies_edit(&self) -> bool {
        matches!(self.kind, PreparedKind::Edit(_))
    }

    /// The rebuild plan this frame admitted, as the state derived it.
    ///
    /// The plan is the dry run behind [`PreparedWriteback::work_units`], kept so
    /// a host or a test can compare the declared cost with the rebuild report
    /// instead of trusting the number.
    pub const fn plan(&self) -> &RebuildPlan {
        &self.plan
    }
}

/// Why the terrain write-back stage failed.
///
/// The variants separate where the frame stopped, because that decides what
/// survives: a `Source` or `Edit` failure happens before or at the edit and is
/// atomic (the store either took the edit or did not), while an `Install` or
/// `Rebuild` failure happens *after* geometry was published — and says so through
/// [`WorldFrameStageError::published`], so the frame can report a rollback that
/// admits it.
#[derive(Debug)]
pub enum RegionStageError {
    /// The host's erosion mapping failed. Nothing was written.
    Source(&'static str),
    /// The store refused the planned edit atomically. Nothing was written.
    Edit(HeightEditError),
    /// A republished tile could not be installed into the rebuild state.
    ///
    /// The edit is already committed and its tiles are already published, so this
    /// failure is never reported as "nothing published".
    Install {
        /// Tile payloads the edit published before this failure.
        published_tiles: u32,
        /// Why the tile was refused.
        error: StageError,
    },
    /// The rebuild failed part way. The edit is committed.
    Rebuild {
        /// Tile payloads the edit published before the rebuild failed.
        published_tiles: u32,
        /// Why the rebuild stopped, and which stages may still be owed.
        error: RegionRebuildError,
    },
}

impl RegionStageError {
    /// Stable, machine-readable failure code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Source(_) => "source",
            Self::Edit(_) => "edit",
            Self::Install { .. } => "install",
            Self::Rebuild { .. } => "rebuild",
        }
    }

    /// Whether the stage still owes work that the next frame can finish.
    ///
    /// A rebuild failure always leaves work owed — the edit is committed either
    /// way, so the invalidation must still be rebuilt. A budget refusal inside
    /// the rebuild is refused before any rebuild stage ran but after the edit was
    /// applied, which is exactly the same debt; that is why this is
    /// [`RegionRebuildError::is_resumable`] *or* [`RegionRebuildError::is_budget`].
    pub fn is_resumable(&self) -> bool {
        match self {
            Self::Rebuild { error, .. } => error.is_resumable() || error.is_budget(),
            Self::Source(_) | Self::Edit(_) | Self::Install { .. } => false,
        }
    }
}

impl fmt::Display for RegionStageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(code) => write!(formatter, "erosion mapping failed: {code}"),
            Self::Edit(error) => write!(formatter, "terrain edit refused: {error}"),
            Self::Install {
                published_tiles,
                error,
            } => write!(
                formatter,
                "tile install failed after {published_tiles} published tiles: {error}"
            ),
            Self::Rebuild {
                published_tiles,
                error,
            } => write!(
                formatter,
                "region rebuild failed after {published_tiles} published tiles: {error}"
            ),
        }
    }
}

impl core::error::Error for RegionStageError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Edit(error) => Some(error),
            Self::Install { error, .. } => Some(error),
            Self::Rebuild { error, .. } => Some(error),
            Self::Source(_) => None,
        }
    }
}

impl WorldFrameStageError for RegionStageError {
    fn code(&self) -> &'static str {
        self.code()
    }

    fn published(&self) -> Option<WorldFramePublished> {
        match self {
            Self::Source(_) | Self::Edit(_) => None,
            Self::Install {
                published_tiles, ..
            }
            | Self::Rebuild {
                published_tiles, ..
            } => Some(WorldFramePublished {
                cells: *published_tiles,
                trees: 0,
            }),
        }
    }
}

/// The terrain write-back stage: an edit store, a rebuild state and a mapping.
///
/// The store and the state must describe the same lattice — the store owns the
/// heights and the state owns the derived geometry — and the caller installs the
/// baseline tiles into the state before the first frame, exactly as a host does
/// outside the frame loop.
pub struct WorldFrameTerrainWriteback<S> {
    store: HeightfieldEditStore,
    state: RegionRebuildState,
    limits: RebuildLimits,
    source: S,
    pending: Option<HeightEditInvalidation>,
}

impl<S> WorldFrameTerrainWriteback<S> {
    /// Builds the stage over a store, a matching rebuild state and a mapping.
    ///
    /// The rebuild runs under [`RebuildLimits::default`], which is
    /// [`RebuildLimits::roomy`]; size it with
    /// [`WorldFrameTerrainWriteback::with_rebuild_limits`] to make the rebuild's
    /// own admission check fail closed.
    pub const fn new(store: HeightfieldEditStore, state: RegionRebuildState, source: S) -> Self {
        Self {
            store,
            state,
            limits: RebuildLimits::roomy(),
            source,
            pending: None,
        }
    }

    /// Sets the rebuild admission limits.
    #[must_use]
    pub const fn with_rebuild_limits(mut self, limits: RebuildLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Replaces the rebuild admission limits of a stage that already exists.
    ///
    /// This is the repair a host performs after a frame failed on a rebuild budget
    /// ([`RegionRebuildError::is_budget`]): the frame kept the invalidation, so
    /// raising the limits and advancing once resumes exactly that work.
    pub fn set_rebuild_limits(&mut self, limits: RebuildLimits) {
        self.limits = limits;
    }

    /// The edit store.
    pub const fn store(&self) -> &HeightfieldEditStore {
        &self.store
    }

    /// The edit store, for repair.
    pub const fn store_mut(&mut self) -> &mut HeightfieldEditStore {
        &mut self.store
    }

    /// The rebuild state.
    pub const fn state(&self) -> &RegionRebuildState {
        &self.state
    }

    /// The rebuild state, for repair.
    pub const fn state_mut(&mut self) -> &mut RegionRebuildState {
        &mut self.state
    }

    /// The erosion mapping.
    pub const fn source(&self) -> &S {
        &self.source
    }

    /// The erosion mapping, for repair.
    pub const fn source_mut(&mut self) -> &mut S {
        &mut self.source
    }

    /// The rebuild limits in force.
    pub const fn rebuild_limits(&self) -> RebuildLimits {
        self.limits
    }

    /// The invalidation a failed frame still owes, if any.
    ///
    /// A host that disables the stage mid-flight can finish this by hand; a host
    /// that keeps running does not need to, because the next frame retries it
    /// before mapping anything new.
    pub const fn pending(&self) -> Option<&HeightEditInvalidation> {
        self.pending.as_ref()
    }

    /// Fingerprint of the geometry the stage currently holds.
    pub fn geometry_fingerprint(&self) -> u64 {
        self.state.geometry_fingerprint()
    }
}

impl<S: WorldFrameErosionSource> WorldFrameRegionRebuild for WorldFrameTerrainWriteback<S> {
    type Error = RegionStageError;
    type Prepared = PreparedWriteback;

    fn prepare(&mut self, frame: u64) -> Result<Option<Self::Prepared>, Self::Error> {
        // An owed rebuild is taken first. Mapping this frame's erosion on top of
        // it would rebuild regions whose geometry still lags the store, and the
        // older invalidation would be lost with it.
        if let Some(invalidation) = &self.pending {
            let plan = self.state.plan(invalidation);
            let work_units = plan.work_units() as u64;
            return Ok(Some(PreparedWriteback {
                frame,
                work_units,
                plan,
                kind: PreparedKind::Retry(invalidation.clone()),
            }));
        }
        let outcome = self
            .source
            .prepare_erosion(&self.store, frame)
            .map_err(|error| RegionStageError::Source(WorldFrameStageError::code(&error)))?;
        let Some(writeback) = outcome else {
            return Ok(None);
        };
        let plan = self.state.plan(writeback.edit().invalidation());
        let work_units = writeback
            .mapping_work()
            .saturating_add(writeback.edit().stats().work_units as u64)
            .saturating_add(plan.work_units() as u64);
        Ok(Some(PreparedWriteback {
            frame,
            work_units,
            plan,
            kind: PreparedKind::Edit(Box::new(writeback)),
        }))
    }

    fn prepared_work(&self, prepared: &Self::Prepared) -> u64 {
        prepared.work_units()
    }

    fn commit(&mut self, prepared: Self::Prepared) -> Result<RegionRebuildReceipt, Self::Error> {
        let frame = prepared.frame;
        match prepared.kind {
            PreparedKind::Edit(writeback) => self.commit_edit(frame, *writeback),
            PreparedKind::Retry(invalidation) => self.commit_retry(frame, invalidation),
        }
    }
}

impl<S> WorldFrameTerrainWriteback<S> {
    /// Applies a planned edit and rebuilds what it invalidated.
    fn commit_edit(
        &mut self,
        frame: u64,
        writeback: ErosionWriteback,
    ) -> Result<RegionRebuildReceipt, RegionStageError> {
        let mapping_work = writeback.mapping_work();
        let samples = writeback.samples();
        let edit_work = writeback.edit().stats().work_units as u64;
        let invalidation = writeback.edit().invalidation().clone();
        let commit = self
            .store
            .apply(writeback.edit)
            .map_err(RegionStageError::Edit)?;
        // The owner-publishes-first contract: the state rebuilds from the tiles
        // the commit published, so they are installed before the rebuild plans.
        let published_tiles = u32::try_from(commit.snapshots().len()).unwrap_or(u32::MAX);
        for tile in commit.snapshots() {
            self.state.install_tile(Arc::clone(tile)).map_err(|error| {
                RegionStageError::Install {
                    published_tiles,
                    error,
                }
            })?;
        }
        let outcome = rebuild_regions(&mut self.state, &invalidation, self.limits);
        let report = match outcome {
            Ok(report) => report,
            Err(error) => {
                let error = RegionStageError::Rebuild {
                    published_tiles,
                    error,
                };
                if error.is_resumable() {
                    self.pending = Some(invalidation);
                }
                return Err(error);
            }
        };
        Ok(Self::receipt(
            frame,
            &report,
            mapping_work,
            edit_work,
            published_tiles,
            samples,
            self.pending.is_some(),
        ))
    }

    /// Rebuilds an invalidation a previous frame still owed.
    fn commit_retry(
        &mut self,
        frame: u64,
        invalidation: HeightEditInvalidation,
    ) -> Result<RegionRebuildReceipt, RegionStageError> {
        let outcome = rebuild_regions(&mut self.state, &invalidation, self.limits);
        let report = match outcome {
            Ok(report) => report,
            Err(error) => {
                // Not resumable means the state itself cannot describe the work
                // any more; retrying it would rebuild against a lie.
                self.pending = Some(invalidation);
                return Err(RegionStageError::Rebuild {
                    published_tiles: 0,
                    error,
                });
            }
        };
        // The debt is settled: nothing is owed until the next failing edit.
        self.pending = None;
        Ok(Self::receipt(frame, &report, 0, 0, 0, 0, false))
    }

    /// Builds the frame receipt from the rebuild's own report.
    ///
    /// Every number comes out of a report the parts returned: `mapping_work` from
    /// the mapping, `edit_work` from the edit plan the store charged, and the
    /// rest from [`RegionRebuildReport`]. The stage invents no work unit.
    fn receipt(
        frame: u64,
        report: &RegionRebuildReport,
        mapping_work: u64,
        edit_work: u64,
        published_tiles: u32,
        published_samples: u32,
        resumable: bool,
    ) -> RegionRebuildReceipt {
        let work_units = mapping_work
            .saturating_add(edit_work)
            .saturating_add(report.work_units() as u64);
        let stages: Vec<WorldFrameRegionStage> = report
            .stages()
            .iter()
            .map(|outcome| WorldFrameRegionStage {
                stage: outcome.stage().label(),
                rebuilt: u32::try_from(outcome.rebuilt()).unwrap_or(u32::MAX),
                skipped: u32::try_from(outcome.skipped()).unwrap_or(u32::MAX),
                deferred: u32::try_from(outcome.deferred()).unwrap_or(u32::MAX),
            })
            .collect();
        RegionRebuildReceipt {
            frame,
            work_units,
            published_tiles,
            published_samples,
            stages,
            rebuilt: u32::try_from(report.total_rebuilt()).unwrap_or(u32::MAX),
            skipped: u32::try_from(report.total_skipped()).unwrap_or(u32::MAX),
            deferred: u32::try_from(report.total_deferred()).unwrap_or(u32::MAX),
            fingerprint: report.fingerprint(),
            geometry_fingerprint: report.geometry_fingerprint(),
            complete: report.is_complete(),
            resumable,
        }
    }
}
