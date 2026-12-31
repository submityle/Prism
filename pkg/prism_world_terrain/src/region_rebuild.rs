//! Region rebuild orchestration: the consumer every invalidation list waited for.
//!
//! A committed heightfield edit publishes five invalidation lists through
//! [`HeightEditInvalidation`]: the tiles whose quantized payload was republished,
//! the bricks to re-extract from the display mesh, the seams whose shared samples
//! moved, the collision tiles and the nav tiles. Those lists name *owners*, not
//! work: the store deliberately does not rebuild the mesh, the collision mesh or
//! the nav grid, because each of those lives at a different edge of the engine.
//!
//! The cost of that split is a silent inconsistency whenever one owner forgets a
//! list item: the geometry changes, the collision does not, and nothing complains.
//! This module is the missing owner. It consumes the lists and drives the shipped
//! builders in a fixed order, without reimplementing any of them:
//!
//! | stage | shipped API it drives | why it is in the pipeline |
//! |-------|-----------------------|---------------------------|
//! | [`RebuildStage::Tiles`] | [`HeightfieldMesh::build`] | the tile payload is the vertex source every later stage reads |
//! | [`RebuildStage::Bricks`] | [`HeightEditBrickLayout::plan`] + its read windows | a brick is the unit at which the mesh owner publishes vertices |
//! | [`RebuildStage::Seams`] | [`weld_face_seam`] | crossing a cube edge needs the two sides' rows identified |
//! | [`RebuildStage::Collision`] | [`export_collision`] | the collision mesh is a function of the display mesh |
//! | [`RebuildStage::Nav`] | [`build_nav_grid`] | navigation is a function of the collision representation |
//!
//! # The order is a contract
//!
//! [`REGION_REBUILD_STAGES`] is not a scheduling preference; each edge in it is a
//! real data dependency, and the state records the generations that prove it:
//!
//! * **bricks after tiles**: a brick's payload is read out of the tile's display
//!   mesh, so the mesh has to exist at the tile's current revision first.
//! * **seams after bricks**: the seam row a weld consumes is extruded from the
//!   vertices the tile published, and the brick closure is that publication.
//!   Welding before the closure is republished would weld the *pre-edit* vertices
//!   and produce a seam that looks fine while disagreeing with the mesh. This is
//!   the failure the stage's generation guard makes impossible: a tile whose
//!   bricks are still owed an update is refused with [`StageError::StaleBricks`].
//! * **collision after tiles and bricks**: the export reads the display mesh and
//!   the region surface is only meaningful once the tile is published.
//! * **nav after collision**: the nav grid's [`NavSource`] carries the collision
//!   fingerprint, so navigation can only describe collision that already exists.
//!
//! Calling a stage out of order is refused rather than silently degraded, and the
//! refusal names the stage and the precondition that was not met.
//!
//! # Incrementality
//!
//! Every stage is keyed on the generation of the data it describes (a tile's
//! snapshot revision, a brick's publication revision, a seam row's epoch, the
//! collision fingerprint). A second run of the same invalidation therefore finds
//! nothing pending and performs no work: [`RegionRebuildReport::is_empty`] is
//! true, every stage reports `rebuilt == 0`, and the geometry fingerprint is
//! unchanged. An empty invalidation is the same statement one step earlier - the
//! plan has no pending item in any stage, and even an all-zero [`RebuildLimits`]
//! admits it.
//!
//! # Failure semantics
//!
//! Budgets are checked against the pending plan *before* the first mutation, so a
//! refusal leaves the state and every cached layer bit-for-bit unchanged.
//!
//! A stage that fails after earlier stages committed does **not** roll back. A
//! heightfield edit cannot be un-applied by rebuilding an older mesh, so pretending
//! otherwise would hide the real state. Instead [`RegionRebuildError::Stage`]
//! carries the partition the caller needs: `completed` holds the stages that
//! finished, `not_executed` the stages that never ran, and the state keeps every
//! layer the completed stages wrote. Re-running the same invalidation with a fixed
//! budget or a supplied seam row resumes: the completed stages find nothing
//! pending and the failed stage retries from exactly where it stopped.
//!
//! # Boundaries
//!
//! Two things are deliberately not rebuilt here. A seam row spans a whole cube
//! edge and is placed by the world layer (planet placement knows the frame); this
//! module consumes the rows the caller installs with
//! [`RegionRebuildState::install_seam_row`] and welds the pairs the invalidation
//! names. The collision morph bands are a parent-LOD decision from
//! `terrain_collision_lod`, and the invalidation names no band, so the collision
//! stage exports the band-free heightfield patch.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::convert::Infallible;
use core::fmt;

use crate::bake::{BakeError, BakeLimits, HeightfieldMesh, HeightfieldTile};
use crate::face_seam::{
    weld_face_seam, FaceEdge, FaceSeamError, FaceSeamLimits, FaceSeamRow, FaceSeamWeld,
};
use crate::heightfield_edit::{
    HeightEditBrickId, HeightEditBrickLayout, HeightEditError, HeightEditInvalidation,
    HeightEditLattice, HeightEditSampleWindow, HeightEditSeamRef, HEIGHT_EDIT_BRICK_SAMPLES,
};
use crate::nav::{
    build_nav_grid, nav_build_bytes, nav_build_work, NavBuildLimits, NavError, NavGrid, NavLattice,
    NavSource, NAV_MAX_SLOPE_Q10,
};
use crate::terrain_collision::{
    export_collision, CollisionExportLimits, CollisionFormat, TerrainCollision,
    TerrainCollisionError,
};
use crate::terrain_collision_switch::CollisionRepresentationKind;
use crate::terrain_representation_transition::{RegionSurface, RepresentationTransitionError};
use crate::tile::{TileEdge, TileKey};

/// Version of the rebuild orchestration contract.
pub const REGION_REBUILD_VERSION: u32 = 1;

/// The stage order, which is part of the contract rather than a preference.
///
/// See the module documentation for the data dependency behind every edge.
pub const REGION_REBUILD_STAGES: [RebuildStage; 5] = [
    RebuildStage::Tiles,
    RebuildStage::Bricks,
    RebuildStage::Seams,
    RebuildStage::Collision,
    RebuildStage::Nav,
];

/// Work units one tile mesh rebuild charges per mesh sample.
pub const TILE_REBUILD_WORK_PER_SAMPLE: usize = 1;
/// Work units one brick re-extraction charges per read-window sample.
pub const BRICK_REBUILD_WORK_PER_SAMPLE: usize = 2;
/// Work units one seam weld charges per row sample.
pub const SEAM_WELD_WORK_PER_SAMPLE: usize = 2;
/// Work units one collision export charges per mesh sample.
pub const COLLISION_BUILD_WORK_PER_SAMPLE: usize = 1;
/// Work units one nav build charges per lattice sample.
pub const NAV_REBUILD_WORK_PER_SAMPLE: usize = 1;

/// Largest accepted lattice level, kept in step with the tile contract.
const MAX_REBUILD_LEVEL: u8 = 30;

/// The edge whose boundary row a rebuilt region surface publishes.
///
/// The collision stitcher only reads a boundary row for a seam it was handed; the
/// invalidation names no collision seams, so the choice is a publication detail and
/// never reaches the export.
const REGION_SURFACE_EDGE: TileEdge = TileEdge::North;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const fn fold_u64(mut hash: u64, value: u64) -> u64 {
    let mut shift = 0;
    while shift < 64 {
        hash ^= (value >> shift) & 0xff;
        hash = hash.wrapping_mul(FNV_PRIME);
        shift += 8;
    }
    hash
}

fn fold_vertex(mut hash: u64, vertex: [f32; 3]) -> u64 {
    hash = fold_u64(hash, u64::from(vertex[0].to_bits()));
    hash = fold_u64(hash, u64::from(vertex[1].to_bits()));
    fold_u64(hash, u64::from(vertex[2].to_bits()))
}

fn fold_tile(mut hash: u64, tile: TileKey) -> u64 {
    hash = fold_u64(hash, u64::from(tile.face().index()));
    hash = fold_u64(hash, u64::from(tile.level()));
    hash = fold_u64(hash, u64::from(tile.x()));
    fold_u64(hash, u64::from(tile.y()))
}

/// The key a [`FaceEdge`] is cached under.
const fn edge_key(edge: FaceEdge) -> (u8, u8) {
    let index = match edge.edge() {
        TileEdge::West => 0,
        TileEdge::East => 1,
        TileEdge::South => 2,
        TileEdge::North => 3,
    };
    (edge.face().index(), index)
}

/// One stage of the rebuild pipeline.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RebuildStage {
    /// Republish a tile's display mesh from its new snapshot.
    Tiles,
    /// Re-extract the brick payloads a tile's mesh published.
    Bricks,
    /// Weld the seam rows whose shared samples moved.
    Seams,
    /// Rebuild the collision mesh from the display mesh.
    Collision,
    /// Rebuild the nav grid from the collision representation.
    Nav,
}

impl RebuildStage {
    /// The stable label used in reports and error messages.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tiles => "tiles",
            Self::Bricks => "bricks",
            Self::Seams => "seams",
            Self::Collision => "collision",
            Self::Nav => "nav",
        }
    }

    /// Index in [`REGION_REBUILD_STAGES`].
    pub const fn index(self) -> usize {
        match self {
            Self::Tiles => 0,
            Self::Bricks => 1,
            Self::Seams => 2,
            Self::Collision => 3,
            Self::Nav => 4,
        }
    }

    /// The stages this one reads data from, in order.
    ///
    /// This is the machine-readable form of the contract the module documents; the
    /// state's generation guards are what enforce it at run time.
    pub const fn dependencies(self) -> &'static [Self] {
        match self {
            Self::Tiles => &[],
            Self::Bricks => &[Self::Tiles],
            Self::Seams => &[Self::Tiles, Self::Bricks],
            Self::Collision => &[Self::Tiles, Self::Bricks],
            Self::Nav => &[Self::Collision],
        }
    }
}

impl fmt::Display for RebuildStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// One budgeted dimension of a rebuild.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RebuildDimension {
    /// Tiles to rebake.
    Tiles,
    /// Bricks to re-extract.
    Bricks,
    /// Seams to weld.
    Seams,
    /// Collision tiles to rebuild.
    Collision,
    /// Nav tiles to rebuild.
    Nav,
    /// Total work units.
    Work,
}

impl RebuildDimension {
    /// The stable label used in error messages.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tiles => "tiles",
            Self::Bricks => "bricks",
            Self::Seams => "seams",
            Self::Collision => "collision",
            Self::Nav => "nav",
            Self::Work => "work",
        }
    }
}

impl fmt::Display for RebuildDimension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// The six budgets a rebuild is admitted against.
///
/// Each count is compared against the *pending* item count of its stage, not
/// against the length of the invalidation list: a list item the state already
/// reflects costs nothing and must not be refused by a tight budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RebuildLimits {
    max_tiles: usize,
    max_bricks: usize,
    max_seams: usize,
    max_collision_tiles: usize,
    max_nav_tiles: usize,
    max_work_units: usize,
}

impl RebuildLimits {
    /// Builds a limit set from its six plain budgets.
    pub const fn new(
        max_tiles: usize,
        max_bricks: usize,
        max_seams: usize,
        max_collision_tiles: usize,
        max_nav_tiles: usize,
        max_work_units: usize,
    ) -> Self {
        Self {
            max_tiles,
            max_bricks,
            max_seams,
            max_collision_tiles,
            max_nav_tiles,
            max_work_units,
        }
    }

    /// Limits that admit any plan this crate can express.
    pub const fn roomy() -> Self {
        Self::new(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
        )
    }

    /// Largest accepted pending tile count.
    pub const fn max_tiles(self) -> usize {
        self.max_tiles
    }

    /// Largest accepted pending brick count.
    pub const fn max_bricks(self) -> usize {
        self.max_bricks
    }

    /// Largest accepted pending seam count.
    pub const fn max_seams(self) -> usize {
        self.max_seams
    }

    /// Largest accepted pending collision tile count.
    pub const fn max_collision_tiles(self) -> usize {
        self.max_collision_tiles
    }

    /// Largest accepted pending nav tile count.
    pub const fn max_nav_tiles(self) -> usize {
        self.max_nav_tiles
    }

    /// Largest accepted work-unit total.
    pub const fn max_work_units(self) -> usize {
        self.max_work_units
    }

    /// Replaces the tile budget.
    pub const fn with_max_tiles(mut self, value: usize) -> Self {
        self.max_tiles = value;
        self
    }

    /// Replaces the brick budget.
    pub const fn with_max_bricks(mut self, value: usize) -> Self {
        self.max_bricks = value;
        self
    }

    /// Replaces the seam budget.
    pub const fn with_max_seams(mut self, value: usize) -> Self {
        self.max_seams = value;
        self
    }

    /// Replaces the collision budget.
    pub const fn with_max_collision_tiles(mut self, value: usize) -> Self {
        self.max_collision_tiles = value;
        self
    }

    /// Replaces the nav budget.
    pub const fn with_max_nav_tiles(mut self, value: usize) -> Self {
        self.max_nav_tiles = value;
        self
    }

    /// Replaces the work budget.
    pub const fn with_max_work_units(mut self, value: usize) -> Self {
        self.max_work_units = value;
        self
    }
}

impl Default for RebuildLimits {
    fn default() -> Self {
        Self::roomy()
    }
}

/// What one stage would do for an invalidation, before anything is mutated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StagePlan {
    stage: RebuildStage,
    requested: usize,
    pending: usize,
    work_units: usize,
}

impl StagePlan {
    /// The stage this entry describes.
    pub const fn stage(self) -> RebuildStage {
        self.stage
    }

    /// Items the invalidation lists for this stage.
    ///
    /// [`StagePlan::pending`] is what the budget admits. For tiles, bricks,
    /// collision and nav a listed item the state already reflects is not pending;
    /// for seams a listed item that still needs an outcome - a weld *or* a recorded
    /// deferral - is, because the stage has to judge it against the brick
    /// publication before it can say which.
    pub const fn requested(self) -> usize {
        self.requested
    }

    /// Items that still need work, which is what the budget admits.
    pub const fn pending(self) -> usize {
        self.pending
    }

    /// Work units the pending items will charge.
    pub const fn work_units(self) -> usize {
        self.work_units
    }
}

/// The full dry-run of an invalidation against a state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RebuildPlan {
    stages: Vec<StagePlan>,
    work_units: usize,
}

impl RebuildPlan {
    /// Per-stage entries in [`REGION_REBUILD_STAGES`] order.
    pub fn stages(&self) -> &[StagePlan] {
        &self.stages
    }

    /// The entry for one stage.
    pub fn stage(&self, stage: RebuildStage) -> Option<&StagePlan> {
        self.stages.get(stage.index())
    }

    /// Pending items of one stage, or zero when the plan lacks the stage.
    pub fn pending(&self, stage: RebuildStage) -> usize {
        self.stage(stage).map_or(0, |entry| entry.pending())
    }

    /// Listed items of one stage, or zero when the plan lacks the stage.
    pub fn requested(&self, stage: RebuildStage) -> usize {
        self.stage(stage).map_or(0, |entry| entry.requested())
    }

    /// Total work units the pending items will charge.
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// Whether no stage has anything pending.
    pub fn is_empty(&self) -> bool {
        self.stages.iter().all(|entry| entry.pending == 0)
    }

    /// A content fingerprint of the plan, for determinism checks.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = fold_u64(FNV_OFFSET, u64::from(REGION_REBUILD_VERSION));
        for entry in &self.stages {
            hash = fold_u64(hash, entry.stage.index() as u64);
            hash = fold_u64(hash, entry.requested as u64);
            hash = fold_u64(hash, entry.pending as u64);
            hash = fold_u64(hash, entry.work_units as u64);
        }
        fold_u64(hash, self.work_units as u64)
    }
}

/// What one stage actually did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageOutcome {
    stage: RebuildStage,
    requested: usize,
    rebuilt: usize,
    skipped: usize,
    deferred: usize,
    work_units: usize,
}

impl StageOutcome {
    const fn new(stage: RebuildStage) -> Self {
        Self {
            stage,
            requested: 0,
            rebuilt: 0,
            skipped: 0,
            deferred: 0,
            work_units: 0,
        }
    }

    /// The stage this outcome describes.
    pub const fn stage(self) -> RebuildStage {
        self.stage
    }

    /// Listed items the stage considered.
    pub const fn requested(self) -> usize {
        self.requested
    }

    /// Actions the stage performed.
    ///
    /// For [`RebuildStage::Bricks`] this counts every brick of the dilated
    /// re-extraction closure, so it can exceed [`StageOutcome::requested`].
    pub const fn rebuilt(self) -> usize {
        self.rebuilt
    }

    /// Listed items that were already current.
    pub const fn skipped(self) -> usize {
        self.skipped
    }

    /// Listed items the stage could not act on yet, always for an explicit reason.
    pub const fn deferred(self) -> usize {
        self.deferred
    }

    /// Work units the stage spent.
    pub const fn work_units(self) -> usize {
        self.work_units
    }

    /// Whether the stage performed no action.
    pub const fn is_noop(self) -> bool {
        self.rebuilt == 0
    }
}

/// Why the seam stage left a listed seam alone.
///
/// Every entry is a counted deferral rather than a silent skip: the report stays
/// honest about work that some other owner still owes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SeamDeferrals {
    interior: usize,
    unloaded: usize,
    stale_rows: usize,
}

impl SeamDeferrals {
    /// Seams inside a cube face, where both sides already share one lattice row.
    pub const fn interior(self) -> usize {
        self.interior
    }

    /// Seams whose neighbour tile or whole-edge row is not resident.
    pub const fn unloaded(self) -> usize {
        self.unloaded
    }

    /// Seams whose rows predate the latest tile rebuild.
    pub const fn stale_rows(self) -> usize {
        self.stale_rows
    }

    /// Total deferred seams.
    pub const fn total(self) -> usize {
        self.interior + self.unloaded + self.stale_rows
    }
}

/// What a full rebuild did, plus the fingerprint of the geometry it produced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionRebuildReport {
    stages: Vec<StageOutcome>,
    deferrals: SeamDeferrals,
    work_units: usize,
    fingerprint: u64,
    geometry: u64,
}

impl RegionRebuildReport {
    /// Per-stage outcomes in [`REGION_REBUILD_STAGES`] order.
    pub fn stages(&self) -> &[StageOutcome] {
        &self.stages
    }

    /// The outcome of one stage.
    pub fn stage(&self, stage: RebuildStage) -> Option<&StageOutcome> {
        self.stages.get(stage.index())
    }

    /// Actions one stage performed, or zero when the report lacks the stage.
    pub fn rebuilt(&self, stage: RebuildStage) -> usize {
        self.stage(stage).map_or(0, |outcome| outcome.rebuilt())
    }

    /// Total actions across every stage.
    pub fn total_rebuilt(&self) -> usize {
        self.stages.iter().map(|outcome| outcome.rebuilt).sum()
    }

    /// Total already-current items across every stage.
    pub fn total_skipped(&self) -> usize {
        self.stages.iter().map(|outcome| outcome.skipped).sum()
    }

    /// Total deferred items across every stage.
    pub fn total_deferred(&self) -> usize {
        self.stages.iter().map(|outcome| outcome.deferred).sum()
    }

    /// Total work units spent.
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// The seam deferral breakdown.
    pub const fn deferrals(&self) -> SeamDeferrals {
        self.deferrals
    }

    /// A fingerprint of the counters, for determinism checks.
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The state's geometry fingerprint after the run.
    pub const fn geometry_fingerprint(&self) -> u64 {
        self.geometry
    }

    /// Whether no stage performed any action.
    pub fn is_empty(&self) -> bool {
        self.total_rebuilt() == 0
    }

    /// Whether the pipeline finished with nothing deferred to another owner.
    pub fn is_complete(&self) -> bool {
        self.deferrals.total() == 0
    }
}

/// One brick's re-extracted payload.
#[derive(Clone, Debug, PartialEq)]
pub struct BrickRebuild {
    tile: TileKey,
    brick: HeightEditBrickId,
    window: HeightEditSampleWindow,
    generation: u64,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    digest: u64,
}

impl BrickRebuild {
    /// The tile this brick belongs to.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The brick's coordinates.
    pub const fn brick(&self) -> HeightEditBrickId {
        self.brick
    }

    /// The read window the payload was taken from.
    pub const fn window(&self) -> HeightEditSampleWindow {
        self.window
    }

    /// The tile revision this payload was extracted at.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Re-extracted positions, row-major over the read window.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Re-extracted normals, row-major over the read window.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// A content fingerprint of the payload.
    pub const fn digest(&self) -> u64 {
        self.digest
    }
}

/// Why a stage could not finish.
#[derive(Clone, Debug)]
pub enum StageError {
    /// The invalidation names a tile the state has no snapshot for.
    MissingTile {
        /// The tile without a snapshot.
        tile: TileKey,
    },
    /// A tile snapshot does not belong to this state's lattice.
    TileSpecMismatch {
        /// The rejected tile.
        tile: TileKey,
        /// Samples per edge the state requires.
        expected: u32,
        /// Samples per edge the snapshot carries.
        found: u32,
    },
    /// The tile's display mesh has not been built at its current revision.
    StaleMesh {
        /// The tile whose mesh is behind.
        tile: TileKey,
        /// Revision the state's mesh was built from, if any.
        mesh: Option<u64>,
        /// Revision the tile now carries.
        snapshot: u64,
    },
    /// A brick names a tile with no current display mesh.
    MissingMesh {
        /// The tile without a mesh.
        tile: TileKey,
    },
    /// The tile's brick closure has not been republished at its current revision.
    StaleBricks {
        /// The tile whose bricks are behind.
        tile: TileKey,
        /// Revision the brick closure was published at, if any.
        bricks: Option<u64>,
        /// Revision the tile now carries.
        snapshot: u64,
    },
    /// A brick id is not part of the state's brick layout.
    UnknownBrick {
        /// The rejected brick.
        brick: HeightEditBrickId,
    },
    /// A seam names a cube edge with no installed row.
    MissingSeamRow {
        /// The edge without a row.
        edge: FaceEdge,
    },
    /// An installed row does not describe the edge it was keyed under.
    SeamRowEdgeMismatch {
        /// The key the row was installed under.
        edge: FaceEdge,
        /// The edge the row itself claims.
        row: FaceEdge,
    },
    /// The weld refused the pair.
    Seam {
        /// The source edge of the refused pair.
        edge: FaceEdge,
        /// The weld's own error.
        error: FaceSeamError,
    },
    /// An installed row predates the latest rebuild of the tiles it joins.
    StaleSeamRow {
        /// The edge whose row is behind.
        edge: FaceEdge,
        /// The epoch the row was installed at.
        row_epoch: u64,
        /// The epoch the latest rebuild of the pair left the state at.
        mesh_epoch: u64,
    },
    /// The bake refused the tile.
    Bake {
        /// The rejected tile.
        tile: TileKey,
        /// The bake's own error.
        error: BakeError<Infallible>,
    },
    /// The region surface could not be assembled.
    Surface {
        /// The rejected tile.
        tile: TileKey,
        /// The transition's own error.
        error: RepresentationTransitionError,
    },
    /// The collision export refused the batch.
    Collision {
        /// The rejected tile.
        tile: TileKey,
        /// The export's own error.
        error: TerrainCollisionError,
    },
    /// The nav build refused the lattice.
    Nav {
        /// The rejected tile.
        tile: TileKey,
        /// The build's own error.
        error: NavError,
    },
    /// A tile's quantized heights do not fit the nav lattice's millimetres.
    NavHeightOverflow {
        /// The rejected tile.
        tile: TileKey,
    },
    /// A nav tile has no collision representation at its current revision.
    MissingCollision {
        /// The tile without collision.
        tile: TileKey,
    },
    /// A nav tile's collision representation is behind its tile revision.
    StaleCollision {
        /// The tile whose collision is behind.
        tile: TileKey,
    },
    /// The state's rebuild epoch is exhausted.
    EpochExhausted,
}

impl fmt::Display for StageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTile { tile } => write!(formatter, "no snapshot installed for {tile:?}"),
            Self::TileSpecMismatch {
                tile,
                expected,
                found,
            } => write!(
                formatter,
                "{tile:?} carries {found} samples per edge, the state requires {expected}"
            ),
            Self::StaleMesh {
                tile,
                mesh,
                snapshot,
            } => write!(
                formatter,
                "{tile:?} needs its mesh rebuilt: mesh {mesh:?}, snapshot {snapshot}"
            ),
            Self::MissingMesh { tile } => {
                write!(formatter, "{tile:?} has no display mesh for its bricks")
            }
            Self::StaleBricks {
                tile,
                bricks,
                snapshot,
            } => write!(
                formatter,
                "{tile:?} needs its brick closure republished: bricks {bricks:?}, snapshot {snapshot}"
            ),
            Self::UnknownBrick { brick } => write!(formatter, "{brick:?} is outside the layout"),
            Self::MissingSeamRow { edge } => write!(formatter, "no seam row installed for {edge:?}"),
            Self::SeamRowEdgeMismatch { edge, row } => {
                write!(formatter, "a row for {row:?} was installed under {edge:?}")
            }
            Self::Seam { edge, error } => write!(formatter, "weld of {edge:?} failed: {error:?}"),
            Self::StaleSeamRow {
                edge,
                row_epoch,
                mesh_epoch,
            } => write!(
                formatter,
                "the seam row for {edge:?} was installed at epoch {row_epoch} but the pair was rebuilt at {mesh_epoch}"
            ),
            Self::Bake { tile, error } => write!(formatter, "bake of {tile:?} failed: {error:?}"),
            Self::Surface { tile, error } => {
                write!(formatter, "region surface of {tile:?} failed: {error:?}")
            }
            Self::Collision { tile, error } => {
                write!(formatter, "collision export of {tile:?} failed: {error}")
            }
            Self::Nav { tile, error } => write!(formatter, "nav build of {tile:?} failed: {error}"),
            Self::NavHeightOverflow { tile } => {
                write!(formatter, "{tile:?} has heights outside the nav lattice range")
            }
            Self::MissingCollision { tile } => {
                write!(formatter, "{tile:?} has no collision representation yet")
            }
            Self::StaleCollision { tile } => {
                write!(formatter, "{tile:?} needs its collision rebuilt first")
            }
            Self::EpochExhausted => formatter.write_str("the rebuild epoch is exhausted"),
        }
    }
}

impl core::error::Error for StageError {}

/// Why a rebuild did not finish.
#[derive(Clone, Debug)]
pub enum RegionRebuildError {
    /// The pending plan does not fit the limits; nothing was rebuilt.
    Budget {
        /// The dimension that refused.
        dimension: RebuildDimension,
        /// Items or work units the plan needs.
        needed: usize,
        /// The budget it was compared against.
        limit: usize,
    },
    /// A stage failed after earlier stages had committed.
    ///
    /// No rollback happens: `completed` describes what is now resident, and
    /// `not_executed` what never ran. Running the pipeline again resumes.
    Stage {
        /// The stage that failed.
        failed: RebuildStage,
        /// The stage's own error.
        cause: StageError,
        /// Stages that finished before the failure, in pipeline order.
        completed: Vec<StageOutcome>,
        /// Stages that never ran, in pipeline order.
        not_executed: Vec<RebuildStage>,
    },
}

impl RegionRebuildError {
    /// The stage that failed, or `None` for a budget refusal.
    pub fn failed_stage(&self) -> Option<RebuildStage> {
        match self {
            Self::Budget { .. } => None,
            Self::Stage { failed, .. } => Some(*failed),
        }
    }

    /// The stages that finished, in pipeline order.
    pub fn completed(&self) -> &[StageOutcome] {
        match self {
            Self::Budget { .. } => &[],
            Self::Stage { completed, .. } => completed,
        }
    }

    /// The stages that never ran, in pipeline order.
    pub fn not_executed(&self) -> &[RebuildStage] {
        match self {
            Self::Budget { .. } => &REGION_REBUILD_STAGES,
            Self::Stage { not_executed, .. } => not_executed,
        }
    }

    /// The stage error, when a stage ran and failed.
    pub fn cause(&self) -> Option<&StageError> {
        match self {
            Self::Budget { .. } => None,
            Self::Stage { cause, .. } => Some(cause),
        }
    }

    /// The refused dimension, when this is a budget refusal.
    pub fn dimension(&self) -> Option<RebuildDimension> {
        match self {
            Self::Budget { dimension, .. } => Some(*dimension),
            Self::Stage { .. } => None,
        }
    }

    /// Whether nothing was rebuilt and the state is untouched.
    pub fn is_budget(&self) -> bool {
        matches!(self, Self::Budget { .. })
    }

    /// Whether the same call can resume from the partition this error reports.
    pub fn is_resumable(&self) -> bool {
        matches!(self, Self::Stage { .. })
    }
}

impl fmt::Display for RegionRebuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget {
                dimension,
                needed,
                limit,
            } => write!(
                formatter,
                "rebuild refused before any work: {dimension} needs {needed}, limit {limit}"
            ),
            Self::Stage {
                failed,
                cause,
                completed,
                not_executed,
            } => {
                write!(formatter, "stage {failed} failed: {cause}; completed [")?;
                for (index, outcome) in completed.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    write!(formatter, "{}:{}", outcome.stage, outcome.rebuilt)?;
                }
                formatter.write_str("], not executed [")?;
                for (index, stage) in not_executed.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    write!(formatter, "{stage}")?;
                }
                formatter.write_str("]")
            }
        }
    }
}

impl core::error::Error for RegionRebuildError {}

/// One cache layer of the pipeline plus the generations that make it incremental.
///
/// The state is the rebuild owner's bookkeeping: it holds the republished tile
/// snapshots it was handed, and every layer the five stages derive from them.
/// Installing a snapshot never touches a derived layer; only a stage does, and
/// only when the generation it is keyed on moved.
pub struct RegionRebuildState {
    lattice: HeightEditLattice,
    samples_per_edge: u32,
    grid: usize,
    size_metres: [f32; 2],
    bake_limits: BakeLimits,
    brick_layout: HeightEditBrickLayout,
    seam_limits: FaceSeamLimits,
    export_limits: CollisionExportLimits,
    nav_limits: NavBuildLimits,
    tiles: BTreeMap<TileKey, Arc<HeightfieldTile>>,
    meshes: BTreeMap<TileKey, HeightfieldMesh>,
    mesh_generation: BTreeMap<TileKey, u64>,
    mesh_epoch: BTreeMap<TileKey, u64>,
    bricks: BTreeMap<TileKey, BTreeMap<HeightEditBrickId, BrickRebuild>>,
    brick_generation: BTreeMap<TileKey, u64>,
    rows: BTreeMap<(u8, u8), RowRecord>,
    welds: BTreeMap<(u8, u8), WeldRecord>,
    collision: BTreeMap<TileKey, CollisionRecord>,
    nav: BTreeMap<TileKey, NavRecord>,
    epoch: u64,
}

struct RowRecord {
    row: FaceSeamRow,
    epoch: u64,
}

struct WeldRecord {
    weld: FaceSeamWeld,
    source_revision: u64,
    neighbor_revision: u64,
    source_row_epoch: u64,
    neighbor_row_epoch: u64,
}

struct CollisionRecord {
    collision: TerrainCollision,
    fingerprint: u64,
    source_revision: u64,
    brick_generation: u64,
}

struct NavRecord {
    grid: NavGrid,
    collision_fingerprint: u64,
}

impl RegionRebuildState {
    /// Creates an empty state for one lattice.
    ///
    /// The lattice fixes the level, the sample spacing and the tile extent; a
    /// snapshot installed later must agree on samples per edge, and may live on a
    /// different cube face, because a seam's neighbour usually does.
    pub fn new(
        lattice: HeightEditLattice,
        bake_limits: BakeLimits,
    ) -> Result<Self, HeightEditError> {
        let level = lattice.level();
        if level > MAX_REBUILD_LEVEL {
            return Err(HeightEditError::InvalidLevel);
        }
        let samples_per_edge = lattice.samples_per_edge()?;
        let grid = usize::try_from(samples_per_edge)
            .ok()
            .and_then(|side| side.checked_mul(side))
            .ok_or(HeightEditError::SizeOverflow)?;
        let extent_mm = lattice.tile_extent_mm()?;
        let extent_metres = extent_mm as f32 / 1000.0;
        let brick_layout = HeightEditBrickLayout::new(samples_per_edge, HEIGHT_EDIT_BRICK_SAMPLES)?;
        let cells = usize::try_from(samples_per_edge - 1)
            .ok()
            .and_then(|side| side.checked_mul(side))
            .ok_or(HeightEditError::SizeOverflow)?;
        let nav_bytes = nav_build_bytes(level)
            .map_err(|_| HeightEditError::SizeOverflow)?
            .saturating_mul(2);
        let nav_work = nav_build_work(level)
            .map_err(|_| HeightEditError::SizeOverflow)?
            .saturating_mul(2);
        Ok(Self {
            lattice,
            samples_per_edge,
            grid,
            size_metres: [extent_metres, extent_metres],
            bake_limits,
            brick_layout,
            seam_limits: default_seam_limits(),
            export_limits: CollisionExportLimits::new(
                grid,
                grid.saturating_mul(2),
                grid.saturating_mul(96),
                grid.saturating_mul(8),
                extent_metres * 64.0 + 1024.0,
            ),
            nav_limits: NavBuildLimits::new(
                cells,
                grid,
                nav_bytes,
                nav_work,
                512,
                NAV_MAX_SLOPE_Q10,
            ),
            tiles: BTreeMap::new(),
            meshes: BTreeMap::new(),
            mesh_generation: BTreeMap::new(),
            mesh_epoch: BTreeMap::new(),
            bricks: BTreeMap::new(),
            brick_generation: BTreeMap::new(),
            rows: BTreeMap::new(),
            welds: BTreeMap::new(),
            collision: BTreeMap::new(),
            nav: BTreeMap::new(),
            epoch: 0,
        })
    }

    /// The lattice every installed snapshot must agree with.
    pub const fn lattice(&self) -> HeightEditLattice {
        self.lattice
    }

    /// Samples along one tile axis.
    pub const fn samples_per_edge(&self) -> u32 {
        self.samples_per_edge
    }

    /// The tile patch size the display meshes are built with, in metres.
    pub const fn size_metres(&self) -> [f32; 2] {
        self.size_metres
    }

    /// The rebuild epoch, advanced once per republished tile mesh.
    ///
    /// Seam rows are stamped with it, which is what lets the seam stage tell a row
    /// extruded from the current vertices from one extruded before the last edit.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Replaces the weld limits.
    pub const fn set_seam_limits(&mut self, limits: FaceSeamLimits) {
        self.seam_limits = limits;
    }

    /// Replaces the collision export limits.
    pub const fn set_collision_limits(&mut self, limits: CollisionExportLimits) {
        self.export_limits = limits;
    }

    /// Replaces the nav build limits.
    pub const fn set_nav_limits(&mut self, limits: NavBuildLimits) {
        self.nav_limits = limits;
    }

    /// Installs a republished snapshot without touching any derived layer.
    ///
    /// The mesh, brick, seam, collision and nav layers keep describing the previous
    /// revision until their stage runs, which is exactly what the generation guards
    /// detect.
    pub fn install_tile(&mut self, snapshot: Arc<HeightfieldTile>) -> Result<(), StageError> {
        let tile = snapshot.tile();
        let found = snapshot.spec().samples_per_edge();
        if found != self.samples_per_edge || tile.level() != self.lattice.level() {
            return Err(StageError::TileSpecMismatch {
                tile,
                expected: self.samples_per_edge,
                found,
            });
        }
        self.tiles.insert(tile, snapshot);
        Ok(())
    }

    /// Installs a whole-edge seam row, stamped with the current epoch.
    ///
    /// The row is the caller's artifact: it spans a cube edge and lives in the
    /// frame the world layer placed it in. Installing it again refreshes the stamp,
    /// which is how a caller signals "this row was extruded from the current mesh".
    pub fn install_seam_row(&mut self, edge: FaceEdge, row: FaceSeamRow) -> Result<(), StageError> {
        if row.edge() != edge {
            return Err(StageError::SeamRowEdgeMismatch {
                edge,
                row: row.edge(),
            });
        }
        self.rows.insert(
            edge_key(edge),
            RowRecord {
                row,
                epoch: self.epoch,
            },
        );
        Ok(())
    }

    /// Removes an installed seam row, if any.
    pub fn remove_seam_row(&mut self, edge: FaceEdge) -> bool {
        self.rows.remove(&edge_key(edge)).is_some()
    }

    /// The installed seam row for an edge.
    pub fn seam_row(&self, edge: FaceEdge) -> Option<&FaceSeamRow> {
        self.rows.get(&edge_key(edge)).map(|record| &record.row)
    }

    /// The installed snapshot of a tile.
    pub fn tile(&self, tile: TileKey) -> Option<&Arc<HeightfieldTile>> {
        self.tiles.get(&tile)
    }

    /// The snapshot revision the state holds for a tile.
    pub fn tile_revision(&self, tile: TileKey) -> Option<u64> {
        self.tiles.get(&tile).map(|snapshot| snapshot.revision())
    }

    /// The display mesh of a tile, whether or not it is current.
    pub fn mesh(&self, tile: TileKey) -> Option<&HeightfieldMesh> {
        self.meshes.get(&tile)
    }

    /// The tile revision the display mesh was built from.
    pub fn mesh_generation(&self, tile: TileKey) -> Option<u64> {
        self.mesh_generation.get(&tile).copied()
    }

    /// One re-extracted brick payload.
    pub fn brick(&self, tile: TileKey, brick: HeightEditBrickId) -> Option<&BrickRebuild> {
        self.bricks.get(&tile).and_then(|map| map.get(&brick))
    }

    /// Every re-extracted brick of a tile, in brick order.
    pub fn bricks(&self, tile: TileKey) -> impl Iterator<Item = &BrickRebuild> {
        self.bricks
            .get(&tile)
            .into_iter()
            .flat_map(|map| map.values())
    }

    /// The tile revision the brick closure was published at.
    pub fn brick_generation(&self, tile: TileKey) -> Option<u64> {
        self.brick_generation.get(&tile).copied()
    }

    /// The weld stored for a source edge.
    pub fn seam_weld(&self, edge: FaceEdge) -> Option<&FaceSeamWeld> {
        self.welds.get(&edge_key(edge)).map(|record| &record.weld)
    }

    /// The collision mesh stored for a tile.
    pub fn collision(&self, tile: TileKey) -> Option<&TerrainCollision> {
        self.collision.get(&tile).map(|record| &record.collision)
    }

    /// The collision fingerprint navigation is keyed on.
    pub fn collision_fingerprint(&self, tile: TileKey) -> Option<u64> {
        self.collision.get(&tile).map(|record| record.fingerprint)
    }

    /// The nav grid stored for a tile.
    pub fn nav(&self, tile: TileKey) -> Option<&NavGrid> {
        self.nav.get(&tile).map(|record| &record.grid)
    }

    /// A fingerprint over every geometry layer the state holds.
    ///
    /// Bookkeeping (epochs, generations) is deliberately excluded: two states that
    /// describe the same geometry fingerprint the same, even when one reached it by
    /// one rebuild and the other by two.
    pub fn geometry_fingerprint(&self) -> u64 {
        let mut hash = fold_u64(FNV_OFFSET, u64::from(REGION_REBUILD_VERSION));
        for (tile, mesh) in &self.meshes {
            hash = fold_tile(hash, *tile);
            for position in mesh.positions() {
                hash = fold_vertex(hash, *position);
            }
            for normal in mesh.normals() {
                hash = fold_vertex(hash, *normal);
            }
        }
        for (tile, bricks) in &self.bricks {
            hash = fold_tile(hash, *tile);
            for (brick, rebuild) in bricks {
                hash = fold_u64(hash, u64::from(brick.coords()[0]));
                hash = fold_u64(hash, u64::from(brick.coords()[1]));
                hash = fold_u64(hash, rebuild.digest);
            }
        }
        for (key, record) in &self.welds {
            hash = fold_u64(hash, u64::from(key.0));
            hash = fold_u64(hash, u64::from(key.1));
            for position in record.weld.positions() {
                hash = fold_vertex(hash, *position);
            }
            for normal in record.weld.normals() {
                hash = fold_vertex(hash, *normal);
            }
        }
        for (tile, record) in &self.collision {
            hash = fold_tile(hash, *tile);
            hash = fold_u64(hash, record.fingerprint);
        }
        for (tile, record) in &self.nav {
            hash = fold_tile(hash, *tile);
            hash = fold_u64(hash, record.grid.fingerprint());
        }
        hash
    }

    /// The pure dry-run of an invalidation against this state.
    ///
    /// Total by construction: a missing snapshot or row is reported as pending work
    /// (and refused by the stage that needs it), never as a silent zero.
    pub fn plan(&self, invalidation: &HeightEditInvalidation) -> RebuildPlan {
        let mut stages = Vec::with_capacity(REGION_REBUILD_STAGES.len());
        let mut total = 0usize;
        for stage in REGION_REBUILD_STAGES {
            let (requested, pending, work) = match stage {
                RebuildStage::Tiles => self.plan_tiles(invalidation),
                RebuildStage::Bricks => self.plan_bricks(invalidation),
                RebuildStage::Seams => self.plan_seams(invalidation),
                RebuildStage::Collision => self.plan_collision(invalidation),
                RebuildStage::Nav => self.plan_nav(invalidation),
            };
            total = total.saturating_add(work);
            stages.push(StagePlan {
                stage,
                requested,
                pending,
                work_units: work,
            });
        }
        RebuildPlan {
            stages,
            work_units: total,
        }
    }

    /// Runs one stage without touching the others.
    ///
    /// This is the low-level entry the order contract is expressed through: it
    /// performs only the stage's own budget check, so calling a stage whose
    /// preconditions are unmet fails with the precondition's error instead of
    /// silently producing stale data.
    pub fn rebuild_stage(
        &mut self,
        stage: RebuildStage,
        invalidation: &HeightEditInvalidation,
        limits: RebuildLimits,
    ) -> Result<StageOutcome, RegionRebuildError> {
        let plan = self.plan(invalidation);
        admit_stage(&plan, limits, stage)?;
        let mut deferrals = SeamDeferrals::default();
        self.run_stage(stage, invalidation, &mut deferrals)
            .map_err(|cause| RegionRebuildError::Stage {
                failed: stage,
                cause,
                completed: Vec::new(),
                // The stage that failed did not finish, so it belongs to the
                // not-executed side of the partition just like the ones behind it.
                not_executed: REGION_REBUILD_STAGES[stage.index()..].to_vec(),
            })
    }

    fn run_stage(
        &mut self,
        stage: RebuildStage,
        invalidation: &HeightEditInvalidation,
        deferrals: &mut SeamDeferrals,
    ) -> Result<StageOutcome, StageError> {
        let mut outcome = StageOutcome::new(stage);
        match stage {
            RebuildStage::Tiles => self.stage_tiles(invalidation, &mut outcome)?,
            RebuildStage::Bricks => self.stage_bricks(invalidation, &mut outcome)?,
            RebuildStage::Seams => self.stage_seams(invalidation, &mut outcome, deferrals)?,
            RebuildStage::Collision => self.stage_collision(invalidation, &mut outcome)?,
            RebuildStage::Nav => self.stage_nav(invalidation, &mut outcome)?,
        }
        Ok(outcome)
    }

    fn tile_work(&self) -> usize {
        self.grid.saturating_mul(TILE_REBUILD_WORK_PER_SAMPLE)
    }

    /// Work one weld of a listed seam charges, costed from its installed row.
    fn seam_work_for(&self, seam: HeightEditSeamRef) -> usize {
        let samples = seam
            .source_face_edge()
            .and_then(|edge| self.seam_row(edge))
            .map_or(1, |row| usize::try_from(row.segments()).unwrap_or(0) + 1);
        samples
            .saturating_mul(2)
            .saturating_mul(SEAM_WELD_WORK_PER_SAMPLE)
    }

    fn mesh_is_current(&self, tile: TileKey) -> bool {
        match (self.tiles.get(&tile), self.mesh_generation.get(&tile)) {
            (Some(snapshot), Some(generation)) => {
                *generation == snapshot.revision() && self.meshes.contains_key(&tile)
            }
            _ => false,
        }
    }

    fn bricks_are_current(&self, tile: TileKey) -> bool {
        match (self.tiles.get(&tile), self.brick_generation.get(&tile)) {
            (Some(snapshot), Some(generation)) => *generation == snapshot.revision(),
            _ => false,
        }
    }

    fn collision_is_current(&self, tile: TileKey) -> bool {
        match (self.tiles.get(&tile), self.collision.get(&tile)) {
            (Some(snapshot), Some(record)) => record.source_revision == snapshot.revision(),
            _ => false,
        }
    }

    fn nav_is_current(&self, tile: TileKey) -> bool {
        match (self.collision.get(&tile), self.nav.get(&tile)) {
            (Some(collision), Some(nav)) => nav.collision_fingerprint == collision.fingerprint,
            _ => false,
        }
    }

    fn plan_tiles(&self, invalidation: &HeightEditInvalidation) -> (usize, usize, usize) {
        let mut pending = 0usize;
        for &tile in invalidation.tiles() {
            if self.mesh_is_current(tile) {
                continue;
            }
            pending += 1;
        }
        (
            invalidation.tiles().len(),
            pending,
            pending.saturating_mul(self.tile_work()),
        )
    }

    fn plan_bricks(&self, invalidation: &HeightEditInvalidation) -> (usize, usize, usize) {
        let mut pending = 0usize;
        let mut work = 0usize;
        for (tile, dirty) in dirty_by_tile(invalidation) {
            let revision = self.tile_revision(tile);
            for brick in dirty {
                let current = match (revision, self.bricks.get(&tile)) {
                    (Some(revision), Some(map)) => {
                        map.get(&brick).map(|record| record.generation) == Some(revision)
                    }
                    _ => false,
                };
                if current {
                    continue;
                }
                pending += 1;
                let samples = self
                    .brick_layout
                    .read_window(brick)
                    .map_or(1, |window| window.count().unwrap_or(1));
                work = work.saturating_add(samples.saturating_mul(BRICK_REBUILD_WORK_PER_SAMPLE));
            }
        }
        (invalidation.bricks().len(), pending, work)
    }

    fn plan_seams(&self, invalidation: &HeightEditInvalidation) -> (usize, usize, usize) {
        let mut pending = 0usize;
        let mut work = 0usize;
        for &seam in invalidation.seams() {
            match self.seam_decision(seam) {
                SeamDecision::Current => {}
                SeamDecision::Pending => {
                    pending += 1;
                    work = work.saturating_add(self.seam_work_for(seam));
                }
                // A deferral is not free to decide, but it is free of geometry work:
                // it must be judged against the brick publication and counted, so it
                // takes budget room and none of the work budget.
                SeamDecision::Interior | SeamDecision::Unloaded | SeamDecision::StaleRow => {
                    pending += 1;
                }
            }
        }
        (invalidation.seams().len(), pending, work)
    }

    fn plan_collision(&self, invalidation: &HeightEditInvalidation) -> (usize, usize, usize) {
        let mut pending = 0usize;
        for &tile in invalidation.collision_tiles() {
            if self.collision_is_current(tile) && self.bricks_are_current(tile) {
                continue;
            }
            pending += 1;
        }
        (
            invalidation.collision_tiles().len(),
            pending,
            pending.saturating_mul(self.grid.saturating_mul(COLLISION_BUILD_WORK_PER_SAMPLE)),
        )
    }

    fn plan_nav(&self, invalidation: &HeightEditInvalidation) -> (usize, usize, usize) {
        let mut pending = 0usize;
        for &tile in invalidation.nav_tiles() {
            if self.nav_is_current(tile) && self.collision_is_current(tile) {
                continue;
            }
            pending += 1;
        }
        (
            invalidation.nav_tiles().len(),
            pending,
            pending.saturating_mul(self.grid.saturating_mul(NAV_REBUILD_WORK_PER_SAMPLE)),
        )
    }

    fn seam_decision(&self, seam: HeightEditSeamRef) -> SeamDecision {
        let Some(source_edge) = seam.source_face_edge() else {
            return SeamDecision::Interior;
        };
        let Some(neighbor_edge) = seam.neighbor_face_edge() else {
            return SeamDecision::Interior;
        };
        let (Some(source_snapshot), Some(neighbor_snapshot)) = (
            self.tiles.get(&seam.tile()),
            self.tiles.get(&seam.neighbor_tile()),
        ) else {
            return SeamDecision::Unloaded;
        };
        let (Some(source_record), Some(neighbor_record)) = (
            self.rows.get(&edge_key(source_edge)),
            self.rows.get(&edge_key(neighbor_edge)),
        ) else {
            return SeamDecision::Unloaded;
        };
        let mesh_epoch = self.mesh_epoch.get(&seam.tile()).copied().unwrap_or(0).max(
            self.mesh_epoch
                .get(&seam.neighbor_tile())
                .copied()
                .unwrap_or(0),
        );
        if source_record.epoch < mesh_epoch || neighbor_record.epoch < mesh_epoch {
            return SeamDecision::StaleRow;
        }
        if let Some(record) = self.welds.get(&edge_key(source_edge)) {
            if record.source_revision == source_snapshot.revision()
                && record.neighbor_revision == neighbor_snapshot.revision()
                && record.source_row_epoch == source_record.epoch
                && record.neighbor_row_epoch == neighbor_record.epoch
            {
                return SeamDecision::Current;
            }
        }
        SeamDecision::Pending
    }

    /// Welds one pair of whole-edge rows and stores the result.
    ///
    /// The pairing (which edge of which face faces which other edge) is world-layer
    /// knowledge: this crate can tell that two tiles are on different faces, but the
    /// frame that places them belongs to planet placement. The seam stage calls this
    /// for the cross-face seams an invalidation lists; a caller that owns a
    /// multi-face store can call it directly for a pair it discovered itself, which
    /// is also how the pairing is exercised in tests.
    ///
    /// The generation guard is what makes the stage order a contract: a row
    /// installed before the last rebuild of either tile describes the pre-edit
    /// vertices, so the pair is refused as [`StageError::StaleSeamRow`] instead of
    /// welding a seam that silently disagrees with the mesh.
    pub fn weld_seam_pair(
        &mut self,
        source_tile: TileKey,
        neighbor_tile: TileKey,
        source: FaceEdge,
        neighbor: FaceEdge,
    ) -> Result<(), StageError> {
        let (source_row, source_row_epoch) = self
            .rows
            .get(&edge_key(source))
            .map(|record| (record.row.clone(), record.epoch))
            .ok_or(StageError::MissingSeamRow { edge: source })?;
        let (neighbor_row, neighbor_row_epoch) = self
            .rows
            .get(&edge_key(neighbor))
            .map(|record| (record.row.clone(), record.epoch))
            .ok_or(StageError::MissingSeamRow { edge: neighbor })?;
        let mesh_epoch = self
            .mesh_epoch
            .get(&source_tile)
            .copied()
            .unwrap_or(0)
            .max(self.mesh_epoch.get(&neighbor_tile).copied().unwrap_or(0));
        if source_row_epoch < mesh_epoch {
            return Err(StageError::StaleSeamRow {
                edge: source,
                row_epoch: source_row_epoch,
                mesh_epoch,
            });
        }
        if neighbor_row_epoch < mesh_epoch {
            return Err(StageError::StaleSeamRow {
                edge: neighbor,
                row_epoch: neighbor_row_epoch,
                mesh_epoch,
            });
        }
        let weld =
            weld_face_seam(&source_row, &neighbor_row, self.seam_limits).map_err(|error| {
                StageError::Seam {
                    edge: source,
                    error,
                }
            })?;
        let source_revision = self.tile_revision(source_tile).unwrap_or(0);
        let neighbor_revision = self.tile_revision(neighbor_tile).unwrap_or(0);
        self.welds.insert(
            edge_key(source),
            WeldRecord {
                weld,
                source_revision,
                neighbor_revision,
                source_row_epoch,
                neighbor_row_epoch,
            },
        );
        Ok(())
    }

    fn stage_tiles(
        &mut self,
        invalidation: &HeightEditInvalidation,
        outcome: &mut StageOutcome,
    ) -> Result<(), StageError> {
        for &tile in invalidation.tiles() {
            outcome.requested += 1;
            let Some(snapshot) = self.tiles.get(&tile).cloned() else {
                return Err(StageError::MissingTile { tile });
            };
            let revision = snapshot.revision();
            if self.mesh_is_current(tile) {
                outcome.skipped += 1;
                continue;
            }
            let mesh = HeightfieldMesh::build(&snapshot, self.size_metres, self.bake_limits)
                .map_err(|error| StageError::Bake { tile, error })?;
            self.epoch = self
                .epoch
                .checked_add(1)
                .ok_or(StageError::EpochExhausted)?;
            let epoch = self.epoch;
            self.meshes.insert(tile, mesh);
            self.mesh_generation.insert(tile, revision);
            self.mesh_epoch.insert(tile, epoch);
            outcome.rebuilt += 1;
            outcome.work_units = outcome.work_units.saturating_add(self.tile_work());
        }
        Ok(())
    }

    fn stage_bricks(
        &mut self,
        invalidation: &HeightEditInvalidation,
        outcome: &mut StageOutcome,
    ) -> Result<(), StageError> {
        let layout = self.brick_layout;
        for (tile, dirty) in dirty_by_tile(invalidation) {
            outcome.requested += dirty.len();
            let Some(snapshot) = self.tiles.get(&tile) else {
                return Err(StageError::MissingTile { tile });
            };
            let revision = snapshot.revision();
            if !self.mesh_is_current(tile) {
                return Err(StageError::MissingMesh { tile });
            }
            let mut extracted: Vec<(HeightEditBrickId, BrickRebuild)> = Vec::new();
            {
                let mesh = self
                    .meshes
                    .get(&tile)
                    .ok_or(StageError::MissingMesh { tile })?;
                for brick in dirty {
                    let current = self
                        .bricks
                        .get(&tile)
                        .and_then(|map| map.get(&brick))
                        .map(|record| record.generation)
                        == Some(revision);
                    if current {
                        outcome.skipped += 1;
                        continue;
                    }
                    let window = layout
                        .read_window(brick)
                        .ok_or(StageError::UnknownBrick { brick })?;
                    let payload =
                        extract_brick(tile, brick, window, revision, self.samples_per_edge, mesh)?;
                    outcome.work_units = outcome.work_units.saturating_add(
                        window
                            .count()
                            .unwrap_or(1)
                            .saturating_mul(BRICK_REBUILD_WORK_PER_SAMPLE),
                    );
                    extracted.push((brick, payload));
                }
            }
            let entry = self.bricks.entry(tile).or_default();
            for (brick, payload) in extracted {
                outcome.rebuilt += 1;
                entry.insert(brick, payload);
            }
            self.brick_generation.insert(tile, revision);
        }
        Ok(())
    }

    fn stage_seams(
        &mut self,
        invalidation: &HeightEditInvalidation,
        outcome: &mut StageOutcome,
        deferrals: &mut SeamDeferrals,
    ) -> Result<(), StageError> {
        for &seam in invalidation.seams() {
            outcome.requested += 1;
            // The source tile is the one the edit reached; its brick closure is the
            // publication event the row was extruded from. Welding before that
            // closure is republished would identify the pre-edit vertices, so the
            // stage refuses instead of degrading.
            if invalidation
                .bricks()
                .iter()
                .any(|brick| brick.tile() == seam.tile())
                && !self.bricks_are_current(seam.tile())
            {
                return Err(StageError::StaleBricks {
                    tile: seam.tile(),
                    bricks: self.brick_generation.get(&seam.tile()).copied(),
                    snapshot: self.tile_revision(seam.tile()).unwrap_or(u64::MAX),
                });
            }
            match self.seam_decision(seam) {
                SeamDecision::Interior => {
                    deferrals.interior += 1;
                    outcome.deferred += 1;
                }
                SeamDecision::Unloaded => {
                    deferrals.unloaded += 1;
                    outcome.deferred += 1;
                }
                SeamDecision::StaleRow => {
                    deferrals.stale_rows += 1;
                    outcome.deferred += 1;
                }
                SeamDecision::Current => {
                    outcome.skipped += 1;
                }
                SeamDecision::Pending { .. } => {
                    let source_edge =
                        seam.source_face_edge().ok_or(StageError::MissingSeamRow {
                            edge: FaceEdge::new(seam.tile().face(), seam.edge()),
                        })?;
                    let neighbor_edge = seam
                        .neighbor_face_edge()
                        .ok_or(StageError::MissingSeamRow { edge: source_edge })?;
                    let work = self.seam_work_for(seam);
                    self.weld_seam_pair(
                        seam.tile(),
                        seam.neighbor_tile(),
                        source_edge,
                        neighbor_edge,
                    )?;
                    outcome.work_units = outcome.work_units.saturating_add(work);
                    outcome.rebuilt += 1;
                }
            }
        }
        Ok(())
    }

    fn stage_collision(
        &mut self,
        invalidation: &HeightEditInvalidation,
        outcome: &mut StageOutcome,
    ) -> Result<(), StageError> {
        for &tile in invalidation.collision_tiles() {
            outcome.requested += 1;
            let Some(snapshot) = self.tiles.get(&tile) else {
                return Err(StageError::MissingTile { tile });
            };
            let revision = snapshot.revision();
            if self.mesh_generation.get(&tile).copied() != Some(revision) {
                return Err(StageError::StaleMesh {
                    tile,
                    mesh: self.mesh_generation.get(&tile).copied(),
                    snapshot: revision,
                });
            }
            if !self.bricks_are_current(tile) {
                return Err(StageError::StaleBricks {
                    tile,
                    bricks: self.brick_generation.get(&tile).copied(),
                    snapshot: revision,
                });
            }
            if self.collision_is_current(tile) {
                outcome.skipped += 1;
                continue;
            }
            let limits = self.export_limits;
            let surface = {
                let mesh = self
                    .meshes
                    .get(&tile)
                    .ok_or(StageError::MissingMesh { tile })?;
                RegionSurface::heightfield(
                    tile,
                    mesh.positions().to_vec(),
                    mesh.normals().to_vec(),
                    mesh.indices().to_vec(),
                    REGION_SURFACE_EDGE,
                )
            }
            .map_err(|error| StageError::Surface { tile, error })?;
            let collision =
                export_collision(&[surface], &[], CollisionFormat::HeightfieldPatch, limits)
                    .map_err(|error| StageError::Collision { tile, error })?;
            let fingerprint = collision_fingerprint(&collision);
            outcome.rebuilt += 1;
            outcome.work_units = outcome
                .work_units
                .saturating_add(self.grid.saturating_mul(COLLISION_BUILD_WORK_PER_SAMPLE));
            self.collision.insert(
                tile,
                CollisionRecord {
                    collision,
                    fingerprint,
                    source_revision: revision,
                    brick_generation: revision,
                },
            );
        }
        Ok(())
    }

    fn stage_nav(
        &mut self,
        invalidation: &HeightEditInvalidation,
        outcome: &mut StageOutcome,
    ) -> Result<(), StageError> {
        let spacing_mm = self.lattice.spacing_mm();
        let level = self.lattice.level();
        for &tile in invalidation.nav_tiles() {
            outcome.requested += 1;
            let Some(snapshot) = self.tiles.get(&tile) else {
                return Err(StageError::MissingTile { tile });
            };
            let revision = snapshot.revision();
            let Some(collision) = self.collision.get(&tile) else {
                return Err(StageError::MissingCollision { tile });
            };
            if collision.source_revision != revision
                || collision.brick_generation
                    != self
                        .brick_generation
                        .get(&tile)
                        .copied()
                        .unwrap_or(u64::MAX)
            {
                return Err(StageError::StaleCollision { tile });
            }
            if self.nav_is_current(tile) {
                outcome.skipped += 1;
                continue;
            }
            let heights = nav_heights(snapshot)?;
            let fingerprint = collision.fingerprint;
            let lattice = NavLattice::new(level, spacing_mm, &heights, &[])
                .map_err(|error| StageError::Nav { tile, error })?;
            let source = NavSource::new(
                CollisionRepresentationKind::Heightfield,
                tile,
                u32::from(level),
                fingerprint,
            );
            let grid = build_nav_grid(&lattice, source, self.nav_limits)
                .map_err(|error| StageError::Nav { tile, error })?;
            outcome.rebuilt += 1;
            outcome.work_units = outcome
                .work_units
                .saturating_add(self.grid.saturating_mul(NAV_REBUILD_WORK_PER_SAMPLE));
            self.nav.insert(
                tile,
                NavRecord {
                    grid,
                    collision_fingerprint: fingerprint,
                },
            );
        }
        Ok(())
    }
}

/// What the seam stage decided about one listed seam.
enum SeamDecision {
    /// Both sides already share one lattice row inside a face; nothing to weld.
    Interior,
    /// The neighbour tile or a whole-edge row is not resident yet.
    Unloaded,
    /// An installed row predates the latest tile rebuild.
    StaleRow,
    /// The pair is already welded at the current generations.
    Current,
    /// The pair needs a weld.
    Pending,
}

fn dirty_by_tile(
    invalidation: &HeightEditInvalidation,
) -> BTreeMap<TileKey, Vec<HeightEditBrickId>> {
    let mut dirty: BTreeMap<TileKey, Vec<HeightEditBrickId>> = BTreeMap::new();
    for brick in invalidation.bricks() {
        dirty.entry(brick.tile()).or_default().push(brick.brick());
    }
    dirty
}

fn extract_brick(
    tile: TileKey,
    brick: HeightEditBrickId,
    window: HeightEditSampleWindow,
    generation: u64,
    samples_per_edge: u32,
    mesh: &HeightfieldMesh,
) -> Result<BrickRebuild, StageError> {
    let side = usize::try_from(window.max()[0] - window.min()[0] + 1)
        .map_err(|_| StageError::UnknownBrick { brick })?;
    let width = usize::try_from(samples_per_edge).unwrap_or(0);
    let mut positions = Vec::with_capacity(side.saturating_mul(side));
    let mut normals = Vec::with_capacity(side.saturating_mul(side));
    let mut digest = fold_u64(FNV_OFFSET, u64::from(REGION_REBUILD_VERSION));
    for z in window.min()[1]..=window.max()[1] {
        for x in window.min()[0]..=window.max()[0] {
            let index = usize::try_from(z)
                .ok()
                .and_then(|row| row.checked_mul(width))
                .and_then(|base| base.checked_add(usize::try_from(x).ok()?))
                .ok_or(StageError::UnknownBrick { brick })?;
            let position = *mesh
                .positions()
                .get(index)
                .ok_or(StageError::UnknownBrick { brick })?;
            let normal = *mesh
                .normals()
                .get(index)
                .ok_or(StageError::UnknownBrick { brick })?;
            digest = fold_vertex(digest, position);
            digest = fold_vertex(digest, normal);
            positions.push(position);
            normals.push(normal);
        }
    }
    Ok(BrickRebuild {
        tile,
        brick,
        window,
        generation,
        positions,
        normals,
        digest,
    })
}

fn nav_heights(snapshot: &HeightfieldTile) -> Result<Vec<i32>, StageError> {
    let tile = snapshot.tile();
    let scale = snapshot.spec().height_scale_mm();
    let mut heights = Vec::with_capacity(snapshot.samples().len());
    for sample in snapshot.samples() {
        let millimetres = i64::from(*sample)
            .checked_mul(scale)
            .ok_or(StageError::NavHeightOverflow { tile })?;
        let narrowed =
            i32::try_from(millimetres).map_err(|_| StageError::NavHeightOverflow { tile })?;
        heights.push(narrowed);
    }
    Ok(heights)
}

fn collision_fingerprint(collision: &TerrainCollision) -> u64 {
    let mut hash = fold_u64(FNV_OFFSET, u64::from(REGION_REBUILD_VERSION));
    for position in collision.positions() {
        hash = fold_vertex(hash, *position);
    }
    for normal in collision.normals() {
        hash = fold_vertex(hash, *normal);
    }
    for triangle in collision.indices() {
        hash = fold_u64(hash, u64::from(triangle[0]));
        hash = fold_u64(hash, u64::from(triangle[1]));
        hash = fold_u64(hash, u64::from(triangle[2]));
    }
    hash
}

fn default_seam_limits() -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: 1 << 20,
        max_triangles: 1 << 20,
        max_work_units: 1 << 24,
        max_bytes: 1 << 26,
        max_abs_coordinate: 1.0e7,
        max_seam_gap: 0.25,
        min_normal_cos: 0.5,
    }
}

fn admit_stage(
    plan: &RebuildPlan,
    limits: RebuildLimits,
    stage: RebuildStage,
) -> Result<(), RegionRebuildError> {
    let Some(entry) = plan.stage(stage) else {
        return Ok(());
    };
    let (dimension, limit) = match stage {
        RebuildStage::Tiles => (RebuildDimension::Tiles, limits.max_tiles()),
        RebuildStage::Bricks => (RebuildDimension::Bricks, limits.max_bricks()),
        RebuildStage::Seams => (RebuildDimension::Seams, limits.max_seams()),
        RebuildStage::Collision => (RebuildDimension::Collision, limits.max_collision_tiles()),
        RebuildStage::Nav => (RebuildDimension::Nav, limits.max_nav_tiles()),
    };
    if entry.pending() > limit {
        return Err(RegionRebuildError::Budget {
            dimension,
            needed: entry.pending(),
            limit,
        });
    }
    if entry.work_units() > limits.max_work_units() {
        return Err(RegionRebuildError::Budget {
            dimension: RebuildDimension::Work,
            needed: entry.work_units(),
            limit: limits.max_work_units(),
        });
    }
    Ok(())
}

/// Admits a whole plan against its budgets, before any mutation.
///
/// The check is fail-closed per dimension: a plan that needs one more tile than the
/// budget allows is refused whole, and the state stays bit-for-bit unchanged.
pub fn admit_rebuild(plan: &RebuildPlan, limits: RebuildLimits) -> Result<(), RegionRebuildError> {
    for stage in REGION_REBUILD_STAGES {
        admit_stage(plan, limits, stage)?;
    }
    if plan.work_units() > limits.max_work_units() {
        return Err(RegionRebuildError::Budget {
            dimension: RebuildDimension::Work,
            needed: plan.work_units(),
            limit: limits.max_work_units(),
        });
    }
    Ok(())
}

/// Consumes an invalidation and drives every stage in the contract order.
///
/// The budget is checked against the pending plan before the first mutation; a
/// failure after that point is reported with the completed/not-executed partition
/// and leaves the state resumable.
pub fn rebuild_regions(
    state: &mut RegionRebuildState,
    invalidation: &HeightEditInvalidation,
    limits: RebuildLimits,
) -> Result<RegionRebuildReport, RegionRebuildError> {
    let plan = state.plan(invalidation);
    admit_rebuild(&plan, limits)?;
    let mut stages = Vec::with_capacity(REGION_REBUILD_STAGES.len());
    let mut deferrals = SeamDeferrals::default();
    let mut work_units = 0usize;
    for (index, stage) in REGION_REBUILD_STAGES.iter().enumerate() {
        match state.run_stage(*stage, invalidation, &mut deferrals) {
            Ok(outcome) => {
                work_units = work_units.saturating_add(outcome.work_units());
                stages.push(outcome);
            }
            Err(cause) => {
                return Err(RegionRebuildError::Stage {
                    failed: *stage,
                    cause,
                    completed: stages,
                    not_executed: REGION_REBUILD_STAGES[index..].to_vec(),
                });
            }
        }
    }
    let fingerprint = report_fingerprint(&stages, deferrals, work_units);
    let geometry = state.geometry_fingerprint();
    Ok(RegionRebuildReport {
        stages,
        deferrals,
        work_units,
        fingerprint,
        geometry,
    })
}

fn report_fingerprint(stages: &[StageOutcome], deferrals: SeamDeferrals, work_units: usize) -> u64 {
    let mut hash = fold_u64(FNV_OFFSET, u64::from(REGION_REBUILD_VERSION));
    for outcome in stages {
        hash = fold_u64(hash, outcome.stage.index() as u64);
        hash = fold_u64(hash, outcome.requested as u64);
        hash = fold_u64(hash, outcome.rebuilt as u64);
        hash = fold_u64(hash, outcome.skipped as u64);
        hash = fold_u64(hash, outcome.deferred as u64);
        hash = fold_u64(hash, outcome.work_units as u64);
    }
    hash = fold_u64(hash, deferrals.interior as u64);
    hash = fold_u64(hash, deferrals.unloaded as u64);
    hash = fold_u64(hash, deferrals.stale_rows as u64);
    fold_u64(hash, work_units as u64)
}
