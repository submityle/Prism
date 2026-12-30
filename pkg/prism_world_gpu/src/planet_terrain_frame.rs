//! Per-frame render plan for the planetary terrain tile cache.
//!
//! [`crate::planet_terrain_rhi`] owns the resident meshes and
//! [`crate::planet_terrain_render_graph`] lowers one already-decided tile list
//! into an executable pass. This module is the missing middle: given one frame's
//! camera, visibility candidates, resident draws, morph residency and budgets, it
//! decides *which* tiles a frame draws and then lowers exactly that set through
//! [`build_planet_terrain_render_graph`].
//!
//! The plan is pure CPU: it takes no device, allocates no GPU object, and cannot
//! mutate the mesh cache or the morph ledger because both are borrowed
//! immutably. That is what makes "a rejected frame changes nothing" a structural
//! property instead of a promise: every budget is validated before the graph is
//! asked to declare anything, and a rejected call returns [`Err`] while the
//! caller's caches are untouched.
//!
//! ## Selection rule
//!
//! Candidates are supplied in strictly ascending [`TileKey`] order and are
//! evaluated exactly once, in that order. A candidate is rejected by the first
//! rule it violates, and the counts are reported per rule in
//! [`PlanetTerrainFrameStats`]:
//!
//! 1. **Frustum** — the candidate's bounding sphere lies fully outside any one
//!    plane (`signed_distance(center) < -radius`), counted in
//!    [`PlanetTerrainFrameStats::culled_frustum`].
//! 2. **Distance** — the sphere's surface is farther than the candidate's own
//!    `max_distance`, counted in [`PlanetTerrainFrameStats::culled_distance`].
//! 3. **LOD** — the candidate is finer/costlier than the frame policy admits
//!    (`lod > max_lod` or `screen_error > max_screen_error`), counted in
//!    [`PlanetTerrainFrameStats::culled_lod`].
//! 4. **Occlusion** — the candidate's whole bounding sphere sits behind solid
//!    terrain, counted in [`PlanetTerrainFrameStats::culled_occlusion`]. The rule
//!    only runs when the caller supplies a
//!    [`crate::terrain_occlusion::TerrainOcclusionPyramid`] built for this
//!    frame's camera, and it culls on a proof only: one pyramid cell must contain
//!    the sphere's entire angular rectangle and must know that a declared solid
//!    body starts in front of the sphere's nearest point. Every uncertain answer
//!    keeps the tile, because a wrongly drawn tile costs one frame's pixels while
//!    a wrongly culled tile costs the world.
//!
//! Surviving candidates become the frame's selection, and the counters partition
//! the input exactly: `candidates == culled_frustum + culled_distance +
//! culled_lod + culled_occlusion + admitted`. [`PlanetTerrainFrameStats::admitted`]
//! is the selection rule's own count, which equals
//! [`PlanetTerrainFrameStats::draws`] unless the seam policy dropped tiles — then
//! `admitted == draws + dropped_tiles`. [`PlanetTerrainFrameStats::partitions`]
//! exposes that statement as executable code.
//!
//! The planet gate runs *before* the per-candidate rules: a planet fully behind
//! one frustum plane selects nothing at all, because no tile of it can contribute
//! a pixel. All three "nothing to draw" shapes therefore stay legal frames:
//!
//! * no candidates at all,
//! * candidates supplied but every one culled,
//! * the planet outside a single frustum plane.
//!
//! Each produces [`PlanetTerrainFrameOutcome::Empty`] and the pass-free graph the
//! lowering returns for an empty tile list — never an error.
//!
//! ## Morph seam linkage
//!
//! A tile that does not share its own LOD with a neighbour across an edge needs
//! the morph band that stitches the two levels together. For every selected tile
//! `T` and every [`TileEdge`], the band is required when
//! `T.neighbor(edge)` is *not* selected (so the seam is not an equal-LOD seam)
//! and `T.coarser_neighbor(edge)` *is* selected (so `T` is the finer side). The
//! requirement is [`TerrainLodMorphBandKey::new`]`(T, edge)`, and it must be
//! admitted by [`TerrainLodMorphResidency`] before this frame may draw `T`.
//!
//! A missing band is never dropped silently. [`PlanetTerrainSeamPolicy`] decides:
//!
//! * [`PlanetTerrainSeamPolicy::RequireResidency`] returns
//!   [`PlanetTerrainFrameOutcome::NeedResidency`] with the intended selection,
//!   the missing bands listed in [`PlanetTerrainFramePlan::missing_bands`], no
//!   graph, and zero commands. The caller prepares the bands and plans again.
//! * [`PlanetTerrainSeamPolicy::DropUnmorphedTiles`] drops every tile that still
//!   misses a band, reports
//!   [`PlanetTerrainFrameOutcome::Degraded`], and builds the graph over the rest.
//!   Dropping a tile can require a *new* band on its former neighbour, so the
//!   drop set is iterated to a fixed point rather than decided in one pass.
//!
//! ## Determinism
//!
//! No map iteration, no floating-point reordering, and no clock or device input
//! feed the result: the same input produces a field-for-field identical plan,
//! including [`PlanetTerrainFrameStats`]. `selection` is in ascending [`TileKey`]
//! order, which is exactly the order the lowering records, so the plan's own
//! ordering *is* the draw order.
//!
//! ## Device hierarchical Z
//!
//! [`plan_planet_terrain_frame_occluded`] consumes the host angular-space
//! pyramid. [`plan_planet_terrain_frame_with_hzb`] consumes the previous frame's
//! device chain instead, through a [`PlanetTerrainHzbFeed`], and keeps the host
//! pyramid as its fallback:
//!
//! * the chain is trusted only when it was rendered for `frame_index - 1` from
//!   exactly this camera ([`PlanetTerrainHzbFeed::is_fresh_for`]), because its
//!   cells are screen-space: a stale or differently-projected chain describes a
//!   different rectangle than the one being tested;
//! * a candidate the chain cannot answer for — stale chain, no rectangle for its
//!   tile, or a rectangle no reduction level can fold into few enough cells — is
//!   counted in [`PlanetTerrainHzbStats::degraded`] and then decided by the host
//!   prior, or kept when no host prior was supplied;
//! * an answered query is authoritative for that tile, so a frame never mixes a
//!   second opinion into one tile's decision.
//!
//! Both representations are conservative in the same direction — they cull only
//! on a depth proof — but their proofs differ, so the device path may keep a tile
//! the host prior would have culled. That is the documented direction: a kept
//! tile costs one frame's pixels, a wrongly culled tile costs the world.

use core::fmt;
use std::vec::Vec;

use prism_render_driver::{BufferId, Extent3d};
use prism_render_graph::RenderGraph;
use prism_world_terrain::{TileEdge, TileKey};

use crate::planet_terrain_hzb::{PlanetTerrainHzbFeed, PlanetTerrainHzbStats};
use crate::planet_terrain_render_graph::{
    build_planet_terrain_render_graph, planet_outside_frustum, planet_terrain_batch_plan,
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainGraphLimits,
    PlanetTerrainRenderGraphError, PlanetTerrainTargets, PlanetTerrainTileDraw,
};
use crate::planet_terrain_rhi::PlanetTerrainDrawRange;
use crate::terrain_lod_morph_residency::{TerrainLodMorphBandKey, TerrainLodMorphResidency};
use crate::terrain_occlusion::TerrainOcclusionPyramid;

/// One visibility candidate: a tile the caller believes may be visible.
///
/// The candidate carries everything the selection rule needs, so this module
/// never re-derives tile bounds, LOD levels or geometric error — those are
/// owned by the producer that walked the tile tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainFrameCandidate {
    /// Identity of the candidate tile. Candidates must be supplied in strictly
    /// ascending [`TileKey`] order.
    pub tile: TileKey,
    /// Bounding-sphere centre, in the same camera-relative space as the frustum.
    pub center: [f32; 3],
    /// Bounding-sphere radius. Must be finite and non-negative.
    pub radius: f32,
    /// LOD level of the resident mesh for this tile.
    pub lod: u8,
    /// Screen-space geometric error of that mesh, in pixels. Must be finite and
    /// non-negative.
    pub screen_error: f32,
    /// Distance up to which this tile's LOD is acceptable. Must be finite and
    /// non-negative.
    pub max_distance: f32,
}

impl PlanetTerrainFrameCandidate {
    /// Builds a candidate from its tile, its bounding sphere and its LOD facts.
    #[must_use]
    pub const fn new(
        tile: TileKey,
        center: [f32; 3],
        radius: f32,
        lod: u8,
        screen_error: f32,
        max_distance: f32,
    ) -> Self {
        Self {
            tile,
            center,
            radius,
            lod,
            screen_error,
            max_distance,
        }
    }
}

/// LOD admission thresholds shared by every candidate of one frame.
///
/// A candidate finer than the policy admits is culled as a LOD rejection rather
/// than silently drawn, so the frame's cost ceiling is enforced by the same
/// rule that enforces its quality target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainSelectionPolicy {
    /// Coarsest `lod` value the frame accepts (inclusive).
    pub max_lod: u8,
    /// Largest `screen_error` in pixels the frame accepts (inclusive).
    pub max_screen_error: f32,
}

impl PlanetTerrainSelectionPolicy {
    /// A policy that admits every LOD the ABI can express.
    pub const UNLIMITED: Self = Self {
        max_lod: u8::MAX,
        max_screen_error: f32::INFINITY,
    };

    /// Returns whether one candidate passes this policy's LOD thresholds.
    #[must_use]
    pub fn admits(&self, lod: u8, screen_error: f32) -> bool {
        lod <= self.max_lod && screen_error <= self.max_screen_error
    }
}

impl Default for PlanetTerrainSelectionPolicy {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Per-frame budgets for one terrain frame plan.
///
/// Every field is a hard limit: a frame that needs more is rejected before the
/// executable graph is asked to declare anything, and the caller's caches are
/// left byte-identical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainFrameLimits {
    /// Maximum candidates the planner may evaluate this frame. Zero admits an
    /// empty frame only.
    pub max_selection_work: usize,
    /// Maximum tiles the plan may draw. Zero is rejected: it can never satisfy a
    /// visible frame and would hide a configuration mistake.
    pub max_draws: usize,
    /// Maximum distinct tile buffers the plan may bind. Zero is rejected: a
    /// visible frame always binds at least one vertex and one index buffer.
    ///
    /// A pooled frame binds each physical buffer once no matter how many tiles it
    /// serves, so this ceiling prices the pool rather than the tile count.
    pub max_unique_buffers: usize,
    /// Maximum indirect argument records the plan may need. Zero is rejected: the
    /// ceiling must admit at least one batched tile, and a caller that never
    /// records indirectly still pays nothing for it.
    pub max_indirect_records: usize,
    /// Maximum combined imported buffer bytes (frame uniforms plus visible tile
    /// data), matching the lowering's own accounting.
    pub max_buffer_bytes: u64,
    /// Maximum resident morph-band bytes the frame's seams may require.
    pub max_morph_bytes: u64,
    /// Maximum occlusion queries the selection rule may spend. Zero disables the
    /// occlusion rule by rejecting the first query, which is the fail-closed
    /// answer to "an occluder pyramid was supplied but nothing may test it".
    pub max_occlusion_queries: usize,
}

impl PlanetTerrainFrameLimits {
    /// Default budget: 65536 candidates, 4096 draws, 8192 distinct buffers, 4096
    /// indirect records, 512 MiB of buffers, 64 MiB of morph bands and 262144
    /// occlusion queries.
    ///
    /// The buffer and record ceilings default to twice and once the draw ceiling:
    /// a fully unpooled frame binds two buffers per tile, so the defaults never
    /// reject a frame the draw ceiling admits.
    pub const DEFAULT: Self = Self {
        max_selection_work: 1 << 16,
        max_draws: 4096,
        max_unique_buffers: 8192,
        max_indirect_records: 4096,
        max_buffer_bytes: 512 * 1024 * 1024,
        max_morph_bytes: 64 * 1024 * 1024,
        max_occlusion_queries: 1 << 18,
    };
}

impl Default for PlanetTerrainFrameLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What a frame does when a required morph band is not resident.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanetTerrainSeamPolicy {
    /// Report the frame as [`PlanetTerrainFrameOutcome::NeedResidency`] and draw
    /// nothing until the caller admits the missing bands.
    RequireResidency,
    /// Drop the tiles whose seams cannot be morphed and draw the rest as
    /// [`PlanetTerrainFrameOutcome::Degraded`]. A dropped tile is reported, never
    /// passed through with a silently missing band.
    DropUnmorphedTiles,
}

/// What one plan produces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanetTerrainFrameOutcome {
    /// The selection is complete and a recordable graph was produced.
    Planned,
    /// Nothing is visible: no candidates, every candidate culled, or the whole
    /// planet outside one frustum plane. The graph is present and pass-free.
    Empty,
    /// Some tiles were dropped because their morph seams are not resident. The
    /// graph is present and draws the survivors.
    Degraded,
    /// Morph residency is short of the bands this frame needs and the seam
    /// policy refused to degrade. No graph was produced.
    NeedResidency,
}

/// One selected tile, resolved against the mesh cache.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanetTerrainSelectedTile {
    /// Tile identity.
    pub tile: TileKey,
    /// LOD level the candidate declared.
    pub lod: u8,
    /// Screen-space geometric error of the resident mesh, in pixels.
    ///
    /// Carried as `f32` bits so selections compare deterministically.
    pub screen_error: f32,
    /// Surface distance from the camera to the tile's bounding sphere.
    pub surface_distance: f32,
    /// Exact draw range of the resident mesh.
    pub range: PlanetTerrainDrawRange,
    /// Imported vertex plus index bytes contributed by this tile.
    pub buffer_bytes: u64,
}

/// Counters describing how the plan was reached.
///
/// Every rejection has its own field, so a caller can tell "the camera sees
/// nothing" from "the LOD policy refused the frame" and from "the seam budget
/// was short" without reproducing the decision.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PlanetTerrainFrameStats {
    /// Candidates supplied.
    pub candidates: usize,
    /// Candidate evaluations performed. Every supplied candidate is evaluated
    /// exactly once, so this equals [`Self::candidates`]; seam work is separately
    /// bounded by four edges per draw.
    pub selection_work: usize,
    /// Candidates rejected by the frustum test.
    pub culled_frustum: usize,
    /// Candidates rejected by their own distance threshold.
    pub culled_distance: usize,
    /// Candidates rejected by the frame's LOD thresholds.
    pub culled_lod: usize,
    /// Candidates rejected by the occlusion rule.
    pub culled_occlusion: usize,
    /// Occluder bodies the supplied pyramid was built from; zero without one.
    pub occluders: usize,
    /// Occlusion queries the selection rule spent.
    ///
    /// One unit is charged per candidate that reaches the occlusion rule,
    /// whichever source answers it: the host prior, the device chain, or the
    /// fallback from the chain to the prior. A device query that the chain cannot
    /// answer still costs its unit, so a frame cannot buy extra device work by
    /// degrading.
    pub occlusion_queries: usize,
    /// What the device hierarchical Z chain contributed to this frame.
    ///
    /// All zero on a frame planned without a device chain. A frame with a chain
    /// reports how many tiles it asked about, how many of those it answered, how
    /// many it proved hidden, how many fell back to the host prior, and the finest
    /// level that produced a proof.
    pub hzb: PlanetTerrainHzbStats,
    /// Candidates admitted by the selection rule, before the seam policy ran.
    pub admitted: usize,
    /// Whether the whole planet was rejected by one frustum plane. When set, no
    /// candidate was culled individually.
    pub planet_culled: bool,
    /// Tiles the plan selects; equals `selection.len()`.
    pub draws: usize,
    /// Distinct morph bands the selection requires.
    pub morph_bands: usize,
    /// Resident morph-band bytes the selection requires.
    pub morph_bytes: u64,
    /// Required morph bands that are not resident.
    pub missing_bands: usize,
    /// Tiles dropped because their seam bands are not resident.
    pub dropped_tiles: usize,
    /// Imported buffer bytes the selection contributes, frame uniforms included.
    ///
    /// Each distinct physical buffer is counted once, so tiles sharing a pool pay
    /// for the pool rather than for every slice of it.
    pub buffer_bytes: u64,
    /// Distinct buffers the produced graph binds.
    pub batch_groups: usize,
    /// Indirect argument records the selection would need if it were recorded
    /// indirectly; zero when no group has two tiles.
    pub indirect_records: usize,
    /// Render commands the produced graph records: zero without a graph, and
    /// otherwise the lowering's exact batched stream `2 + 2 * batch_groups +
    /// draws`.
    ///
    /// A frame whose tiles share no buffers has one group per tile, so the stream
    /// is exactly the per-tile `2 + 3 * draws` and batching is invisible.
    pub command_count: usize,
}

impl PlanetTerrainFrameStats {
    /// Returns how many candidates the per-candidate rules rejected in total.
    #[must_use]
    pub const fn rejected(&self) -> usize {
        self.culled_frustum + self.culled_distance + self.culled_lod + self.culled_occlusion
    }

    /// Returns whether the counters partition the candidates.
    ///
    /// Every candidate is either rejected by exactly one rule or admitted, so
    /// `candidates == rejected() + admitted`. A frame the planet gate
    /// short-circuited counts nothing on purpose and is reported separately by
    /// [`Self::planet_culled`], which is the only state that does not partition.
    #[must_use]
    pub const fn partitions(&self) -> bool {
        self.planet_culled || self.candidates == self.rejected() + self.admitted
    }
}

/// Why a plan was rejected.
///
/// A rejected plan has no output and does not touch the mesh cache or the morph
/// ledger; every variant describes a limit or a malformed input, nothing that a
/// later frame could have observed.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanetTerrainFrameError {
    /// The draw budget is zero, so no frame could ever be planned.
    DegenerateDrawBudget {
        /// Configured draw budget.
        max_draws: usize,
    },
    /// The candidate list exceeds the selection work budget.
    SelectionWorkExceeded {
        /// Candidates supplied.
        candidates: usize,
        /// Configured work budget.
        limit: usize,
    },
    /// Candidates were supplied out of strictly ascending [`TileKey`] order.
    UnsortedCandidates {
        /// Position of the first out-of-order candidate.
        index: usize,
    },
    /// The same tile was offered twice.
    DuplicateCandidate {
        /// Repeated tile.
        tile: TileKey,
    },
    /// A candidate carries a non-finite or negative value.
    InvalidCandidate {
        /// Offending candidate tile.
        tile: TileKey,
    },
    /// The camera position is not finite.
    InvalidCamera {
        /// Camera position supplied by the caller.
        camera: [f32; 3],
    },
    /// The selection exceeds the draw budget.
    DrawBudgetExceeded {
        /// Selected draws.
        draws: usize,
        /// Configured draw budget.
        limit: usize,
    },
    /// Resident draws were supplied out of strictly ascending [`TileKey`] order.
    UnsortedResident {
        /// Position of the first out-of-order draw.
        index: usize,
    },
    /// The same resident tile was supplied twice.
    DuplicateResident {
        /// Repeated tile.
        tile: TileKey,
    },
    /// A selected tile has no resident mesh to draw.
    MissingResidentTile {
        /// Tile the selection needs.
        tile: TileKey,
    },
    /// The selection exceeds the imported buffer budget.
    BufferBudgetExceeded {
        /// Required bytes.
        bytes: u64,
        /// Configured budget.
        limit: u64,
    },
    /// The selection's morph seams exceed the morph byte budget.
    MorphBudgetExceeded {
        /// Required bytes.
        bytes: u64,
        /// Configured budget.
        limit: u64,
    },
    /// A bounded allocation failed while assembling the plan.
    AllocationFailed,
    /// The occlusion rule spent more queries than the frame budget allows.
    OcclusionQueryBudgetExceeded {
        /// Queries spent.
        queries: usize,
        /// Configured query budget.
        limit: usize,
    },
    /// The supplied occlusion pyramid was built for a different camera.
    OcclusionCameraMismatch {
        /// Camera the pyramid was built for.
        pyramid: [f32; 3],
        /// Camera supplied by the caller.
        camera: [f32; 3],
    },
    /// Device HZB tile rectangles were supplied out of ascending [`TileKey`] order.
    UnsortedHzbTiles {
        /// Position of the first out-of-order rectangle.
        index: usize,
    },
    /// The same device HZB tile rectangle was supplied twice.
    DuplicateHzbTile {
        /// Repeated tile.
        tile: TileKey,
    },
    /// A device HZB tile rectangle or its near depth is malformed.
    InvalidHzbTile {
        /// Offending tile.
        tile: TileKey,
    },
    /// The underlying graph lowering rejected the selected frame.
    Graph(PlanetTerrainRenderGraphError),
}

impl fmt::Display for PlanetTerrainFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegenerateDrawBudget { max_draws } => write!(
                f,
                "planet terrain frame draw budget of {max_draws} can never satisfy a visible frame"
            ),
            Self::SelectionWorkExceeded { candidates, limit } => write!(
                f,
                "planet terrain frame evaluates {candidates} candidates but the selection work budget is {limit}"
            ),
            Self::UnsortedCandidates { index } => write!(
                f,
                "planet terrain frame candidate {index} breaks strictly ascending tile order"
            ),
            Self::DuplicateCandidate { tile } => {
                write!(f, "planet terrain frame candidate {tile:?} was supplied twice")
            }
            Self::InvalidCandidate { tile } => write!(
                f,
                "planet terrain frame candidate {tile:?} has a non-finite or negative value"
            ),
            Self::InvalidCamera { camera } => write!(
                f,
                "planet terrain frame camera {camera:?} must be finite"
            ),
            Self::DrawBudgetExceeded { draws, limit } => write!(
                f,
                "planet terrain frame selects {draws} tiles but the draw budget is {limit}"
            ),
            Self::UnsortedResident { index } => write!(
                f,
                "planet terrain frame resident draw {index} breaks strictly ascending tile order"
            ),
            Self::DuplicateResident { tile } => {
                write!(f, "planet terrain frame resident tile {tile:?} was supplied twice")
            }
            Self::MissingResidentTile { tile } => write!(
                f,
                "planet terrain frame selects {tile:?} but no resident mesh was supplied for it"
            ),
            Self::BufferBudgetExceeded { bytes, limit } => write!(
                f,
                "planet terrain frame selection imports {bytes} buffer bytes but the budget is {limit}"
            ),
            Self::MorphBudgetExceeded { bytes, limit } => write!(
                f,
                "planet terrain frame selection needs {bytes} morph-band bytes but the budget is {limit}"
            ),
            Self::AllocationFailed => {
                write!(f, "planet terrain frame plan allocation failed")
            }
            Self::OcclusionQueryBudgetExceeded { queries, limit } => write!(
                f,
                "planet terrain frame spends {queries} occlusion queries but the query budget is {limit}"
            ),
            Self::OcclusionCameraMismatch { pyramid, camera } => write!(
                f,
                "planet terrain frame occlusion pyramid was built for camera {pyramid:?} but the frame camera is {camera:?}"
            ),
            Self::UnsortedHzbTiles { index } => write!(
                f,
                "planet terrain frame device HZB rectangle {index} breaks strictly ascending tile order"
            ),
            Self::DuplicateHzbTile { tile } => {
                write!(f, "planet terrain frame device HZB tile {tile:?} was supplied twice")
            }
            Self::InvalidHzbTile { tile } => write!(
                f,
                "planet terrain frame device HZB tile {tile:?} has a reversed rectangle or a non-finite near depth"
            ),
            Self::Graph(error) => {
                write!(f, "planet terrain frame graph lowering failed: {error}")
            }
        }
    }
}

impl std::error::Error for PlanetTerrainFrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PlanetTerrainRenderGraphError> for PlanetTerrainFrameError {
    fn from(error: PlanetTerrainRenderGraphError) -> Self {
        Self::Graph(error)
    }
}

/// One frame's inputs: everything the plan needs and nothing it may mutate.
///
/// The targets and stage are passed through to the lowering unchanged; the
/// resident draws are built by the caller with
/// [`PlanetTerrainTileDraw::from_cache_tile`], so the plan reuses the cache's own
/// ranges instead of recomputing them.
#[derive(Clone, Debug)]
pub struct PlanetTerrainFramePlanInput<'a> {
    /// Render target extent for the produced graph.
    pub extent: Extent3d,
    /// Imported colour and depth targets for the produced graph.
    pub targets: PlanetTerrainTargets,
    /// Pipeline and bind group every tile draw uses.
    pub stage: PlanetTerrainDrawStage,
    /// Camera uniforms, planet bounds and frustum planes.
    pub frame: PlanetTerrainFrame,
    /// Camera position used for the surface-distance rule.
    pub camera: [f32; 3],
    /// Visibility candidates, strictly ascending by [`TileKey`].
    pub candidates: &'a [PlanetTerrainFrameCandidate],
    /// Resident tile draws, strictly ascending by [`TileKey`].
    pub resident: &'a [PlanetTerrainTileDraw],
    /// LOD admission thresholds.
    pub selection: PlanetTerrainSelectionPolicy,
    /// Hard per-frame budgets.
    pub limits: PlanetTerrainFrameLimits,
    /// What to do when a seam band is not resident.
    pub seam: PlanetTerrainSeamPolicy,
}

/// One frame's decided plan.
///
/// `graph` is the only thing a renderer records, but it is deliberately `None`
/// exactly when the plan refuses to draw
/// ([`PlanetTerrainFrameOutcome::NeedResidency`]); every other outcome carries a
/// graph, including the pass-free one for an empty frame.
pub struct PlanetTerrainFramePlan {
    /// How the plan concluded.
    pub outcome: PlanetTerrainFrameOutcome,
    /// Selected tiles in ascending [`TileKey`] order, which is the draw order.
    pub selection: Vec<PlanetTerrainSelectedTile>,
    /// Recordable graph for this frame, absent only for `NeedResidency`.
    pub graph: Option<RenderGraph>,
    /// Required morph bands that are not resident, ascending by owner then edge.
    pub missing_bands: Vec<TerrainLodMorphBandKey>,
    /// Tiles dropped by [`PlanetTerrainSeamPolicy::DropUnmorphedTiles`].
    pub dropped_tiles: Vec<TileKey>,
    /// Counters describing how the plan was reached.
    pub stats: PlanetTerrainFrameStats,
}

impl fmt::Debug for PlanetTerrainFramePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanetTerrainFramePlan")
            .field("outcome", &self.outcome)
            .field("selection", &self.selection)
            .field("passes", &self.graph.as_ref().map(RenderGraph::pass_count))
            .field("missing_bands", &self.missing_bands)
            .field("dropped_tiles", &self.dropped_tiles)
            .field("stats", &self.stats)
            .finish()
    }
}

/// Plans one planetary terrain frame and lowers it into a render graph.
///
/// The graph is returned record-only, exactly as the lowering returns it: the
/// caller records it with the device table that owns every imported id and keeps
/// the native resources alive until submission completes.
///
/// # Errors
/// Returns [`PlanetTerrainFrameError`] without touching the mesh cache, the morph
/// ledger, or the caller's targets when the camera or a candidate is malformed,
/// the candidate or resident list is unsorted or duplicated, a selected tile has
/// no resident mesh, or the selection work, draw, buffer or morph budget is
/// exceeded. The empty frame shapes are *not* errors: they produce a pass-free
/// graph.
pub fn plan_planet_terrain_frame(
    input: &PlanetTerrainFramePlanInput<'_>,
    residency: &TerrainLodMorphResidency,
) -> Result<PlanetTerrainFramePlan, PlanetTerrainFrameError> {
    plan_frame(input, residency, OcclusionSource::None)
}

/// Plans one planetary terrain frame with the occlusion rule enabled.
///
/// `occlusion` is the occluder pyramid for this frame, built with
/// [`crate::terrain_occlusion::TerrainOcclusionPyramid::build`] from the solid
/// bodies of the terrain itself. Passing `None` is exactly
/// [`plan_planet_terrain_frame`].
///
/// # Errors
/// Every error of [`plan_planet_terrain_frame`], plus
/// [`PlanetTerrainFrameError::OcclusionCameraMismatch`] when the pyramid was
/// built for a different camera than [`PlanetTerrainFramePlanInput::camera`], and
/// [`PlanetTerrainFrameError::OcclusionQueryBudgetExceeded`] when the frame needs
/// more queries than [`PlanetTerrainFrameLimits::max_occlusion_queries`].
///
/// A pyramid aimed at another viewpoint would cull tiles that are visible from
/// this one, so a stale pyramid is a rejected frame rather than a degraded one.
pub fn plan_planet_terrain_frame_occluded(
    input: &PlanetTerrainFramePlanInput<'_>,
    residency: &TerrainLodMorphResidency,
    occlusion: Option<&TerrainOcclusionPyramid>,
) -> Result<PlanetTerrainFramePlan, PlanetTerrainFrameError> {
    plan_frame(
        input,
        residency,
        occlusion.map_or(OcclusionSource::None, OcclusionSource::Host),
    )
}

/// Plans one planetary terrain frame against the previous frame's device chain.
///
/// `frame_index` is the frame being planned, and `hzb` is the chain that frame
/// `frame_index - 1` rendered, read back with
/// [`crate::terrain_hzb::GpuTerrainHzbChain::readback`] and rebuilt with
/// [`crate::terrain_hzb::TerrainHzbChain::from_words`]. The per-tile occlusion
/// decision then comes from that chain, and the host angular-space pyramid in
/// [`PlanetTerrainHzbFeed::host`] answers whenever the chain cannot.
///
/// Passing `None` is exactly [`plan_planet_terrain_frame`]; passing a feed with
/// no host prior differs from [`plan_planet_terrain_frame_occluded`] only in that
/// a tile the chain cannot answer for is kept instead of culled.
///
/// # Errors
/// Every error of [`plan_planet_terrain_frame`], plus
/// [`PlanetTerrainFrameError::OcclusionCameraMismatch`] when the feed's host prior
/// was built for a different camera than [`PlanetTerrainFramePlanInput::camera`],
/// [`PlanetTerrainFrameError::UnsortedHzbTiles`],
/// [`PlanetTerrainFrameError::DuplicateHzbTile`] and
/// [`PlanetTerrainFrameError::InvalidHzbTile`] for a malformed feed, and
/// [`PlanetTerrainFrameError::OcclusionQueryBudgetExceeded`] when the frame needs
/// more queries than [`PlanetTerrainFrameLimits::max_occlusion_queries`].
///
/// A chain rendered for another frame or another camera is **not** an error: it
/// is stale evidence, so every candidate it cannot answer for is counted in
/// [`PlanetTerrainHzbStats::degraded`] and decided by the host prior.
pub fn plan_planet_terrain_frame_with_hzb<'a>(
    input: &PlanetTerrainFramePlanInput<'_>,
    residency: &TerrainLodMorphResidency,
    frame_index: u64,
    hzb: Option<&'a PlanetTerrainHzbFeed<'a>>,
) -> Result<PlanetTerrainFramePlan, PlanetTerrainFrameError> {
    plan_frame(
        input,
        residency,
        hzb.map_or(OcclusionSource::None, |feed| OcclusionSource::Device {
            feed,
            frame_index,
        }),
    )
}

/// Where a frame's occlusion evidence comes from.
#[derive(Clone, Copy)]
enum OcclusionSource<'a> {
    /// The occlusion rule does not run.
    None,
    /// The host angular-space pyramid, built for this frame's camera.
    Host(&'a TerrainOcclusionPyramid),
    /// The previous frame's device chain, with the host prior as its fallback.
    Device {
        /// The chain, its scale, its rectangles and its host prior.
        feed: &'a PlanetTerrainHzbFeed<'a>,
        /// The frame being planned, which the chain must be exactly one behind.
        frame_index: u64,
    },
}

impl OcclusionSource<'_> {
    /// Whether the occlusion rule runs at all.
    const fn is_enabled(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Occluder bodies the frame's host prior was built from, if any.
    fn occluders(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Host(pyramid) => pyramid.occluders(),
            Self::Device { feed, .. } => feed.host.map_or(0, |host| host.occluders()),
        }
    }

    /// The host pyramid this source can fall back to.
    fn host_prior(&self) -> Option<&TerrainOcclusionPyramid> {
        match self {
            Self::None => None,
            Self::Host(pyramid) => Some(*pyramid),
            Self::Device { feed, .. } => feed.host,
        }
    }
}

fn plan_frame(
    input: &PlanetTerrainFramePlanInput<'_>,
    residency: &TerrainLodMorphResidency,
    occlusion: OcclusionSource<'_>,
) -> Result<PlanetTerrainFramePlan, PlanetTerrainFrameError> {
    let limits = input.limits;
    if limits.max_draws == 0 {
        return Err(PlanetTerrainFrameError::DegenerateDrawBudget {
            max_draws: limits.max_draws,
        });
    }
    if input.candidates.len() > limits.max_selection_work {
        return Err(PlanetTerrainFrameError::SelectionWorkExceeded {
            candidates: input.candidates.len(),
            limit: limits.max_selection_work,
        });
    }
    if !input.camera.iter().all(|axis| axis.is_finite()) {
        return Err(PlanetTerrainFrameError::InvalidCamera {
            camera: input.camera,
        });
    }
    // A pyramid aimed at another viewpoint would cull tiles that are visible
    // from this one, so a stale pyramid is a rejected frame, not a degraded one.
    // A device chain is held to the same camera, but a mismatch there is expected
    // staleness rather than a contradiction: it degrades instead of rejecting.
    match &occlusion {
        OcclusionSource::None => {}
        OcclusionSource::Host(pyramid) => validate_pyramid_camera(pyramid, input.camera)?,
        OcclusionSource::Device { feed, .. } => {
            if let Some(host) = feed.host {
                validate_pyramid_camera(host, input.camera)?;
            }
            validate_hzb_feed(feed)?;
        }
    }
    validate_candidates(input.candidates)?;
    validate_resident(input.resident)?;

    let mut stats = PlanetTerrainFrameStats {
        candidates: input.candidates.len(),
        selection_work: input.candidates.len(),
        occluders: occlusion.occluders(),
        ..PlanetTerrainFrameStats::default()
    };

    // The planet gate runs first: a planet fully behind one plane contributes no
    // pixels, so no per-tile rule can change the outcome and every candidate is
    // left uncounted on purpose.
    if planet_outside_frustum(&input.frame.bounds, &input.frame.frustum) {
        stats.planet_culled = true;
        return empty_plan(input, stats);
    }

    let intended = select(input, &occlusion, &mut stats)?;
    let intended_draws = intended.len();
    if intended_draws > limits.max_draws {
        return Err(PlanetTerrainFrameError::DrawBudgetExceeded {
            draws: intended_draws,
            limit: limits.max_draws,
        });
    }

    let selection = resolve_resident(input, intended)?;
    let (selection, missing, dropped, bands) = resolve_seams(input, residency, selection);
    stats.morph_bands = bands.len();
    stats.morph_bytes = bands
        .iter()
        .filter_map(|band| residency.band(*band))
        .fold(0_u64, |total, band| total.saturating_add(band.bytes()));
    stats.missing_bands = missing.len();
    stats.dropped_tiles = dropped.len();

    if !missing.is_empty() {
        // Only `RequireResidency` can reach this branch: the drop policy iterates
        // until no tile misses a band.
        stats.draws = selection.len();
        stats.buffer_bytes = 0;
        stats.command_count = 0;
        return Ok(PlanetTerrainFramePlan {
            outcome: PlanetTerrainFrameOutcome::NeedResidency,
            selection,
            graph: None,
            missing_bands: missing,
            dropped_tiles: dropped,
            stats,
        });
    }

    if stats.morph_bytes > limits.max_morph_bytes {
        return Err(PlanetTerrainFrameError::MorphBudgetExceeded {
            bytes: stats.morph_bytes,
            limit: limits.max_morph_bytes,
        });
    }

    let draws = resident_draws(input.resident, &selection)?;
    // An empty selection imports nothing, so the graph it lowers to declares no
    // pass and owns no bytes: pricing the two frame uniforms here would report a
    // cost the graph never pays.
    let buffer_bytes = if draws.is_empty() {
        0
    } else {
        planned_bytes(&input.frame, &draws)?
    };
    if buffer_bytes > limits.max_buffer_bytes {
        return Err(PlanetTerrainFrameError::BufferBudgetExceeded {
            bytes: buffer_bytes,
            limit: limits.max_buffer_bytes,
        });
    }
    stats.draws = selection.len();
    stats.buffer_bytes = buffer_bytes;

    let batch = planet_terrain_batch_plan(&draws)?;
    stats.batch_groups = batch.groups;
    stats.indirect_records = batch.indirect_records;
    let graph = build_planet_terrain_render_graph(
        input.extent,
        input.targets.clone(),
        input.stage,
        input.frame,
        &draws,
        PlanetTerrainGraphLimits {
            max_draws: limits.max_draws,
            max_unique_buffers: limits.max_unique_buffers,
            max_indirect_records: limits.max_indirect_records,
            max_buffer_bytes: limits.max_buffer_bytes,
        },
    )?;
    stats.command_count = if graph.pass_count() == 0 {
        0
    } else {
        batch.command_count
    };
    let outcome = if dropped.is_empty() {
        if selection.is_empty() {
            PlanetTerrainFrameOutcome::Empty
        } else {
            PlanetTerrainFrameOutcome::Planned
        }
    } else {
        PlanetTerrainFrameOutcome::Degraded
    };
    Ok(PlanetTerrainFramePlan {
        outcome,
        selection,
        graph: Some(graph),
        missing_bands: Vec::new(),
        dropped_tiles: dropped,
        stats,
    })
}

/// Builds the pass-free plan for a frame with nothing visible.
///
/// The empty tile list is still lowered through
/// [`build_planet_terrain_render_graph`], so an empty frame validates the extent
/// and targets exactly like a full one and produces the same pass-free graph the
/// lowering defines — there is no second "nothing to draw" path here.
fn empty_plan(
    input: &PlanetTerrainFramePlanInput<'_>,
    stats: PlanetTerrainFrameStats,
) -> Result<PlanetTerrainFramePlan, PlanetTerrainFrameError> {
    let graph = build_planet_terrain_render_graph(
        input.extent,
        input.targets.clone(),
        input.stage,
        input.frame,
        &[],
        PlanetTerrainGraphLimits {
            max_draws: input.limits.max_draws,
            max_unique_buffers: input.limits.max_unique_buffers,
            max_indirect_records: input.limits.max_indirect_records,
            max_buffer_bytes: input.limits.max_buffer_bytes,
        },
    )?;
    Ok(PlanetTerrainFramePlan {
        outcome: PlanetTerrainFrameOutcome::Empty,
        selection: Vec::new(),
        graph: Some(graph),
        missing_bands: Vec::new(),
        dropped_tiles: Vec::new(),
        stats,
    })
}

/// Why the host selection rejects a candidate.
///
/// These are the three rules that depend on nothing but the frame, the camera
/// and the policy, so they are the ones a GPU cull can be compared against
/// directly. Occlusion is evaluated after them, by whichever representation the
/// caller has.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanetTerrainRejection {
    /// The bounding sphere lies entirely outside one frustum plane.
    Frustum,
    /// The candidate's surface distance exceeds its own limit.
    Distance,
    /// The candidate's level of detail or screen error is outside the policy.
    Lod,
}

/// Applies the three static host selection rules to one candidate.
///
/// This is the single definition of the host rule: [`select`] calls it, and the
/// GPU cull's consistency tests compare against it, so the two cannot drift
/// apart without a test noticing. Returns `None` when the candidate survives
/// every rule evaluated here.
#[must_use]
pub fn planet_terrain_candidate_verdict(
    frame: &PlanetTerrainFrame,
    camera: [f32; 3],
    policy: &PlanetTerrainSelectionPolicy,
    candidate: &PlanetTerrainFrameCandidate,
) -> Option<PlanetTerrainRejection> {
    if culled_by_frustum(candidate, frame) {
        return Some(PlanetTerrainRejection::Frustum);
    }
    let distance_squared = squared_distance(candidate.center, camera);
    let surface_distance = surface_distance(distance_squared, candidate.radius);
    if exceeds_distance(surface_distance, candidate.max_distance) {
        return Some(PlanetTerrainRejection::Distance);
    }
    if !policy.admits(candidate.lod, candidate.screen_error) {
        return Some(PlanetTerrainRejection::Lod);
    }
    None
}

/// Applies the per-candidate selection rule, returning the admitted tiles.
fn select(
    input: &PlanetTerrainFramePlanInput<'_>,
    occlusion: &OcclusionSource<'_>,
    stats: &mut PlanetTerrainFrameStats,
) -> Result<Vec<PlanetTerrainSelectedTile>, PlanetTerrainFrameError> {
    let mut selection = Vec::new();
    selection
        .try_reserve_exact(input.candidates.len())
        .map_err(|_| PlanetTerrainFrameError::AllocationFailed)?;
    for candidate in input.candidates {
        match planet_terrain_candidate_verdict(
            &input.frame,
            input.camera,
            &input.selection,
            candidate,
        ) {
            Some(PlanetTerrainRejection::Frustum) => {
                stats.culled_frustum += 1;
                continue;
            }
            Some(PlanetTerrainRejection::Distance) => {
                stats.culled_distance += 1;
                continue;
            }
            Some(PlanetTerrainRejection::Lod) => {
                stats.culled_lod += 1;
                continue;
            }
            None => {}
        }
        let distance_squared = squared_distance(candidate.center, input.camera);
        let surface_distance = surface_distance(distance_squared, candidate.radius);
        if occlusion.is_enabled() {
            // The source itself is the budget's first consumer: charging before
            // the lookup keeps "zero queries" a hard refusal. One unit is charged
            // per candidate rather than per lookup, so a degraded candidate cannot
            // buy a second query for free.
            stats.occlusion_queries += 1;
            if stats.occlusion_queries > input.limits.max_occlusion_queries {
                return Err(PlanetTerrainFrameError::OcclusionQueryBudgetExceeded {
                    queries: stats.occlusion_queries,
                    limit: input.limits.max_occlusion_queries,
                });
            }
            if occluded(occlusion, input.camera, candidate, stats) {
                stats.culled_occlusion += 1;
                continue;
            }
        }
        stats.admitted += 1;
        selection.push(PlanetTerrainSelectedTile {
            tile: candidate.tile,
            lod: candidate.lod,
            screen_error: candidate.screen_error,
            surface_distance,
            range: PlanetTerrainDrawRange {
                key: candidate.tile,
                indices: 0..0,
                vertices: 0..0,
                bytes: 0,
            },
            buffer_bytes: 0,
        });
    }
    Ok(selection)
}

/// Rejects an occlusion pyramid built for a camera other than this frame's.
fn validate_pyramid_camera(
    pyramid: &TerrainOcclusionPyramid,
    camera: [f32; 3],
) -> Result<(), PlanetTerrainFrameError> {
    if pyramid.camera() == camera {
        Ok(())
    } else {
        Err(PlanetTerrainFrameError::OcclusionCameraMismatch {
            pyramid: pyramid.camera(),
            camera,
        })
    }
}

/// Rejects a device feed whose rectangles cannot be searched or trusted.
///
/// The order is what makes [`PlanetTerrainHzbFeed::tile`] a binary search, so a
/// feed that breaks it is a caller bug and never evidence: an out-of-order list
/// would silently miss rectangles and turn a "no answer" into a wrong one.
fn validate_hzb_feed(feed: &PlanetTerrainHzbFeed<'_>) -> Result<(), PlanetTerrainFrameError> {
    let mut previous: Option<TileKey> = None;
    for (index, query) in feed.tiles.iter().enumerate() {
        if !query.is_well_formed() {
            return Err(PlanetTerrainFrameError::InvalidHzbTile { tile: query.tile });
        }
        if let Some(last) = previous {
            if last == query.tile {
                return Err(PlanetTerrainFrameError::DuplicateHzbTile { tile: query.tile });
            }
            if last > query.tile {
                return Err(PlanetTerrainFrameError::UnsortedHzbTiles { index });
            }
        }
        previous = Some(query.tile);
    }
    Ok(())
}

/// Returns whether this frame's occlusion source proves `candidate` hidden.
///
/// The host path is the free function the pyramid supplies; the device path adds
/// the audit counters and the fallback, so a caller can always tell from the plan
/// which evidence decided a tile.
fn occluded(
    source: &OcclusionSource<'_>,
    camera: [f32; 3],
    candidate: &PlanetTerrainFrameCandidate,
    stats: &mut PlanetTerrainFrameStats,
) -> bool {
    let OcclusionSource::Device { feed, frame_index } = *source else {
        return host_prior_occludes(source.host_prior(), candidate);
    };
    device_occludes(feed, frame_index, camera, candidate, stats)
}

/// Returns whether the host prior, when present, proves `candidate` hidden.
fn host_prior_occludes(
    prior: Option<&TerrainOcclusionPyramid>,
    candidate: &PlanetTerrainFrameCandidate,
) -> bool {
    prior.is_some_and(|pyramid| {
        pyramid
            .occludes(candidate.center, candidate.radius)
            .occluded
    })
}

/// Returns whether the device chain proves `candidate` hidden, auditing the path.
///
/// A stale chain, a tile with no rectangle and a rectangle no level can fold are
/// all "the chain cannot answer", which is the only case that consults the host
/// prior and the only case counted as degraded.
fn device_occludes(
    feed: &PlanetTerrainHzbFeed<'_>,
    frame_index: u64,
    camera: [f32; 3],
    candidate: &PlanetTerrainFrameCandidate,
    stats: &mut PlanetTerrainFrameStats,
) -> bool {
    if !feed.is_fresh_for(frame_index, camera) {
        stats.hzb.degraded += 1;
        return host_prior_occludes(feed.host, candidate);
    }
    let Some(query) = feed.tile(candidate.tile) else {
        stats.hzb.degraded += 1;
        return host_prior_occludes(feed.host, candidate);
    };
    stats.hzb.queries += 1;
    let near_depth = feed.depth.depth_word(query.nearest_meters);
    let verdict = feed.chain.occludes(query.min, query.max, near_depth);
    let Some(level) = verdict.level else {
        stats.hzb.degraded += 1;
        return host_prior_occludes(feed.host, candidate);
    };
    stats.hzb.answered += 1;
    if !verdict.occluded {
        return false;
    }
    stats.hzb.occluded += 1;
    stats.hzb.level = Some(stats.hzb.level.map_or(level, |used| used.min(level)));
    true
}

/// Attaches the resident draw range and byte cost of every selected tile.
fn resolve_resident(
    input: &PlanetTerrainFramePlanInput<'_>,
    selection: Vec<PlanetTerrainSelectedTile>,
) -> Result<Vec<PlanetTerrainSelectedTile>, PlanetTerrainFrameError> {
    let mut resolved = Vec::new();
    resolved
        .try_reserve_exact(selection.len())
        .map_err(|_| PlanetTerrainFrameError::AllocationFailed)?;
    for mut selected in selection {
        let draw = find_resident(input.resident, selected.tile).ok_or(
            PlanetTerrainFrameError::MissingResidentTile {
                tile: selected.tile,
            },
        )?;
        selected.range = draw.range.clone();
        selected.buffer_bytes = draw.vertex.bytes.checked_add(draw.index.bytes).ok_or(
            PlanetTerrainFrameError::BufferBudgetExceeded {
                bytes: u64::MAX,
                limit: input.limits.max_buffer_bytes,
            },
        )?;
        resolved.push(selected);
    }
    Ok(resolved)
}

/// Resolves the seam bands the selection needs and applies the seam policy.
fn resolve_seams(
    input: &PlanetTerrainFramePlanInput<'_>,
    residency: &TerrainLodMorphResidency,
    selection: Vec<PlanetTerrainSelectedTile>,
) -> (
    Vec<PlanetTerrainSelectedTile>,
    Vec<TerrainLodMorphBandKey>,
    Vec<TileKey>,
    Vec<TerrainLodMorphBandKey>,
) {
    let mut planned = selection;
    let mut dropped = Vec::new();
    loop {
        let bands = seam_bands(&planned);
        let missing: Vec<TerrainLodMorphBandKey> = bands
            .iter()
            .copied()
            .filter(|band| !residency.contains(*band))
            .collect();
        if missing.is_empty() {
            return (planned, missing, dropped, bands);
        }
        if input.seam == PlanetTerrainSeamPolicy::RequireResidency {
            return (planned, missing, dropped, bands);
        }
        // Dropping a tile can require a new band on its former neighbour, so the
        // drop set is iterated until no survivor misses a band.
        let owners = band_owners(&bands, residency);
        dropped.extend(owners.iter().copied());
        planned.retain(|selected| owners.binary_search(&selected.tile).is_err());
    }
}

/// Every morph band the selection requires, in ascending owner then edge order.
fn seam_bands(selection: &[PlanetTerrainSelectedTile]) -> Vec<TerrainLodMorphBandKey> {
    let mut bands = Vec::new();
    for selected in selection {
        for edge in TileEdge::ALL {
            let tile = selected.tile;
            if contains_tile(selection, tile.neighbor(edge)) {
                continue;
            }
            let Some(coarser) = tile.coarser_neighbor(edge) else {
                continue;
            };
            if contains_tile(selection, coarser) {
                bands.push(TerrainLodMorphBandKey::new(tile, edge));
            }
        }
    }
    bands
}

/// Owners of the bands that are not resident, deduplicated and ascending.
fn band_owners(
    bands: &[TerrainLodMorphBandKey],
    residency: &TerrainLodMorphResidency,
) -> Vec<TileKey> {
    let mut owners: Vec<TileKey> = Vec::new();
    for band in bands {
        if residency.contains(*band) {
            continue;
        }
        let owner = band.owner();
        if owners.last() != Some(&owner) {
            owners.push(owner);
        }
    }
    owners
}

/// Returns whether `tile` is selected. The selection is ascending by tile.
fn contains_tile(selection: &[PlanetTerrainSelectedTile], tile: TileKey) -> bool {
    selection
        .binary_search_by(|selected| selected.tile.cmp(&tile))
        .is_ok()
}

/// Builds the lowering's input, in the selection's already-ascending order.
fn resident_draws(
    resident: &[PlanetTerrainTileDraw],
    selection: &[PlanetTerrainSelectedTile],
) -> Result<Vec<PlanetTerrainTileDraw>, PlanetTerrainFrameError> {
    let mut draws = Vec::new();
    draws
        .try_reserve_exact(selection.len())
        .map_err(|_| PlanetTerrainFrameError::AllocationFailed)?;
    for selected in selection {
        let draw = find_resident(resident, selected.tile).ok_or(
            PlanetTerrainFrameError::MissingResidentTile {
                tile: selected.tile,
            },
        )?;
        draws.push(draw.clone());
    }
    Ok(draws)
}

/// Binary-searches the resident draws, which are validated as ascending.
fn find_resident(
    resident: &[PlanetTerrainTileDraw],
    tile: TileKey,
) -> Option<&PlanetTerrainTileDraw> {
    resident
        .binary_search_by(|draw| draw.tile.cmp(&tile))
        .ok()
        .and_then(|index| resident.get(index))
}

/// Frame uniforms plus every distinct physical buffer the draws import.
///
/// Pooled tiles name the same buffers, so the sum counts each one once; the
/// result therefore matches the lowering's own resident-byte accounting and a
/// pool is priced by its size, not by the number of tiles it serves.
fn planned_bytes(
    frame: &PlanetTerrainFrame,
    draws: &[PlanetTerrainTileDraw],
) -> Result<u64, PlanetTerrainFrameError> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(2 * draws.len())
        .map_err(|_| PlanetTerrainFrameError::AllocationFailed)?;
    for draw in draws {
        slots.push((draw.vertex.imported.buffer, draw.vertex.bytes));
        slots.push((draw.index.imported.buffer, draw.index.bytes));
    }
    slots.sort_unstable();
    let mut total = frame.view_projection.bytes.checked_add(frame.planet.bytes);
    let mut previous: Option<BufferId> = None;
    for (buffer, bytes) in slots {
        if previous == Some(buffer) {
            continue;
        }
        total = total.and_then(|sum| sum.checked_add(bytes));
        previous = Some(buffer);
    }
    total.ok_or(PlanetTerrainFrameError::BufferBudgetExceeded {
        bytes: u64::MAX,
        limit: u64::MAX,
    })
}

/// Returns whether any frustum plane rejects the candidate's bounding sphere.
fn culled_by_frustum(candidate: &PlanetTerrainFrameCandidate, frame: &PlanetTerrainFrame) -> bool {
    frame
        .frustum
        .iter()
        .any(|plane| plane.signed_distance(candidate.center) < -candidate.radius)
}

/// Squared camera-to-centre distance, so the distance rule needs no square root
/// and stays exactly reproducible.
fn squared_distance(center: [f32; 3], camera: [f32; 3]) -> f32 {
    let delta = [
        center[0] - camera[0],
        center[1] - camera[1],
        center[2] - camera[2],
    ];
    delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
}

/// Surface distance of a bounding sphere, clamped at zero for a camera inside it.
fn surface_distance(squared: f32, radius: f32) -> f32 {
    if squared.sqrt() <= radius {
        0.0
    } else {
        squared.sqrt() - radius
    }
}

/// Returns whether the sphere lies beyond the candidate's own distance limit.
fn exceeds_distance(surface_distance: f32, max_distance: f32) -> bool {
    surface_distance > max_distance
}

/// Validates candidate order and values before any of them is evaluated.
fn validate_candidates(
    candidates: &[PlanetTerrainFrameCandidate],
) -> Result<(), PlanetTerrainFrameError> {
    let mut previous: Option<TileKey> = None;
    for (index, candidate) in candidates.iter().enumerate() {
        // `max_distance` may be `f32::INFINITY` to mean "no distance limit" and
        // `screen_error` may be infinite for a candidate the producer never
        // bounded; only NaN and negative values are malformed, because both make
        // every comparison below non-deterministic or meaningless.
        let valid = candidate.center.iter().all(|axis| axis.is_finite())
            && candidate.radius.is_finite()
            && candidate.radius >= 0.0
            && !candidate.screen_error.is_nan()
            && candidate.screen_error >= 0.0
            && !candidate.max_distance.is_nan()
            && candidate.max_distance >= 0.0;
        if !valid {
            return Err(PlanetTerrainFrameError::InvalidCandidate {
                tile: candidate.tile,
            });
        }
        if let Some(previous) = previous {
            if candidate.tile == previous {
                return Err(PlanetTerrainFrameError::DuplicateCandidate {
                    tile: candidate.tile,
                });
            }
            if candidate.tile < previous {
                return Err(PlanetTerrainFrameError::UnsortedCandidates { index });
            }
        }
        previous = Some(candidate.tile);
    }
    Ok(())
}

/// Validates resident draw order so selection lookups can binary-search.
fn validate_resident(draws: &[PlanetTerrainTileDraw]) -> Result<(), PlanetTerrainFrameError> {
    let mut previous: Option<TileKey> = None;
    for (index, draw) in draws.iter().enumerate() {
        if let Some(previous) = previous {
            if draw.tile == previous {
                return Err(PlanetTerrainFrameError::DuplicateResident { tile: draw.tile });
            }
            if draw.tile < previous {
                return Err(PlanetTerrainFrameError::UnsortedResident { index });
            }
        }
        previous = Some(draw.tile);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../text/unit/planet_terrain_frame.rs"]
mod tests;

#[cfg(test)]
#[path = "../text/unit/planet_terrain_hzb_frame.rs"]
mod hzb_frame_tests;
