//! Device hierarchical-Z feed for the planetary terrain frame planner.
//!
//! [`crate::terrain_hzb`] builds the screen-space depth chain and
//! [`crate::terrain_cull::terrain_cull_routed_with_hzb`] consumes it on the
//! device. This module carries the same chain into
//! [`crate::planet_terrain_frame`], which is the only place that knows the morph
//! seam budget and therefore the only place that can decide a frame's final tile
//! list.
//!
//! ## One frame behind, on purpose
//!
//! The chain a frame plans against is the one that was read back from the
//! *immediately preceding* frame: at plan time the current frame's depth does not
//! exist yet, so the occlusion evidence is always one frame old. A
//! [`PlanetTerrainHzbFeed`] therefore records the frame it was rendered from
//! ([`PlanetTerrainHzbFeed::rendered_frame`]) and the camera it was rasterised
//! from ([`PlanetTerrainHzbFeed::rendered_camera`]), and
//! [`PlanetTerrainHzbFeed::is_fresh_for`] is the single place that decides
//! whether that evidence may answer for the frame being planned.
//!
//! Two conditions make a chain usable, and both are necessary:
//!
//! * `rendered_frame + 1 == frame_index` — an older chain is further behind than
//!   one frame, a same-frame or future chain cannot exist, and a chain with no
//!   successor frame is not evidence about this one.
//! * `rendered_camera == camera` — the chain's cells are screen-space, so its
//!   per-cell extremes describe the previous projection. Reprojection is *not*
//!   implemented here: a moved camera makes every cell's extremes describe a
//!   different screen rectangle, so the chain degrades instead of being
//!   reinterpreted.
//!
//! A chain that fails either test is not an error and not a silently ignored
//! input: every candidate that reaches the occlusion rule is counted in
//! [`PlanetTerrainHzbStats::degraded`] and the host angular-space pyramid in
//! [`PlanetTerrainHzbFeed::host`] answers instead. With no host prior available
//! the tile is kept, which is the conservative direction.
//!
//! ## Metric depth to depth words
//!
//! The chain stores depth words in the same monotone unit as the occluder grid
//! it reduces: smaller is nearer, and [`crate::TERRAIN_HZB_DEPTH_FAR`] means
//! "this cell recorded nothing". The frame planner is handed metric distances,
//! so [`TerrainHzbDepthScale`] is the declared conversion between the two, and
//! [`TerrainHzbDepthScale::depth_word`] rounds **down**: a lower `near_depth`
//! makes the chain's `farthest < near_depth` test strictly harder to satisfy, so
//! the rounding can only ever keep a tile the exact value would have culled.
//! Rounding up would need only one unit of slop to cull a tile whose nearest
//! point is in *front* of the recorded occluder; `text/unit/planet_terrain_hzb.rs`
//! pins that counterexample.
//!
//! ## What this module does not do
//!
//! It does not build, dispatch or read back the chain — that is
//! [`crate::terrain_hzb`] and its GPU stage. It does not reproject a chain onto a
//! new camera, it does not age a chain across more than one frame, and it does
//! not consult the device cull kernel: the per-tile query happens on the host,
//! against the words the device produced.

use core::fmt;

use prism_world_terrain::TileKey;

use crate::terrain_hzb::{TerrainHzbChain, TERRAIN_HZB_DEPTH_FAR};
use crate::terrain_occlusion::TerrainOcclusionPyramid;

/// The declared conversion between metric depth and HZB depth words.
///
/// A chain depth word is an integer in the same monotone unit as the occluder
/// grid it was reduced from, so the producer has to state how many of those units
/// one metre is worth. [`Self::depth_word`] is the only conversion the frame
/// planner uses, and it always rounds down.
///
/// The scale is a property of the *chain*, not of a frame: a feed whose
/// [`PlanetTerrainHzbFeed::chain`] was built with one scale and whose
/// [`PlanetTerrainHzbFeed::depth`] states another would silently mis-scale every
/// query, so callers must keep both from one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainHzbDepthScale {
    units_per_meter: f32,
}

impl TerrainHzbDepthScale {
    /// Builds a scale from its units-per-metre factor.
    ///
    /// Returns `None` when the factor is zero, negative, infinite or NaN: a scale
    /// that cannot multiply is refused at construction so no feed can hold one.
    #[must_use]
    pub fn new(units_per_meter: f32) -> Option<Self> {
        if units_per_meter.is_finite() && units_per_meter > 0.0 {
            Some(Self { units_per_meter })
        } else {
            None
        }
    }

    /// The units-per-metre factor this scale was built with.
    #[must_use]
    pub const fn units_per_meter(&self) -> f32 {
        self.units_per_meter
    }

    /// Converts a metric depth to a depth word, rounding **down**.
    ///
    /// The result is a *lower* bound on the exact scaled depth, clamped to
    /// `[0, TERRAIN_HZB_DEPTH_FAR - 1]`:
    ///
    /// * rounding down cannot turn a tile whose nearest point is behind a recorded
    ///   occluder into a culled tile, because the chain only culls when the
    ///   rectangle's farthest recorded depth is strictly below `near_depth`;
    /// * the upper clamp keeps a real depth from ever colliding with
    ///   [`crate::TERRAIN_HZB_DEPTH_FAR`], the sentinel for "this cell recorded
    ///   nothing". A `near_depth` equal to the sentinel would make an empty cell
    ///   look nearer than the tile and cull it.
    ///
    /// A non-finite or non-positive distance has no lower bound below zero, so it
    /// converts to `0`, which makes every comparison keep the tile.
    #[must_use]
    pub fn depth_word(&self, meters: f32) -> u32 {
        if !meters.is_finite() || meters <= 0.0 {
            return 0;
        }
        let scaled = (f64::from(meters) * f64::from(self.units_per_meter)).floor();
        let ceiling = f64::from(TERRAIN_HZB_DEPTH_FAR - 1);
        if scaled >= ceiling {
            return TERRAIN_HZB_DEPTH_FAR - 1;
        }
        // The value is finite, non-negative and below 2^32 - 1, so the cast is
        // exact and cannot saturate.
        scaled as u32
    }
}

/// One tile's screen-space query against the device chain.
///
/// `min`/`max` are an inclusive rectangle of level-0 cells in the chain's grid,
/// and they must cover the tile's *whole* projected footprint: a rectangle that
/// misses part of the tile can only produce a weaker (never a wrong) answer,
/// because the chain's folds take the nearest and farthest extremes over the
/// covered cells — but it would weaken the proof for no reason.
///
/// `nearest_meters` is the metric depth of the tile's nearest point along the
/// frame camera's view direction, converted by
/// [`TerrainHzbDepthScale::depth_word`] with the feed's scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainHzbTile {
    /// Identity of the tile this rectangle covers.
    pub tile: TileKey,
    /// Inclusive rectangle corner nearest to the screen origin, in level-0 cells.
    pub min: [u32; 2],
    /// Inclusive rectangle corner farthest from the screen origin, in level-0
    /// cells.
    pub max: [u32; 2],
    /// Metric depth of the tile's nearest point, in metres.
    pub nearest_meters: f32,
}

impl PlanetTerrainHzbTile {
    /// Builds one tile's device query.
    #[must_use]
    pub const fn new(tile: TileKey, min: [u32; 2], max: [u32; 2], nearest_meters: f32) -> Self {
        Self {
            tile,
            min,
            max,
            nearest_meters,
        }
    }

    /// Whether the rectangle and depth can serve as evidence at all.
    ///
    /// A reversed rectangle is a producer bug rather than a query, and a
    /// non-finite or negative near depth cannot name a plane in front of the
    /// camera. Both are refused before planning starts instead of being folded
    /// into a wrong word.
    #[must_use]
    pub fn is_well_formed(&self) -> bool {
        self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
            && self.nearest_meters.is_finite()
            && self.nearest_meters >= 0.0
    }
}

/// The previous frame's device chain plus the per-tile rectangles that address it.
///
/// Tiles are supplied in strictly ascending [`TileKey`] order so the frame
/// planner can binary-search them; the feed is otherwise a plain value and
/// borrows everything it needs, so planning a frame cannot mutate it.
pub struct PlanetTerrainHzbFeed<'a> {
    /// The chain the device produced, already reduced and read back.
    pub chain: &'a TerrainHzbChain,
    /// The metric-to-word conversion the chain was built with.
    pub depth: TerrainHzbDepthScale,
    /// Frame index the chain's depth was rendered from.
    pub rendered_frame: u64,
    /// Camera the chain's depth was rasterised from.
    pub rendered_camera: [f32; 3],
    /// Per-tile screen rectangles, strictly ascending by [`TileKey`].
    pub tiles: &'a [PlanetTerrainHzbTile],
    /// Host angular-space prior used when the chain cannot answer.
    ///
    /// `None` means a degraded tile is kept: the frame loses the cull instead of
    /// inventing one.
    pub host: Option<&'a TerrainOcclusionPyramid>,
}

impl fmt::Debug for PlanetTerrainHzbFeed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanetTerrainHzbFeed")
            .field("base", &self.chain.layout().base())
            .field("levels", &self.chain.layout().levels())
            .field("depth", &self.depth)
            .field("rendered_frame", &self.rendered_frame)
            .field("rendered_camera", &self.rendered_camera)
            .field("tiles", &self.tiles.len())
            .field("host", &self.host.is_some())
            .finish()
    }
}

impl PlanetTerrainHzbFeed<'_> {
    /// Returns whether this chain may answer for `frame_index` at `camera`.
    ///
    /// A chain is one frame old and screen-space, so it is only trusted for the
    /// frame immediately after the one it was rendered from, and only from the
    /// same viewpoint. See the [module documentation](self) for why both tests
    /// are necessary.
    #[must_use]
    pub fn is_fresh_for(&self, frame_index: u64, camera: [f32; 3]) -> bool {
        self.rendered_frame.checked_add(1) == Some(frame_index) && self.rendered_camera == camera
    }

    /// Looks up one tile's rectangle, which requires the ascending order.
    #[must_use]
    pub fn tile(&self, tile: TileKey) -> Option<&PlanetTerrainHzbTile> {
        self.tiles
            .binary_search_by(|query| query.tile.cmp(&tile))
            .ok()
            .and_then(|index| self.tiles.get(index))
    }
}

/// What the device chain contributed to one frame plan.
///
/// The counters are the plan's audit trail for "did the device answer this
/// frame?": `answered` and `occluded` measure how much of the frame the chain
/// decided, `level` records which reduction level produced the proofs, and
/// `degraded` counts exactly the candidates that fell back to the host prior
/// because the chain was stale, missing a rectangle, or could not answer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PlanetTerrainHzbStats {
    /// Queries actually issued to the chain. A candidate whose tile has no
    /// rectangle, or a chain that is not fresh, issues none.
    pub queries: usize,
    /// Queries the chain answered — that is, resolved to a reduction level.
    pub answered: usize,
    /// Proofs that culled a tile, a subset of [`Self::answered`].
    pub occluded: usize,
    /// Candidates that fell back to the host prior because the chain could not
    /// answer for them.
    pub degraded: usize,
    /// Finest reduction level any occlusion proof used this frame, or `None`
    /// when the chain produced no proof.
    pub level: Option<u32>,
}

#[cfg(test)]
#[path = "../text/unit/planet_terrain_hzb.rs"]
mod planet_terrain_hzb_tests;
