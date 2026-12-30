//! Conservative terrain self-occlusion for the planetary terrain frame plan.
//!
//! [`crate::planet_terrain_frame`] narrows a frame's candidates with the frustum,
//! the per-tile distance and the LOD policy. None of those rules knows that a
//! planet occludes itself: the terrain on the near side of the sphere hides the
//! far side completely, and a clipmap row in a valley is invisible behind the
//! ridge that produced it. This module adds that fourth rule as a pure CPU
//! predicate, so the frame plan can drop provably hidden tiles before it asks the
//! lowering for a graph.
//!
//! ## What an occluder body is
//!
//! A [`TerrainOccluderBody`] declares a *solid axis-aligned box* owned by one
//! terrain tile. "Solid" is the load-bearing word: the pyramid may only claim
//! occlusion from a box that lies *inside* the terrain volume, never from a box
//! that merely bounds the height field. Bounding the height field is useless for
//! culling, because a ray that misses a bounding box misses the terrain while a
//! ray that hits one may still pass through a valley inside it — culling on that
//! hit would hide a visible tile.
//!
//! [`TerrainOccluderBody::from_tile_column`] therefore derives the box the only
//! way a height field can be made solid seen from outside: the tile's footprint
//! extruded *downwards* from its minimum height, over
//! `[height_min - depth, height_min]`. Every point of that box is below the
//! surface everywhere over the footprint, so it is interior rock, and along a view
//! ray that reaches the box the terrain surface lies strictly between the camera
//! and the box. The box is an under-approximation of the tile's solid volume,
//! which is the safe direction: the pyramid can miss occlusions, never invent one.
//!
//! ## The angular depth pyramid
//!
//! The pyramid is a set of uniform azimuth/elevation grids over the camera's
//! front half space, `azimuth` measured from `+Z` towards `+X` and `elevation`
//! above the `XZ` plane, both in `[-pi/2, pi/2]`. Every cell stores one number,
//! `blocked_depth`: an upper bound on how far the camera can travel inside a
//! declared body before it enters *one* of them. A cell whose `blocked_depth` is
//! zero carries no claim at all, so an unfinished or empty pyramid keeps
//! everything visible.
//!
//! Level `0` is the finest grid and every further level halves the cell count per
//! axis, so a level-`l` cell is exactly the union of its four children. Levels are
//! rasterised independently rather than aggregated from the level below: a claim
//! is only ever produced by testing one body against one cell, so no chain of
//! approximations can widen a claim.
//!
//! ## Conservative cell coverage
//!
//! Claiming a cell means proving that *every* direction inside it hits the body.
//! The body's silhouette is a convex cone (it is the cone over a convex set), so
//! it is enough to prove the claim on the extreme rays of the cell's own cone.
//!
//! A direction `(a, b)` maps to the point `p(a, b) = (tan a, tan b / cos a, 1)` on
//! the tangent plane `z = 1`; dividing the unit direction by `cos a * cos b > 0`
//! shows `p` points along exactly that direction. Over one cell the image of `p`
//! is contained in the axis-aligned box spanned by four corners
//! `p_i = (tan a_{0,1}, y_{0,1}, 1)` where `y` ranges over
//! `[min(tan b_0, tan b_1) / cos a_max, max(tan b_0, tan b_1) / cos a_max]` and
//! `a_max` is the endpoint of the cell with the larger `|a|`. The cell's
//! directions therefore lie in the positive hull of the four `p_i`, so if all four
//! corner rays hit the body then every direction of the cell hits it. Cells that
//! touch a pole or the horizon are skipped outright: `tan` diverges there and an
//! unclaimed cell only ever keeps tiles visible.
//!
//! For the depth bound, the entry distance `g(v)` of a ray `v` into a convex body
//! is convex and homogeneous of degree zero, hence for `v` in the positive hull of
//! the `p_i`, `g(v) <= max_i g(p_i)`. What `ray_entry` returns is the tangent-plane
//! parameter of that entry, which is the distance divided by the direction's
//! `cos a * cos b`, so the stored `blocked_depth` divides that maximum by the
//! smallest `cos a * cos b` of the cell. It stays an upper bound on the distance of
//! every direction in the cell, which is the direction a rejection needs: an
//! underestimated bound would hide tiles that still stand in front of the rock.
//!
//! ## The query
//!
//! [`TerrainOcclusionPyramid::occludes`] turns a candidate's bounding sphere into
//! an azimuth/elevation rectangle (a spherical cap, bounded conservatively by its
//! `azimuth +- asin(sin(r/d) / cos(elevation_max))` and `elevation +- asin(r/d)`
//! rectangle), then looks for the finest level whose cell *contains* that whole
//! rectangle. Containment matters: a claim about a cell is a claim about all of its
//! directions, so a rectangle that spills into a neighbouring cell proves nothing.
//! If the level's `blocked_depth` is at least the sphere's nearest distance the
//! candidate is behind declared solid rock along every one of its view rays and is
//! culled. Every other answer — no level contains the rectangle, the cell is
//! empty, the depth is short, the cap crosses the horizon — keeps the candidate
//! visible. Uncertainty is always resolved in favour of drawing.
//!
//! ## Numbers
//!
//! This workspace bans the `f32` transcendental methods for cross-platform libm
//! determinism, so every angle here is evaluated in `f64` and narrowed back. Each
//! bound a rejection depends on is then widened outward by `ANGLE_SLACK` (and each
//! cosine is shrunk by the same factor), so narrowing can only ever cost a missed
//! rejection.

use core::fmt;

use prism_world_terrain::TileKey;

/// Number of corners an axis-aligned box has.
const CORNER_COUNT: usize = 8;

/// Half a turn in radians: the widest azimuth or elevation the grids represent.
const QUARTER_TURN: f32 = core::f32::consts::FRAC_PI_2;

/// Angle range one grid spans, from `-QUARTER_TURN` to `+QUARTER_TURN`.
const GRID_SPAN: f32 = core::f32::consts::PI;

/// Margin that keeps a cell away from the `tan` poles at `+-QUARTER_TURN`.
const POLE_MARGIN: f32 = 1.0e-3;

/// Direction components below this magnitude are treated as parallel to a slab.
const PARALLEL_EPSILON: f32 = 1.0e-9;

/// Largest cell count one level may allocate, so a typo cannot exhaust memory.
const MAX_LEVEL_CELLS: u32 = 1 << 20;

/// An axis-aligned box in the space the camera lives in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainOccluderAabb {
    /// Corner with the smallest coordinate on every axis.
    pub min: [f32; 3],
    /// Corner with the largest coordinate on every axis.
    pub max: [f32; 3],
}

impl TerrainOccluderAabb {
    /// Builds a box from its two extreme corners.
    #[must_use]
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    /// Returns the geometric centre of the box.
    #[must_use]
    pub fn center(self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    /// Returns one of the eight corners, wrapping `index` into range.
    #[must_use]
    pub fn corner(self, index: usize) -> [f32; 3] {
        let mask = index % CORNER_COUNT;
        [
            if mask & 1 == 0 {
                self.min[0]
            } else {
                self.max[0]
            },
            if mask & 2 == 0 {
                self.min[1]
            } else {
                self.max[1]
            },
            if mask & 4 == 0 {
                self.min[2]
            } else {
                self.max[2]
            },
        ]
    }

    /// Returns whether both corners are finite and ordered on every axis.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.min
            .iter()
            .chain(self.max.iter())
            .all(|value| value.is_finite())
            && (0..3).all(|axis| self.min[axis] <= self.max[axis])
    }

    /// Returns whether a point lies inside or on the box.
    #[must_use]
    pub fn contains(self, point: [f32; 3]) -> bool {
        (0..3).all(|axis| point[axis] >= self.min[axis] && point[axis] <= self.max[axis])
    }

    /// Returns the box moved by `offset`.
    #[must_use]
    pub fn translated(self, offset: [f32; 3]) -> Self {
        Self {
            min: [
                self.min[0] + offset[0],
                self.min[1] + offset[1],
                self.min[2] + offset[2],
            ],
            max: [
                self.max[0] + offset[0],
                self.max[1] + offset[1],
                self.max[2] + offset[2],
            ],
        }
    }
}

/// Vertical extremes of one terrain tile's height field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainTileHeightExtremes {
    /// Lowest surface height over the tile's footprint.
    pub min: f32,
    /// Highest surface height over the tile's footprint.
    pub max: f32,
}

impl TerrainTileHeightExtremes {
    /// Builds the extremes of one tile.
    #[must_use]
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    /// Returns whether both extremes are finite and ordered.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min <= self.max
    }
}

/// One terrain tile declared as a solid occluding body.
///
/// The box is trusted to be *inside* the terrain, which is what
/// [`Self::from_tile_column`] guarantees. [`Self::new`] exists for producers that
/// derive their own solid volume (a cave wall, a meshed cliff) and carries the
/// same obligation: a box that reaches outside the surface hides visible tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainOccluderBody {
    tile: TileKey,
    solid: TerrainOccluderAabb,
    height: TerrainTileHeightExtremes,
}

impl TerrainOccluderBody {
    /// Declares `solid` as the occluding volume of `tile`.
    ///
    /// # Errors
    /// Returns [`TerrainOcclusionError::InvalidOccluder`] when the box or the
    /// height extremes are not finite, or when the box is inverted.
    pub fn new(
        tile: TileKey,
        solid: TerrainOccluderAabb,
        height: TerrainTileHeightExtremes,
    ) -> Result<Self, TerrainOcclusionError> {
        if !solid.is_finite() || !height.is_finite() {
            return Err(TerrainOcclusionError::InvalidOccluder { tile });
        }
        Ok(Self {
            tile,
            solid,
            height,
        })
    }

    /// Derives the guaranteed-solid box below a tile's height field.
    ///
    /// `bounds` is the tile's world bounds; only its `X` and `Z` extents are
    /// used, because the box is the footprint extruded downwards from
    /// `height.min` by `solid_depth`. That volume is interior rock by
    /// construction, so this is the derivation a height field can honestly offer.
    ///
    /// # Errors
    /// Returns [`TerrainOcclusionError::InvalidOccluder`] when the bounds or the
    /// extremes are not finite, the box is inverted, or `solid_depth` is not
    /// positive and finite.
    pub fn from_tile_column(
        tile: TileKey,
        bounds: TerrainOccluderAabb,
        height: TerrainTileHeightExtremes,
        solid_depth: f32,
    ) -> Result<Self, TerrainOcclusionError> {
        if !solid_depth.is_finite() || solid_depth <= 0.0 {
            return Err(TerrainOcclusionError::InvalidOccluder { tile });
        }
        let solid = TerrainOccluderAabb::new(
            [bounds.min[0], height.min - solid_depth, bounds.min[2]],
            [bounds.max[0], height.min, bounds.max[2]],
        );
        Self::new(tile, solid, height)
    }

    /// Returns the tile that owns this body.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Returns the solid volume the body claims.
    #[must_use]
    pub const fn solid(self) -> TerrainOccluderAabb {
        self.solid
    }

    /// Returns the height extremes the body was derived from.
    #[must_use]
    pub const fn height(self) -> TerrainTileHeightExtremes {
        self.height
    }

    /// Returns the distance range the body covers as seen from `camera`.
    #[must_use]
    pub fn depth_range(self, camera: [f32; 3]) -> [f32; 2] {
        let mut nearest = f32::INFINITY;
        let mut farthest = 0.0_f32;
        for index in 0..CORNER_COUNT {
            let corner = self.solid.corner(index);
            let distance = length([
                corner[0] - camera[0],
                corner[1] - camera[1],
                corner[2] - camera[2],
            ]);
            nearest = nearest.min(distance);
            farthest = farthest.max(distance);
        }
        [nearest, farthest]
    }

    /// Returns the largest elevation angle the body subtends from `camera`.
    #[must_use]
    pub fn max_elevation(self, camera: [f32; 3]) -> f32 {
        let mut elevation = f32::NEG_INFINITY;
        for index in 0..CORNER_COUNT {
            let corner = self.solid.corner(index);
            let offset = [
                corner[0] - camera[0],
                corner[1] - camera[1],
                corner[2] - camera[2],
            ];
            elevation = elevation.max(elevation_of(offset));
        }
        elevation
    }
}

/// Budgets one occlusion pyramid respects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainOcclusionLimits {
    /// Maximum number of occluder bodies the pyramid accepts.
    pub max_bodies: usize,
    /// Azimuth cell count of the finest level; even and at least four.
    pub azimuth_cells: u16,
    /// Elevation cell count of the finest level; even and at least four.
    pub elevation_cells: u16,
    /// Number of levels; every level halves the cell count of its parent.
    pub levels: u8,
    /// Maximum number of cell/body tests the build may spend.
    pub max_build_work: u64,
}

impl TerrainOcclusionLimits {
    /// Default budget: 256 bodies, a `32 x 32` finest level, four levels and
    /// `1 << 20` build tests.
    pub const DEFAULT: Self = Self {
        max_bodies: 256,
        azimuth_cells: 32,
        elevation_cells: 32,
        levels: 4,
        max_build_work: 1 << 20,
    };

    /// Returns the limits, or the reason they cannot describe a pyramid.
    fn validate(self) -> Result<Self, TerrainOcclusionError> {
        if self.max_bodies == 0 || self.levels == 0 || self.max_build_work == 0 {
            return Err(TerrainOcclusionError::DegenerateLimits);
        }
        let azimuth = u32::from(self.azimuth_cells);
        let elevation = u32::from(self.elevation_cells);
        if azimuth < 4 || elevation < 4 || azimuth % 2 == 1 || elevation % 2 == 1 {
            return Err(TerrainOcclusionError::DegenerateLimits);
        }
        if azimuth.saturating_mul(elevation) > MAX_LEVEL_CELLS {
            return Err(TerrainOcclusionError::DegenerateLimits);
        }
        let usable = usable_levels(azimuth).min(usable_levels(elevation));
        if self.levels > usable {
            return Err(TerrainOcclusionError::LevelsTooDeep {
                levels: self.levels,
                limit: usable,
            });
        }
        Ok(self)
    }
}

impl Default for TerrainOcclusionLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why an occlusion pyramid could not be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainOcclusionError {
    /// The limits describe no usable pyramid: a zero budget, an odd or tiny cell
    /// count, or more cells per level than one allocation may hold.
    DegenerateLimits,
    /// The requested level count is deeper than the finest grid can be halved.
    LevelsTooDeep {
        /// Requested levels.
        levels: u8,
        /// Largest level count the cell counts support.
        limit: u8,
    },
    /// More bodies were declared than the budget admits.
    OccluderBudgetExceeded {
        /// Declared bodies.
        occluders: usize,
        /// Configured body budget.
        limit: usize,
    },
    /// A body's solid box or height extremes are malformed.
    InvalidOccluder {
        /// Offending tile.
        tile: TileKey,
    },
    /// The camera position is not finite.
    InvalidCamera {
        /// Camera supplied by the caller.
        camera: [f32; 3],
    },
    /// Rasterising the declared bodies exceeded the build budget.
    BuildWorkExceeded {
        /// Tests performed.
        work: u64,
        /// Configured test budget.
        limit: u64,
    },
}

impl fmt::Display for TerrainOcclusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegenerateLimits => write!(
                f,
                "terrain occlusion limits need a non-zero budget, even cell counts of at least four, and at most {MAX_LEVEL_CELLS} cells per level"
            ),
            Self::LevelsTooDeep { levels, limit } => write!(
                f,
                "terrain occlusion asks for {levels} levels but the cell counts support {limit}"
            ),
            Self::OccluderBudgetExceeded { occluders, limit } => write!(
                f,
                "terrain occlusion takes {occluders} occluders but the body budget is {limit}"
            ),
            Self::InvalidOccluder { tile } => write!(
                f,
                "terrain occlusion body {tile:?} has a non-finite, inverted or empty solid box"
            ),
            Self::InvalidCamera { camera } => write!(
                f,
                "terrain occlusion camera {camera:?} must be finite"
            ),
            Self::BuildWorkExceeded { work, limit } => write!(
                f,
                "terrain occlusion spends {work} build tests but the budget is {limit}"
            ),
        }
    }
}

impl std::error::Error for TerrainOcclusionError {}

/// One level of the angular depth pyramid.
#[derive(Clone, Debug, PartialEq)]
struct TerrainOcclusionLevel {
    /// Cells along the azimuth axis.
    azimuth_cells: u32,
    /// Cells along the elevation axis.
    elevation_cells: u32,
    /// Entry distance bound per cell, zero when the cell carries no claim.
    blocked_depth: Vec<f32>,
}

impl TerrainOcclusionLevel {
    /// Returns the stored depth bound of one cell.
    fn depth(&self, azimuth: u32, elevation: u32) -> f32 {
        let index = elevation * self.azimuth_cells + azimuth;
        self.blocked_depth
            .get(index as usize)
            .copied()
            .unwrap_or(0.0)
    }
}

/// What one occlusion query concluded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainOcclusionVerdict {
    /// Whether every view ray of the tested sphere enters a declared body before
    /// it reaches the sphere.
    pub occluded: bool,
    /// Number of pyramid levels the query examined.
    pub cell_tests: usize,
}

impl TerrainOcclusionVerdict {
    /// The answer for a query that proved nothing and examined no level.
    const VISIBLE: Self = Self {
        occluded: false,
        cell_tests: 0,
    };
}

/// A bounding sphere mapped onto the level-0 cell grid of a pyramid.
///
/// The rectangle covers the sphere's whole angular cap, so a kernel that culls
/// the rectangle is at least as conservative as the pyramid answering on the cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainOcclusionFootprint {
    /// Inclusive level-0 cell range, `[azimuth, elevation]`.
    pub min_cell: [u32; 2],
    /// Inclusive level-0 cell range, `[azimuth, elevation]`.
    pub max_cell: [u32; 2],
    /// Distance from the camera to the sphere's nearest point.
    pub nearest: f32,
}

/// The angular cap a bounding sphere covers, before it is mapped to cells.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TerrainCap {
    /// Azimuth range, `[low, high]`.
    azimuth: [f32; 2],
    /// Elevation range, `[low, high]`.
    elevation: [f32; 2],
    /// Distance from the camera to the sphere's nearest point.
    nearest: f32,
}

/// A camera's angular depth pyramid over declared terrain occluders.
///
/// The pyramid is built for one camera and remembers it; a frame whose camera
/// differs must build its own pyramid rather than trust this one.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainOcclusionPyramid {
    camera: [f32; 3],
    bodies: usize,
    skipped: usize,
    build_work: u64,
    levels: Vec<TerrainOcclusionLevel>,
}

impl TerrainOcclusionPyramid {
    /// Rasterises `bodies` for `camera`.
    ///
    /// # Errors
    /// Returns [`TerrainOcclusionError`] when the camera is not finite, the limits
    /// are degenerate, more bodies than the budget are declared, one body is
    /// malformed, or the build runs out of work budget. No partial pyramid is
    /// returned on any of those paths.
    pub fn build(
        camera: [f32; 3],
        bodies: &[TerrainOccluderBody],
        limits: TerrainOcclusionLimits,
    ) -> Result<Self, TerrainOcclusionError> {
        let limits = limits.validate()?;
        if !camera.iter().all(|axis| axis.is_finite()) {
            return Err(TerrainOcclusionError::InvalidCamera { camera });
        }
        if bodies.len() > limits.max_bodies {
            return Err(TerrainOcclusionError::OccluderBudgetExceeded {
                occluders: bodies.len(),
                limit: limits.max_bodies,
            });
        }
        let mut prepared = Vec::new();
        let mut skipped = 0_usize;
        for body in bodies {
            let solid = body.solid();
            if !solid.is_finite() || !body.height().is_finite() {
                return Err(TerrainOcclusionError::InvalidOccluder { tile: body.tile() });
            }
            // The box is described in camera-relative space from here on.
            let relative = solid.translated(camera.map(|axis| -axis));
            if relative.contains([0.0; 3]) {
                // The camera sits inside the body: it has no silhouette to claim.
                skipped += 1;
                continue;
            }
            match angular_range(relative) {
                Some(range) => prepared.push((relative, range)),
                None => skipped += 1,
            }
        }
        let mut levels = Vec::new();
        let mut work = 0_u64;
        for level in 0..u32::from(limits.levels) {
            let azimuth_cells = u32::from(limits.azimuth_cells) >> level;
            let elevation_cells = u32::from(limits.elevation_cells) >> level;
            let mut blocked_depth = vec![0.0_f32; (azimuth_cells * elevation_cells) as usize];
            for (solid, range) in &prepared {
                work = rasterise(
                    *solid,
                    *range,
                    azimuth_cells,
                    elevation_cells,
                    &mut blocked_depth,
                    work,
                    limits.max_build_work,
                )?;
            }
            levels.push(TerrainOcclusionLevel {
                azimuth_cells,
                elevation_cells,
                blocked_depth,
            });
        }
        Ok(Self {
            camera,
            bodies: bodies.len(),
            skipped,
            build_work: work,
            levels,
        })
    }

    /// Returns the camera the pyramid was built for.
    #[must_use]
    pub const fn camera(&self) -> [f32; 3] {
        self.camera
    }

    /// Returns how many bodies the pyramid was built from.
    #[must_use]
    pub const fn occluders(&self) -> usize {
        self.bodies
    }

    /// Returns how many bodies were skipped because they were behind the camera
    /// or enclosed it.
    #[must_use]
    pub const fn skipped(&self) -> usize {
        self.skipped
    }

    /// Returns how many cell/body tests the build spent.
    #[must_use]
    pub const fn build_work(&self) -> u64 {
        self.build_work
    }

    /// Returns how many levels the pyramid holds.
    #[must_use]
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Returns how many cells carry a depth claim, finest level first.
    #[must_use]
    pub fn claimed_cells(&self) -> Vec<usize> {
        self.levels
            .iter()
            .map(|level| {
                level
                    .blocked_depth
                    .iter()
                    .filter(|depth| **depth > 0.0)
                    .count()
            })
            .collect()
    }

    /// Returns the entry-distance bound stored for one cell.
    ///
    /// Zero means the cell carries no claim, which is also what an out-of-range
    /// level or cell index reports: an unknown cell can never cull a tile.
    #[must_use]
    pub fn cell_depth(&self, level: usize, azimuth: u32, elevation: u32) -> f32 {
        let Some(level) = self.levels.get(level) else {
            return 0.0;
        };
        if azimuth >= level.azimuth_cells || elevation >= level.elevation_cells {
            return 0.0;
        }
        level.depth(azimuth, elevation)
    }

    /// Returns one level's cell counts, or `None` past the deepest level.
    #[must_use]
    pub fn cell_counts(&self, level: usize) -> Option<(u32, u32)> {
        self.levels
            .get(level)
            .map(|level| (level.azimuth_cells, level.elevation_cells))
    }

    /// Tests whether a bounding sphere is fully hidden behind declared bodies.
    ///
    /// Returns `occluded` only when the sphere's whole angular rectangle sits
    /// inside one cell, that cell's entry bound is at least the sphere's nearest
    /// distance, and every part of the cylinder's value chain was conservative.
    /// Every other answer is `false`, including "the pyramid is empty".
    #[must_use]
    pub fn occludes(&self, center: [f32; 3], radius: f32) -> TerrainOcclusionVerdict {
        let Some(cap) = self.cap(center, radius) else {
            return TerrainOcclusionVerdict::VISIBLE;
        };
        let mut cell_tests = 0_usize;
        for level in &self.levels {
            cell_tests += 1;
            let Some(azimuth_cell) =
                single_cell(cap.azimuth[0], cap.azimuth[1], level.azimuth_cells)
            else {
                continue;
            };
            let Some(elevation_cell) =
                single_cell(cap.elevation[0], cap.elevation[1], level.elevation_cells)
            else {
                continue;
            };
            let blocked = level.depth(azimuth_cell, elevation_cell);
            if blocked > 0.0 && cap.nearest >= blocked {
                return TerrainOcclusionVerdict {
                    occluded: true,
                    cell_tests,
                };
            }
        }
        TerrainOcclusionVerdict {
            occluded: false,
            cell_tests,
        }
    }

    /// Maps a bounding sphere onto the level-0 cell grid this pyramid is built on.
    ///
    /// The rectangle covers the sphere's whole angular cap and `nearest` is the
    /// distance to the sphere's nearest point, so a culling kernel working in the
    /// same cell space can query this pyramid's own evidence directly. Because
    /// the rectangle is at least as wide as the cap, a kernel that culls the
    /// rectangle is strictly more conservative than [`Self::occludes`] answering
    /// on the cap — which is exactly the containment a hierarchy must satisfy.
    ///
    /// Returns `None` when the pyramid is empty, the sphere is degenerate, or the
    /// cap crosses a pole or the horizon.
    #[must_use]
    pub fn footprint(&self, center: [f32; 3], radius: f32) -> Option<TerrainOcclusionFootprint> {
        let cap = self.cap(center, radius)?;
        let (azimuth_cells, elevation_cells) = self.cell_counts(0)?;
        let min_cell = [
            cell_index(cap.azimuth[0], azimuth_cells)?,
            cell_index(cap.elevation[0], elevation_cells)?,
        ];
        let max_cell = [
            cell_index(cap.azimuth[1], azimuth_cells)?,
            cell_index(cap.elevation[1], elevation_cells)?,
        ];
        Some(TerrainOcclusionFootprint {
            min_cell,
            max_cell,
            nearest: cap.nearest,
        })
    }

    /// Returns the angular cap a bounding sphere covers, or `None` when it cannot
    /// be described by a rectangle on the grid.
    fn cap(&self, center: [f32; 3], radius: f32) -> Option<TerrainCap> {
        if !radius.is_finite() || radius < 0.0 {
            return None;
        }
        let offset = [
            center[0] - self.camera[0],
            center[1] - self.camera[1],
            center[2] - self.camera[2],
        ];
        let distance = length(offset);
        if !distance.is_finite() || distance <= radius || distance <= 0.0 {
            return None;
        }
        let half_angle = arcsine((radius / distance).clamp(0.0, 1.0));
        let elevation = elevation_of(offset);
        let azimuth = arctangent2(offset[0], offset[2]);
        let elevation_low = elevation - half_angle - ANGLE_SLACK;
        let elevation_high = elevation + half_angle + ANGLE_SLACK;
        if elevation_low <= -QUARTER_TURN || elevation_high >= QUARTER_TURN {
            // The cap crosses a pole; the rectangular grid cannot describe it.
            return None;
        }
        let widest = elevation_low.abs().max(elevation_high.abs());
        let widest_cosine = cosine(widest);
        if widest_cosine <= 0.0 {
            return None;
        }
        let azimuth_half = arcsine((sine(half_angle) / widest_cosine).clamp(0.0, 1.0));
        let azimuth_low = azimuth - azimuth_half - ANGLE_SLACK;
        let azimuth_high = azimuth + azimuth_half + ANGLE_SLACK;
        if azimuth_low <= -QUARTER_TURN || azimuth_high >= QUARTER_TURN {
            // The cap crosses the horizon; the near plane is not modelled here.
            return None;
        }
        Some(TerrainCap {
            azimuth: [azimuth_low, azimuth_high],
            elevation: [elevation_low, elevation_high],
            nearest: distance - radius,
        })
    }
}

impl Default for TerrainOcclusionPyramid {
    /// An empty pyramid for a camera at the origin: it claims nothing, so a
    /// caller that has not built one yet still draws every tile.
    fn default() -> Self {
        Self {
            camera: [0.0; 3],
            bodies: 0,
            skipped: 0,
            build_work: 0,
            levels: Vec::new(),
        }
    }
}

/// Rasterises one body into one level, returning the updated build work.
fn rasterise(
    solid: TerrainOccluderAabb,
    range: [f32; 4],
    azimuth_cells: u32,
    elevation_cells: u32,
    blocked_depth: &mut [f32],
    mut work: u64,
    limit: u64,
) -> Result<u64, TerrainOcclusionError> {
    let Some(azimuth_start) = cell_index(range[0], azimuth_cells) else {
        return Ok(work);
    };
    let Some(azimuth_end) = cell_index(range[1], azimuth_cells) else {
        return Ok(work);
    };
    let Some(elevation_start) = cell_index(range[2], elevation_cells) else {
        return Ok(work);
    };
    let Some(elevation_end) = cell_index(range[3], elevation_cells) else {
        return Ok(work);
    };
    for azimuth in azimuth_start..=azimuth_end {
        for elevation in elevation_start..=elevation_end {
            work += 1;
            if work > limit {
                return Err(TerrainOcclusionError::BuildWorkExceeded { work, limit });
            }
            let Some(cover) = cell_cover(azimuth, elevation, azimuth_cells, elevation_cells) else {
                continue;
            };
            let mut entry = 0.0_f32;
            let mut covered = true;
            for corner in cover.corners {
                match ray_entry(corner, solid) {
                    Some(depth) => entry = entry.max(depth),
                    None => {
                        covered = false;
                        break;
                    }
                }
            }
            if !covered {
                continue;
            }
            // `ray_entry` returns the entry parameter along the corner direction,
            // which is the entry *distance* divided by that direction's forward
            // cosine. Dividing by the cell's smallest forward cosine therefore
            // turns the bound into a distance no direction in the cell can
            // exceed; skipping this step would store a value smaller than the
            // real entry and cull tiles that are still in front of the rock.
            let bound = entry / cover.forward_cosine;
            let Some(slot) = blocked_depth.get_mut((elevation * azimuth_cells + azimuth) as usize)
            else {
                continue;
            };
            if bound > *slot {
                *slot = bound;
            }
        }
    }
    Ok(work)
}

/// One cell's tangent-plane cover: the four corners whose positive hull contains
/// every direction the cell sweeps, plus the smallest forward cosine in the cell.
struct TerrainCellCover {
    /// The four tangent-plane corners `(tan a, tan b / cos a, 1)`.
    corners: [[f32; 3]; 4],
    /// The smallest `cos a * cos b` inside the cell, used to turn a tangent-plane
    /// entry parameter back into a distance.
    forward_cosine: f32,
}

/// Returns the tangent-plane cover of one cell.
///
/// `None` means the cell touches a pole or the horizon, where `tan` diverges.
fn cell_cover(
    azimuth: u32,
    elevation: u32,
    azimuth_cells: u32,
    elevation_cells: u32,
) -> Option<TerrainCellCover> {
    let azimuth_span = GRID_SPAN / azimuth_cells as f32;
    let elevation_span = GRID_SPAN / elevation_cells as f32;
    let azimuth_low = -QUARTER_TURN + azimuth as f32 * azimuth_span;
    let azimuth_high = azimuth_low + azimuth_span;
    let elevation_low = -QUARTER_TURN + elevation as f32 * elevation_span;
    let elevation_high = elevation_low + elevation_span;
    let limit = QUARTER_TURN - POLE_MARGIN;
    if azimuth_low.abs() > limit
        || azimuth_high.abs() > limit
        || elevation_low.abs() > limit
        || elevation_high.abs() > limit
    {
        return None;
    }
    let widest_azimuth = azimuth_low.abs().max(azimuth_high.abs());
    let widest_elevation = elevation_low.abs().max(elevation_high.abs());
    let widest_cosine = cosine(widest_azimuth);
    let forward_cosine = widest_cosine * cosine(widest_elevation) * (1.0 - ANGLE_SLACK);
    if forward_cosine <= 0.0 {
        return None;
    }
    let tangent_low = tangent(elevation_low);
    let tangent_high = tangent(elevation_high);
    // `1 / cos a` only ever moves a tangent away from zero, so each corner has to
    // stretch outward on the side the division moves it: diving a positive
    // tangent only raises the top, and diving a negative one only lowers the
    // bottom. Stretching both sides would push the top edge above the cell's own
    // directions, which is exactly the unsafe direction.
    let y_low = tangent_low.min(tangent_low / widest_cosine) - ANGLE_SLACK;
    let y_high = tangent_high.max(tangent_high / widest_cosine) + ANGLE_SLACK;
    let x_low = tangent(azimuth_low) - ANGLE_SLACK;
    let x_high = tangent(azimuth_high) + ANGLE_SLACK;
    Some(TerrainCellCover {
        corners: [
            [x_low, y_low, 1.0],
            [x_low, y_high, 1.0],
            [x_high, y_low, 1.0],
            [x_high, y_high, 1.0],
        ],
        forward_cosine,
    })
}

/// Returns how far along `direction` the ray from the origin enters `solid`.
///
/// `direction` needs no unit length: the slab test is linear in it, so the entry
/// parameter is the one of the unnormalised direction, which is exactly what the
/// tangent-plane corners provide.
fn ray_entry(direction: [f32; 3], solid: TerrainOccluderAabb) -> Option<f32> {
    let mut enter = 0.0_f32;
    let mut exit = f32::INFINITY;
    for (axis, &component) in direction.iter().enumerate() {
        if component.abs() <= PARALLEL_EPSILON {
            if solid.min[axis] > 0.0 || solid.max[axis] < 0.0 {
                return None;
            }
            continue;
        }
        let inverse = 1.0 / component;
        let near = solid.min[axis] * inverse;
        let far = solid.max[axis] * inverse;
        let (near, far) = if near <= far {
            (near, far)
        } else {
            (far, near)
        };
        enter = enter.max(near);
        exit = exit.min(far);
        if enter > exit {
            return None;
        }
    }
    if exit <= 0.0 || enter <= 0.0 {
        return None;
    }
    Some(enter)
}

/// Returns the cell holding the whole `[low, high]` interval, if one does.
fn single_cell(low: f32, high: f32, cells: u32) -> Option<u32> {
    let low_cell = cell_index(low, cells)?;
    let high_cell = cell_index(high, cells)?;
    (low_cell == high_cell).then_some(low_cell)
}

/// Returns the index of the cell that contains `angle`.
fn cell_index(angle: f32, cells: u32) -> Option<u32> {
    let span = GRID_SPAN / cells as f32;
    let position = (angle + QUARTER_TURN) / span;
    if !position.is_finite() || position < 0.0 || position > cells as f32 {
        return None;
    }
    let index = position.floor() as u32;
    Some(index.min(cells.saturating_sub(1)))
}

/// Returns the azimuth and elevation range a box covers, in camera-relative space.
///
/// `None` when a corner is at or behind the camera's near plane, where the
/// silhouette wraps the horizon and a rectangular grid cannot describe it.
fn angular_range(solid: TerrainOccluderAabb) -> Option<[f32; 4]> {
    let mut azimuth_low = f32::INFINITY;
    let mut azimuth_high = f32::NEG_INFINITY;
    let mut horizontal_far = 0.0_f32;
    for index in 0..CORNER_COUNT {
        let corner = solid.corner(index);
        if corner[2] <= 0.0 {
            return None;
        }
        let azimuth = arctangent2(corner[0], corner[2]);
        azimuth_low = azimuth_low.min(azimuth);
        azimuth_high = azimuth_high.max(azimuth);
        horizontal_far = horizontal_far.max((corner[0] * corner[0] + corner[2] * corner[2]).sqrt());
    }
    // `elevation = atan2(y, h)` grows with `y` and, for negative `y`, grows with
    // `h` as well, so the two extrema are attained at different horizontal
    // distances: the box's lowest corner is steepest at the nearest horizontal
    // distance, and its highest corner is flattest at the farthest. Using the
    // nearest distance for both would leave the top edge of a body that hangs
    // below the camera uncovered, which is the unsafe direction.
    let horizontal_near = {
        let x = clamp_toward_zero(solid.min[0], solid.max[0]);
        let z = clamp_toward_zero(solid.min[2], solid.max[2]);
        (x * x + z * z).sqrt()
    };
    if horizontal_far <= 0.0 {
        return None;
    }
    let elevation_low = if solid.min[1] < 0.0 {
        arctangent2(solid.min[1], horizontal_near)
    } else {
        arctangent2(solid.min[1], horizontal_far)
    };
    let elevation_high = if solid.max[1] > 0.0 {
        arctangent2(solid.max[1], horizontal_near)
    } else {
        arctangent2(solid.max[1], horizontal_far)
    };
    Some([
        azimuth_low - ANGLE_SLACK,
        azimuth_high + ANGLE_SLACK,
        elevation_low - ANGLE_SLACK,
        elevation_high + ANGLE_SLACK,
    ])
}

/// Angular slack added to every derived bound before it is narrowed to `f32`.
///
/// The helpers below evaluate in `f64` because this workspace bans the `f32`
/// transcendental methods, and narrowing their results back to `f32` could move
/// a bound inward by an ulp. Each bound is widened by this slack instead, which
/// can only cost a missed rejection and never produces a wrong one.
const ANGLE_SLACK: f32 = 1.0e-5;

/// Returns the sine of an angle in radians.
fn sine(angle: f32) -> f32 {
    f64::from(angle).sin() as f32
}

/// Returns the cosine of an angle in radians.
fn cosine(angle: f32) -> f32 {
    f64::from(angle).cos() as f32
}

/// Returns the tangent of an angle in radians.
fn tangent(angle: f32) -> f32 {
    f64::from(angle).tan() as f32
}

/// Returns the angle whose sine is `value`.
fn arcsine(value: f32) -> f32 {
    f64::from(value).asin() as f32
}

/// Returns the angle of the vector `[x, y]`.
fn arctangent2(y: f32, x: f32) -> f32 {
    f64::from(y).atan2(f64::from(x)) as f32
}

/// Returns the component of a slab's `[min, max]` interval closest to zero.
fn clamp_toward_zero(min: f32, max: f32) -> f32 {
    if min > 0.0 {
        min
    } else if max < 0.0 {
        max
    } else {
        0.0
    }
}

/// Returns the elevation of a camera-relative offset.
fn elevation_of(offset: [f32; 3]) -> f32 {
    arctangent2(
        offset[1],
        (offset[0] * offset[0] + offset[2] * offset[2]).sqrt(),
    )
}

/// Returns the length of a vector.
fn length(vector: [f32; 3]) -> f32 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

/// Returns how many levels a finest cell count can be halved into.
fn usable_levels(cells: u32) -> u8 {
    let mut levels = 1_u8;
    while levels < 31 && (cells >> levels) >= 4 {
        levels += 1;
    }
    levels
}

#[cfg(test)]
#[path = "../text/unit/terrain_occlusion.rs"]
mod tests;
