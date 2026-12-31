//! Screen-error driven terrain tile LOD selection and streaming request planning.
//!
//! One plan call answers the only question a streaming terrain renderer has to
//! answer per frame: *which tiles do I draw, at which level, and what do I ask
//! the streaming system to load or drop?* The answer must be a deterministic
//! function of the camera, the planet, the resident ledger, and the budgets —
//! never of wall-clock time, hash iteration order, or a previous call's
//! incidental state.
//!
//! # The four stages
//!
//! ```text
//! 1. traverse   quadtree descent from the six face roots, culled by the frustum
//!               and the planet horizon, splitting while the screen-space error
//!               of the current level exceeds `max_screen_error_milli_px`
//! 2. constrain  iterative 2:1 refinement until no two adjacent tiles differ by
//!               more than one level (the seam modules cannot stitch more)
//! 3. hold       per-region hysteresis band plus residency gating: a region only
//!               leaves its current display level when the error crosses a
//!               band, and a finer level is only shown once all of it is resident
//! 4. request    `wanted` = target ∪ frame ∪ ladder neighbours; loads are
//!               `wanted \ resident`, unloads are `resident \ (wanted ∪ band)`
//! ```
//!
//! # Screen-space error
//!
//! A tile at level `l` discretises a face quarter-arc into `2^l` edges of
//! `cells_per_edge` cells each, so one cell spans
//!
//! ```text
//! q(l) = ceil(R * (pi/2) / (2^l * cells))        [micrometres]
//! e(l) = ceil(q(l) * pixels_per_radian * 1000 / distance)   [milli-pixels]
//! ```
//!
//! `q` is the geometric error of the level and doubles with every coarser level,
//! which is what makes the level search a single monotone scan. `(pi/2)` is the
//! integer ratio [`LOD_SELECT_HALF_PI_Q9`]/[`LOD_SELECT_HALF_PI_Q9_ONE`], rounded
//! *up*, so the error estimate is conservative: it can pick a slightly finer
//! level than strictly necessary but never a coarser one. `pixels_per_radian`
//! arrives as Q16.16 integers because a caller-side `tan(fov/2)` would make the
//! level depend on the platform's transcendental library.
//!
//! # Hysteresis
//!
//! The target level of a region is the coarsest level whose screen error fits
//! the budget. That raw target flips between `l` and `l+1` when the camera
//! drifts across one boundary, and every flip is a visible resolution pop plus a
//! stream request. [`resolve_candidate_level`] therefore keeps the current
//! display level while it is inside a band: promotion needs the current error to
//! exceed `max * (1 + band)` and demotion needs the next coarser level to sit
//! below `max * (1 - band)`. Between those two thresholds nothing moves, so a
//! camera that oscillates inside the band produces exactly zero transitions.
//!
//! # 2:1 adjacency
//!
//! [`crate::dc_lod_transition`], [`crate::dc_lod_multilevel`] and
//! [`crate::face_seam`] are built for a one-level ladder step; handing them a
//! 3-level difference is an unsupported input, not a visual bug. Stage 2 refines
//! every coarse side of a `delta >= 2` pair by exactly one level per pass and
//! repeats until a pass changes nothing. Each pass raises the sum of the tile
//! levels by at least `3 * level + 4` per split, so the loop is monotone and is
//! additionally guarded at `max_lod + 1` iterations; a guard trip is
//! [`LodSelectError::ConstraintIterationLimit`] and never a returned plan. The
//! finished target set is then re-checked pairwise by
//! [`verify_two_to_one`] before the plan is built, so an unverified 2:1 claim
//! cannot escape this module.
//!
//! # Frame set versus target set
//!
//! The *target* set is the allocation the error model and the 2:1 rule agree on;
//! it is what gets requested. The *frame* set is what can be drawn right now. It
//! is a coarsening of the target wherever the finer level is not resident yet
//! (draw the parent until all children arrive) and may be one level finer than
//! the target while the hysteresis band holds an already-resident finer level.
//!
//! Consequence, stated plainly: while a region's children are still loading the
//! frame set can contain a boundary with a `delta >= 2` step. Drawing nothing
//! there would be a hole in the world, and drawing unloaded geometry is
//! impossible, so the plan draws the resident parent and reports the boundary in
//! [`TerrainLodPlan::pending_seams`] together with the load requests that end
//! it. [`TerrainLodPlan::verify`] enforces that every pending seam is explained
//! by a request, and that `pending_seams` is empty whenever the frame set equals
//! the target set.
//!
//! # Budgets and fail-closed behaviour
//!
//! `max_tiles`, `max_requests`, `max_transitions`, and `max_work` are all
//! enforced. None of them degrade silently: the crate could clamp the request
//! set to fit, but a clamped request set would leave the seam system with
//! neighbours nobody asked for, so every overrun is
//! [`LodSelectError::BudgetExceeded`] with the offending dimension. Rejection
//! happens before any ledger mutation — [`select_terrain_lod`] takes the ledger
//! by shared reference, and [`TerrainLodLedger::apply`] verifies the whole plan
//! before it writes anything, so a refused plan leaves the ledger bit-identical.
//!
//! # Determinism
//!
//! Every container is a `BTreeMap`/`BTreeSet` or a sorted `Vec`; tile ordering is
//! [`TileKey`]'s stable order; ties are impossible because keys are unique. The
//! only floating point is the f64 frustum/horizon/AABB evaluation, which is used
//! for comparisons only and always with a millimetre margin on the conservative
//! side (see [`LOD_SELECT_BOUNDS_SLACK_MM`]), and `libm` square roots/ceilings
//! for the distance. All level decisions, sort keys, and the report fingerprint
//! are integers.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::cube_sphere::CubeFace;
use crate::terrain_collision_lod::{fold, FNV_OFFSET};
use crate::tile::{TileEdge, TileKey, MAX_TILE_LEVEL};

/// Wire/semantic version of the LOD selection plan and its fingerprint.
pub const TERRAIN_LOD_SELECT_VERSION: u32 = 1;

/// Tag mixed into the plan fingerprint so a plan digest cannot alias another
/// artefact's digest.
pub const TERRAIN_LOD_SELECT_TAG: u64 = 0x7465_7272_6169_6e5f;

/// Number of cube-sphere faces this planner accepts.
pub const LOD_SELECT_FACE_COUNT: u8 = 6;

/// Largest accepted planet radius, in millimetres (10^9 m).
pub const LOD_SELECT_MAX_RADIUS_MM: i64 = 1_000_000_000_000;

/// Largest accepted number of cells per tile edge.
pub const LOD_SELECT_MAX_CELLS_PER_EDGE: u32 = 256;

/// Numerator of the `pi/2` ratio, in units of [`LOD_SELECT_HALF_PI_Q9_ONE`].
///
/// `pi/2 = 1.57079632679...`; this constant is `1.570796327`, i.e. rounded up on
/// purpose so [`TerrainLodSelectConfig::geometric_error_um`] never underestimates
/// the discretisation error.
pub const LOD_SELECT_HALF_PI_Q9: i128 = 1_570_796_327;

/// Denominator of the `pi/2` ratio.
pub const LOD_SELECT_HALF_PI_Q9_ONE: i128 = 1_000_000_000;

/// Milli-pixels per pixel.
pub const LOD_SELECT_MILLI_PIXELS: i128 = 1_000;

/// Fixed-point one of [`TerrainLodSelectConfig::pixels_per_radian_q16`].
pub const LOD_SELECT_PIXELS_PER_RADIAN_Q16: i64 = 65_536;

/// Hysteresis band numerator: promotion needs `e > max * (1 + 1/8)`.
pub const LOD_SELECT_BAND_NUM: i64 = 1;

/// Hysteresis band denominator.
pub const LOD_SELECT_BAND_DEN: i64 = 8;

/// How many levels finer than the error-model target a display may be held.
///
/// The band only has to absorb the jitter of a static camera, so a single level
/// of hold is enough: an error-model target that moves by one level is exactly
/// what the band is designed to swallow. Holding more levels would multiply the
/// tile count of a held frame by four per extra level, and a large pull-back
/// would keep drawing detail that the budget no longer pays for.
pub const LOD_SELECT_HOLD_LEVELS: u8 = 1;

/// Upper bound on the tiles the frame builder may visit while it carves the
/// frame set into a partition.
///
/// Carving descends one level per split, so a frame whose coarse tiles sit five
/// levels above its fine ones needs about twenty visits; the bound is generous
/// so that a legitimate frame is never refused, and the work budget stays the
/// dimension that actually limits the plan.
pub const LOD_SELECT_PARTITION_PASSES: u32 = 4096;

/// Largest level difference the seam modules can stitch: the 2:1 ladder rule.
pub const LOD_SELECT_MAX_NEIGHBOR_DELTA: u8 = 1;

/// Base margin, in millimetres, added to every conservative tile bound.
///
/// The bound is inflated by `max(this, radius_mm / 1e6)` so that it always covers
/// the f32 cube-sphere direction precision of the mesh builders plus the integer
/// rounding of this module. Inflating on the conservative side means a borderline
/// tile is drawn, never dropped.
pub const LOD_SELECT_BOUNDS_SLACK_MM: i64 = 2;

/// Work units charged before one quadtree node is examined.
pub const LOD_SELECT_WORK_PER_TILE: u64 = 32;

/// Work units charged for one neighbour probe during constraint solving.
pub const LOD_SELECT_WORK_PER_NEIGHBOR: u64 = 8;

/// Work units charged for one pairwise adjacency test or one ledger containment
/// query.
pub const LOD_SELECT_WORK_PER_PAIR: u64 = 1;

/// Work units charged for one emitted request.
pub const LOD_SELECT_WORK_PER_REQUEST: u64 = 2;

/// Why a plan could not be produced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LodSelectError {
    /// A camera, frustum, or configuration value was NaN or infinite.
    NonFinite,
    /// The planet radius was zero, negative, or above
    /// [`LOD_SELECT_MAX_RADIUS_MM`].
    RadiusOutOfRange {
        /// The rejected radius, in millimetres.
        radius_mm: i64,
    },
    /// The face count is not [`LOD_SELECT_FACE_COUNT`]; the cube-sphere has six.
    UnsupportedFaceCount {
        /// The rejected face count.
        faces: u8,
    },
    /// `cells_per_edge` was zero or above [`LOD_SELECT_MAX_CELLS_PER_EDGE`].
    CellsPerEdgeOutOfRange {
        /// The rejected cell count.
        cells: u32,
    },
    /// `max_screen_error_milli_px` was not positive.
    MaxScreenErrorOutOfRange {
        /// The rejected threshold, in milli-pixels.
        milli_px: i64,
    },
    /// `pixels_per_radian_q16` was not positive.
    PixelsPerRadianOutOfRange {
        /// The rejected value, in Q16.16.
        q16: i64,
    },
    /// `max_lod` exceeded [`MAX_TILE_LEVEL`].
    MaxLodOutOfRange {
        /// The rejected level.
        max_lod: u8,
    },
    /// The camera was below the planet surface, where no terrain is visible and
    /// the horizon test has no solution.
    CameraInsidePlanet,
    /// A budget was exhausted. `required` is the demand at the point of refusal.
    BudgetExceeded {
        /// Which of the four dimensions was exhausted.
        dimension: BudgetDimension,
        /// The demand that exceeded `limit`.
        required: u64,
        /// The configured limit.
        limit: u64,
    },
    /// The 2:1 refinement did not reach a fixed point within `max_lod + 1`
    /// passes.
    ConstraintIterationLimit {
        /// The pass count that tripped the guard.
        passes: u32,
    },
    /// A finished tile set still contained a `delta >= 2` pair, so the 2:1 claim
    /// could not be verified.
    ConstraintViolation {
        /// The coarser tile of the offending pair.
        coarse: TileKey,
        /// The finer tile of the offending pair.
        fine: TileKey,
    },
    /// Two tiles of a partition overlapped, so the frame set is not a partition.
    OverlappingTiles {
        /// The coarser tile of the overlapping pair.
        coarse: TileKey,
        /// The finer tile of the overlapping pair.
        fine: TileKey,
    },
    /// The ledger's displayed tiles overlap each other, so "the displayed level
    /// of a region" is not defined.
    DisplayOverlap {
        /// The coarser of the two displayed tiles.
        coarse: TileKey,
        /// The finer of the two displayed tiles.
        fine: TileKey,
    },
}

/// The four independent budget dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetDimension {
    /// Distinct tiles in the target or frame set.
    Tiles,
    /// Load plus unload requests.
    Requests,
    /// Regions whose displayed level changed.
    Transitions,
    /// Abstract work units.
    Work,
}

impl BudgetDimension {
    /// Stable label for logs and fingerprints.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tiles => "tiles",
            Self::Requests => "requests",
            Self::Transitions => "transitions",
            Self::Work => "work",
        }
    }
}

/// Planet and projection parameters shared by every plan call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainLodSelectConfig {
    radius_mm: i64,
    face_count: u8,
    cells_per_edge: u32,
    max_screen_error_milli_px: i64,
    pixels_per_radian_q16: i64,
    max_lod: u8,
}

impl TerrainLodSelectConfig {
    /// Creates a validated configuration.
    ///
    /// `pixels_per_radian_q16` is the vertical pixels-per-radian of the
    /// projection in Q16.16; build it with
    /// [`Self::pixels_per_radian_q16_from_fov`] when only a field of view is
    /// known.
    pub fn new(
        radius_mm: i64,
        face_count: u8,
        cells_per_edge: u32,
        max_screen_error_milli_px: i64,
        pixels_per_radian_q16: i64,
        max_lod: u8,
    ) -> Result<Self, LodSelectError> {
        if radius_mm <= 0 || radius_mm > LOD_SELECT_MAX_RADIUS_MM {
            return Err(LodSelectError::RadiusOutOfRange { radius_mm });
        }
        if face_count != LOD_SELECT_FACE_COUNT {
            return Err(LodSelectError::UnsupportedFaceCount { faces: face_count });
        }
        if cells_per_edge == 0 || cells_per_edge > LOD_SELECT_MAX_CELLS_PER_EDGE {
            return Err(LodSelectError::CellsPerEdgeOutOfRange {
                cells: cells_per_edge,
            });
        }
        if max_screen_error_milli_px <= 0 {
            return Err(LodSelectError::MaxScreenErrorOutOfRange {
                milli_px: max_screen_error_milli_px,
            });
        }
        if pixels_per_radian_q16 <= 0 {
            return Err(LodSelectError::PixelsPerRadianOutOfRange {
                q16: pixels_per_radian_q16,
            });
        }
        if max_lod > MAX_TILE_LEVEL {
            return Err(LodSelectError::MaxLodOutOfRange { max_lod });
        }
        Ok(Self {
            radius_mm,
            face_count,
            cells_per_edge,
            max_screen_error_milli_px,
            pixels_per_radian_q16,
            max_lod,
        })
    }

    /// Converts a vertical field of view and viewport height into Q16.16
    /// pixels-per-radian.
    ///
    /// The tangent comes from `libm` rather than the platform's libm so the
    /// round trip is bit-identical on every target, and the value is rounded up
    /// so the derived screen error is never underestimated.
    pub fn pixels_per_radian_q16_from_fov(
        viewport_height_px: u32,
        fov_y_rad: f64,
    ) -> Result<i64, LodSelectError> {
        if viewport_height_px == 0 || !fov_y_rad.is_finite() {
            return Err(LodSelectError::NonFinite);
        }
        let tan_half = libm::tan(fov_y_rad * 0.5);
        if !tan_half.is_finite() || tan_half <= 0.0 {
            return Err(LodSelectError::NonFinite);
        }
        let pixels_per_radian = f64::from(viewport_height_px) / (2.0 * tan_half) * 65_536.0;
        if !pixels_per_radian.is_finite() || pixels_per_radian <= 0.0 {
            return Err(LodSelectError::NonFinite);
        }
        let rounded = libm::ceil(pixels_per_radian);
        if rounded > i64::MAX as f64 {
            return Err(LodSelectError::NonFinite);
        }
        Ok(rounded as i64)
    }

    /// Returns the planet radius, in millimetres.
    #[must_use]
    pub const fn radius_mm(self) -> i64 {
        self.radius_mm
    }

    /// Returns the number of cube-sphere faces.
    #[must_use]
    pub const fn face_count(self) -> u8 {
        self.face_count
    }

    /// Returns the number of cells along one tile edge.
    #[must_use]
    pub const fn cells_per_edge(self) -> u32 {
        self.cells_per_edge
    }

    /// Returns the screen-space error budget, in milli-pixels.
    #[must_use]
    pub const fn max_screen_error_milli_px(self) -> i64 {
        self.max_screen_error_milli_px
    }

    /// Returns the projection scale, in Q16.16 pixels per radian.
    #[must_use]
    pub const fn pixels_per_radian_q16(self) -> i64 {
        self.pixels_per_radian_q16
    }

    /// Returns the hard LOD ceiling of this configuration.
    #[must_use]
    pub const fn max_lod(self) -> u8 {
        self.max_lod
    }

    /// Returns the inclusive promotion threshold: the band above the budget.
    #[must_use]
    pub const fn keep_threshold_milli_px(self) -> i64 {
        self.max_screen_error_milli_px
            + self.max_screen_error_milli_px * LOD_SELECT_BAND_NUM / LOD_SELECT_BAND_DEN
    }

    /// Returns the inclusive demotion threshold: the band below the budget.
    #[must_use]
    pub const fn release_threshold_milli_px(self) -> i64 {
        self.max_screen_error_milli_px
            - self.max_screen_error_milli_px * LOD_SELECT_BAND_NUM / LOD_SELECT_BAND_DEN
    }

    /// Returns the geometric error of one tile at `level`, in micrometres.
    ///
    /// This is the arc length of one cell of the level's lattice,
    /// `ceil(R * (pi/2) / (2^level * cells))`, which is the error a level-`level`
    /// tile contributes before bilinear/bicubic reconstruction.
    pub fn geometric_error_um(self, level: u8) -> Result<i64, LodSelectError> {
        if level > MAX_TILE_LEVEL {
            return Err(LodSelectError::MaxLodOutOfRange { max_lod: level });
        }
        let numerator =
            i128::from(self.radius_mm) * LOD_SELECT_MILLI_PIXELS * LOD_SELECT_HALF_PI_Q9;
        let denominator =
            LOD_SELECT_HALF_PI_Q9_ONE * (1_i128 << level) * i128::from(self.cells_per_edge);
        let value = ceil_div_i128(numerator, denominator).max(1);
        if value > i128::from(i64::MAX) {
            return Err(LodSelectError::NonFinite);
        }
        Ok(value as i64)
    }

    /// Returns a stable digest of the configuration.
    #[must_use]
    pub fn fingerprint(self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fold(hash, TERRAIN_LOD_SELECT_TAG);
        hash = fold(hash, u64::from(TERRAIN_LOD_SELECT_VERSION));
        hash = fold(hash, self.radius_mm as u64);
        hash = fold(hash, u64::from(self.face_count));
        hash = fold(hash, u64::from(self.cells_per_edge));
        hash = fold(hash, self.max_screen_error_milli_px as u64);
        hash = fold(hash, self.pixels_per_radian_q16 as u64);
        fold(hash, u64::from(self.max_lod))
    }
}

/// A conservative axis-aligned box in signed millimetres.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TileBoundsMm {
    min: [i64; 3],
    max: [i64; 3],
}

impl TileBoundsMm {
    /// Creates a box from its low and high corners.
    ///
    /// The caller owns the `min <= max` contract. Nothing in the culling test
    /// assumes it: a malformed box projects to a wider interval and is kept
    /// rather than dropped, so validation here would only refuse work the
    /// caller can safely ask for.
    #[must_use]
    pub const fn new(min: [i64; 3], max: [i64; 3]) -> Self {
        Self { min, max }
    }

    /// Returns the low corner.
    #[must_use]
    pub const fn min(self) -> [i64; 3] {
        self.min
    }

    /// Returns the high corner.
    #[must_use]
    pub const fn max(self) -> [i64; 3] {
        self.max
    }
}

/// Six inward half-spaces. A point `p` is inside a plane when
/// `dot(normal, p) + offset >= 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodSelectFrustum {
    planes: [[f64; 4]; 6],
}

impl LodSelectFrustum {
    /// Builds a frustum from six inward half-spaces, normalising each normal.
    ///
    /// Degenerate input (NaN, a zero normal, or an infinite offset) is refused
    /// instead of silently collapsing the frustum.
    pub fn from_half_spaces(planes: [[f64; 4]; 6]) -> Result<Self, LodSelectError> {
        let mut normalized = [[0.0_f64; 4]; 6];
        for (slot, plane) in normalized.iter_mut().zip(planes.iter()) {
            if plane.iter().any(|value| !value.is_finite()) {
                return Err(LodSelectError::NonFinite);
            }
            let length =
                libm::sqrt(plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]);
            if !length.is_finite() || length <= 0.0 {
                return Err(LodSelectError::NonFinite);
            }
            *slot = [
                plane[0] / length,
                plane[1] / length,
                plane[2] / length,
                plane[3] / length,
            ];
        }
        Ok(Self { planes: normalized })
    }

    /// Builds a symmetric perspective frustum from a camera basis.
    ///
    /// `forward` points along the view direction, `up` is the roll reference;
    /// both are re-orthonormalised. `near_mm`/`far_mm` are distances from the
    /// eye along `forward`. The six planes are exact half-spaces of the
    /// perspective volume, so the frustum itself adds no error — the millimetre
    /// margin lives in [`Self::culls`].
    pub fn from_perspective(
        eye_mm: [i64; 3],
        forward: [f64; 3],
        up: [f64; 3],
        fov_y_rad: f64,
        aspect: f64,
        near_mm: i64,
        far_mm: i64,
    ) -> Result<Self, LodSelectError> {
        if forward
            .iter()
            .chain(up.iter())
            .any(|value| !value.is_finite())
            || !fov_y_rad.is_finite()
            || !aspect.is_finite()
        {
            return Err(LodSelectError::NonFinite);
        }
        if near_mm <= 0 || far_mm <= near_mm || aspect <= 0.0 {
            return Err(LodSelectError::NonFinite);
        }
        if fov_y_rad <= 0.0 || fov_y_rad >= core::f64::consts::PI {
            return Err(LodSelectError::NonFinite);
        }
        let forward = normalise3(forward)?;
        let right = cross3(forward, up);
        let right = normalise3(right)?;
        let true_up = cross3(right, forward);
        let tan_half = libm::tan(fov_y_rad * 0.5);
        if !tan_half.is_finite() || tan_half <= 0.0 {
            return Err(LodSelectError::NonFinite);
        }
        let tan_horizontal = tan_half * aspect;
        let eye = [eye_mm[0] as f64, eye_mm[1] as f64, eye_mm[2] as f64];
        let scale = |vector: [f64; 3], factor: f64| {
            [vector[0] * factor, vector[1] * factor, vector[2] * factor]
        };
        let add = |a: [f64; 3], b: [f64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let subtract = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // A plane through the eye with inward normal `normal`.
        let plane = |normal: [f64; 3]| -> [f64; 4] {
            [normal[0], normal[1], normal[2], -dot3(normal, eye)]
        };
        let near_plane = {
            let base = plane(forward);
            [base[0], base[1], base[2], base[3] - near_mm as f64]
        };
        let far_plane = {
            let base = plane(scale(forward, -1.0));
            [base[0], base[1], base[2], base[3] + far_mm as f64]
        };
        let right_plane = normalise3(subtract(scale(forward, tan_horizontal), right))?;
        let left_plane = normalise3(add(scale(forward, tan_horizontal), right))?;
        let top_plane = normalise3(subtract(scale(forward, tan_half), true_up))?;
        let bottom_plane = normalise3(add(scale(forward, tan_half), true_up))?;
        Self::from_half_spaces([
            near_plane,
            far_plane,
            plane(right_plane),
            plane(left_plane),
            plane(top_plane),
            plane(bottom_plane),
        ])
    }

    /// Returns the six normalised half-spaces.
    #[must_use]
    pub const fn planes(self) -> [[f64; 4]; 6] {
        self.planes
    }

    /// Returns `true` only when the box is **provably** entirely outside.
    ///
    /// The test projects the box onto each plane normal and takes the *farthest*
    /// corner; the box is culled only when even that corner is behind the plane
    /// by more than the conservative slack. Culling therefore never drops a box
    /// that touches or crosses a plane, which is the "draw too much rather than
    /// too little" direction the caller needs.
    #[must_use]
    pub fn culls(self, bounds: &TileBoundsMm, slack_mm: f64) -> bool {
        let low = [
            bounds.min[0] as f64,
            bounds.min[1] as f64,
            bounds.min[2] as f64,
        ];
        let high = [
            bounds.max[0] as f64,
            bounds.max[1] as f64,
            bounds.max[2] as f64,
        ];
        for plane in self.planes {
            let mut farthest = 0.0;
            for axis in 0..3 {
                let candidate_low = plane[axis] * low[axis];
                let candidate_high = plane[axis] * high[axis];
                farthest += if candidate_low > candidate_high {
                    candidate_low
                } else {
                    candidate_high
                };
            }
            if farthest + plane[3] < -slack_mm {
                return true;
            }
        }
        false
    }
}

/// The camera this planner is called with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodSelectCamera {
    position_mm: [i64; 3],
    frustum: LodSelectFrustum,
}

impl LodSelectCamera {
    /// Creates a camera from a signed-millimetre position and a frustum.
    pub fn new(position_mm: [i64; 3], frustum: LodSelectFrustum) -> Result<Self, LodSelectError> {
        Ok(Self {
            position_mm,
            frustum,
        })
    }

    /// Returns the camera position, in signed millimetres.
    #[must_use]
    pub const fn position_mm(self) -> [i64; 3] {
        self.position_mm
    }

    /// Returns the frustum.
    #[must_use]
    pub const fn frustum(self) -> LodSelectFrustum {
        self.frustum
    }
}

/// The four independent budgets of one plan call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LodSelectBudget {
    max_tiles: u32,
    max_requests: u32,
    max_transitions: u32,
    max_work: u64,
}

impl LodSelectBudget {
    /// Creates a budget. A zero in any dimension refuses every non-empty plan,
    /// which is a legal configuration, not an error.
    #[must_use]
    pub const fn new(
        max_tiles: u32,
        max_requests: u32,
        max_transitions: u32,
        max_work: u64,
    ) -> Self {
        Self {
            max_tiles,
            max_requests,
            max_transitions,
            max_work,
        }
    }

    /// Returns the tile ceiling.
    #[must_use]
    pub const fn max_tiles(self) -> u32 {
        self.max_tiles
    }

    /// Returns the request ceiling.
    #[must_use]
    pub const fn max_requests(self) -> u32 {
        self.max_requests
    }

    /// Returns the transition ceiling.
    #[must_use]
    pub const fn max_transitions(self) -> u32 {
        self.max_transitions
    }

    /// Returns the work ceiling.
    #[must_use]
    pub const fn max_work(self) -> u64 {
        self.max_work
    }

    /// Returns a copy with the tile ceiling replaced.
    #[must_use]
    pub const fn with_max_tiles(self, max_tiles: u32) -> Self {
        Self { max_tiles, ..self }
    }

    /// Returns a copy with the request ceiling replaced.
    #[must_use]
    pub const fn with_max_requests(self, max_requests: u32) -> Self {
        Self {
            max_requests,
            ..self
        }
    }

    /// Returns a copy with the transition ceiling replaced.
    #[must_use]
    pub const fn with_max_transitions(self, max_transitions: u32) -> Self {
        Self {
            max_transitions,
            ..self
        }
    }

    /// Returns a copy with the work ceiling replaced.
    #[must_use]
    pub const fn with_max_work(self, max_work: u64) -> Self {
        Self { max_work, ..self }
    }
}

/// One incoherent plan call: configuration, camera, and budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodSelectRequest {
    config: TerrainLodSelectConfig,
    camera: LodSelectCamera,
    budget: LodSelectBudget,
}

impl LodSelectRequest {
    /// Creates a request.
    #[must_use]
    pub const fn new(
        config: TerrainLodSelectConfig,
        camera: LodSelectCamera,
        budget: LodSelectBudget,
    ) -> Self {
        Self {
            config,
            camera,
            budget,
        }
    }

    /// Returns the configuration.
    #[must_use]
    pub const fn config(self) -> TerrainLodSelectConfig {
        self.config
    }

    /// Returns the camera.
    #[must_use]
    pub const fn camera(self) -> LodSelectCamera {
        self.camera
    }

    /// Returns the budgets.
    #[must_use]
    pub const fn budget(self) -> LodSelectBudget {
        self.budget
    }
}

/// One resident tile in [`TerrainLodLedger`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LedgerTile {
    displayed: bool,
}

impl LedgerTile {
    /// Returns whether the tile is currently displayed.
    #[must_use]
    pub const fn displayed(self) -> bool {
        self.displayed
    }
}

/// The streaming ledger: which tiles are resident, which of them are on screen,
/// and which regions have a level ceiling.
///
/// "Resident" means the CPU-side representation exists and can be turned into a
/// draw. "Displayed" means it was drawn in the last committed frame. The
/// displayed tiles of a consistent ledger form a partition of the drawn region;
/// [`Self::validate_display_partition`] checks that, and every plan call checks
/// it before reading the ledger.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TerrainLodLedger {
    tiles: BTreeMap<TileKey, LedgerTile>,
    caps: BTreeMap<TileKey, u8>,
}

impl TerrainLodLedger {
    /// Creates an empty ledger: nothing resident, nothing drawn.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tiles: BTreeMap::new(),
            caps: BTreeMap::new(),
        }
    }

    /// Creates a ledger whose six face roots are resident and displayed.
    ///
    /// This is the cold-start frame of a planet: the coarsest possible
    /// partition, ready to be refined.
    #[must_use]
    pub fn with_displayed_roots() -> Self {
        let mut ledger = Self::new();
        for face in CubeFace::ALL {
            ledger.insert_displayed(TileKey::root(face));
        }
        ledger
    }

    /// Returns the number of resident tiles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Returns whether the ledger holds no resident tile.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Returns the resident tiles in stable order.
    pub fn resident(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.tiles.keys().copied()
    }

    /// Returns the displayed tiles in stable order.
    pub fn displayed(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.tiles
            .iter()
            .filter(|(_, tile)| tile.displayed)
            .map(|(key, _)| *key)
    }

    /// Returns whether `tile` is resident.
    #[must_use]
    pub fn is_resident(&self, tile: TileKey) -> bool {
        self.tiles.contains_key(&tile)
    }

    /// Returns whether `tile` is resident and displayed.
    #[must_use]
    pub fn is_displayed(&self, tile: TileKey) -> bool {
        self.tiles.get(&tile).is_some_and(|entry| entry.displayed)
    }

    /// Inserts a resident tile that is not displayed. Returns whether it was new.
    pub fn insert(&mut self, tile: TileKey) -> bool {
        self.tiles
            .insert(tile, LedgerTile { displayed: false })
            .is_none()
    }

    /// Inserts a resident tile and marks it displayed. Returns whether it was new.
    pub fn insert_displayed(&mut self, tile: TileKey) -> bool {
        match self.tiles.get_mut(&tile) {
            Some(entry) => {
                entry.displayed = true;
                false
            }
            None => {
                self.tiles.insert(tile, LedgerTile { displayed: true });
                true
            }
        }
    }

    /// Removes a resident tile. Returns whether it was present.
    pub fn remove(&mut self, tile: TileKey) -> bool {
        self.tiles.remove(&tile).is_some()
    }

    /// Sets the displayed flag of a resident tile.
    ///
    /// Returns `false` when the tile is not resident; the ledger is never asked
    /// to display geometry it does not have.
    pub fn set_displayed(&mut self, tile: TileKey, displayed: bool) -> bool {
        match self.tiles.get_mut(&tile) {
            Some(entry) => {
                entry.displayed = displayed;
                true
            }
            None => false,
        }
    }

    /// Sets a per-region LOD ceiling. A cap only ever lowers the reachable level.
    pub fn set_level_cap(&mut self, tile: TileKey, max_lod: u8) {
        self.caps.insert(tile, max_lod.min(MAX_TILE_LEVEL));
    }

    /// Removes a per-region LOD ceiling. Returns whether one was present.
    pub fn remove_level_cap(&mut self, tile: TileKey) -> bool {
        self.caps.remove(&tile).is_some()
    }

    /// Returns the LOD ceiling that applies to `tile`: the lowest cap on the
    /// tile or any of its ancestors, or [`MAX_TILE_LEVEL`] when uncapped.
    #[must_use]
    pub fn level_cap(&self, tile: TileKey) -> u8 {
        let mut cap = MAX_TILE_LEVEL;
        let mut cursor = Some(tile);
        while let Some(current) = cursor {
            if let Some(entry) = self.caps.get(&current) {
                cap = cap.min(*entry);
            }
            cursor = current.parent();
        }
        cap
    }

    /// Returns the level of the displayed tile covering `tile`'s region.
    ///
    /// The covering tile is either an ancestor-or-self (a coarse hold) or a
    /// descendant (a still-finer frame); the coarsest descendant level is used so
    /// a region is reported at the detail its weakest part has. Returns `None`
    /// when the region is not drawn at all.
    #[must_use]
    pub fn display_level_covering(&self, tile: TileKey) -> Option<u8> {
        let mut cursor = Some(tile);
        while let Some(current) = cursor {
            if self.is_displayed(current) {
                return Some(current.level());
            }
            cursor = current.parent();
        }
        let mut best: Option<u8> = None;
        for (key, entry) in &self.tiles {
            if entry.displayed && tile_contains(tile, *key) {
                best = Some(match best {
                    Some(level) => level.min(key.level()),
                    None => key.level(),
                });
            }
        }
        best
    }

    /// Verifies that displayed tiles do not overlap.
    ///
    /// A frame that drew a tile and its own child would leave "the displayed
    /// level of this region" undefined, and every hysteresis decision downstream
    /// would be arbitrary, so this is refused rather than guessed.
    pub fn validate_display_partition(&self) -> Result<(), LodSelectError> {
        for (key, entry) in &self.tiles {
            if !entry.displayed {
                continue;
            }
            let mut cursor = key.parent();
            while let Some(current) = cursor {
                if self.is_displayed(current) {
                    return Err(LodSelectError::DisplayOverlap {
                        coarse: current,
                        fine: *key,
                    });
                }
                cursor = current.parent();
            }
        }
        Ok(())
    }

    /// Returns a stable digest of the ledger.
    ///
    /// Used by tests and by callers that want to prove a refused plan left the
    /// ledger byte-identical.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fold(hash, TERRAIN_LOD_SELECT_TAG);
        hash = fold(hash, TERRAIN_LOD_SELECT_VERSION as u64);
        for (key, entry) in &self.tiles {
            hash = fold_tile(hash, *key);
            hash = fold(hash, u64::from(entry.displayed));
        }
        hash = fold(hash, self.tiles.len() as u64);
        for (key, cap) in &self.caps {
            hash = fold_tile(hash, *key);
            hash = fold(hash, u64::from(*cap));
        }
        fold(hash, self.caps.len() as u64)
    }

    /// Applies a verified plan, atomically.
    ///
    /// The plan is verified against `request` and *this* ledger first; only then
    /// are unloads removed, loads inserted, and the display set replaced. A plan
    /// that fails verification leaves the ledger bit-identical, which is what
    /// makes a budget refusal safe to retry with wider limits.
    pub fn apply(
        &mut self,
        plan: &TerrainLodPlan,
        request: &LodSelectRequest,
    ) -> Result<LedgerReceipt, LodSelectError> {
        plan.verify(request, self)?;
        let mut removed = 0_u32;
        for tile in &plan.unloads {
            if self.remove(*tile) {
                removed += 1;
            }
        }
        let mut inserted = 0_u32;
        for tile in &plan.loads {
            if self.insert(*tile) {
                inserted += 1;
            }
        }
        for entry in self.tiles.values_mut() {
            entry.displayed = false;
        }
        let mut displayed = 0_u32;
        for tile in plan.frame_tiles() {
            if self.set_displayed(tile.tile(), true) {
                displayed += 1;
            }
        }
        Ok(LedgerReceipt {
            inserted,
            removed,
            displayed,
            resident_after: self.tiles.len() as u32,
        })
    }
}

/// What [`TerrainLodLedger::apply`] changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LedgerReceipt {
    inserted: u32,
    removed: u32,
    displayed: u32,
    resident_after: u32,
}

impl LedgerReceipt {
    /// Returns the number of newly resident tiles.
    #[must_use]
    pub const fn inserted(self) -> u32 {
        self.inserted
    }

    /// Returns the number of evicted tiles.
    #[must_use]
    pub const fn removed(self) -> u32 {
        self.removed
    }

    /// Returns the number of displayed tiles after the commit.
    #[must_use]
    pub const fn displayed(self) -> u32 {
        self.displayed
    }

    /// Returns the resident tile count after the commit.
    #[must_use]
    pub const fn resident_after(self) -> u32 {
        self.resident_after
    }
}

/// Why one frame tile is in the plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TileDisposition {
    /// Resident, drawn at the level the error model asked for.
    Displayed,
    /// Resident and drawn, but coarser than the target: the finer level is not
    /// fully resident yet, so the parent is held to keep the world covered.
    HeldCoarser,
    /// Resident and drawn, but finer than the target: the hysteresis band has not
    /// released it yet.
    HeldFiner,
    /// Not resident, so not drawable this frame. The tile is in `loads`.
    PendingLoad,
}

/// One tile of the frame set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedTerrainTile {
    tile: TileKey,
    candidate_level: u8,
    display_level: Option<u8>,
    screen_error_milli_px: i64,
    disposition: TileDisposition,
}

impl PlannedTerrainTile {
    /// Returns the tile key.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Returns the level the streaming system should provide for this region.
    ///
    /// Always at or below [`Self::display_level`]'s request, never below
    /// [`Self::tile`]'s own level.
    #[must_use]
    pub const fn candidate_level(self) -> u8 {
        self.candidate_level
    }

    /// Returns the level actually drawn this frame, or `None` when the tile is
    /// not resident yet.
    #[must_use]
    pub const fn display_level(self) -> Option<u8> {
        self.display_level
    }

    /// Returns the screen-space error of the candidate level, in milli-pixels.
    #[must_use]
    pub const fn screen_error_milli_px(self) -> i64 {
        self.screen_error_milli_px
    }

    /// Returns why this tile is in the plan.
    #[must_use]
    pub const fn disposition(self) -> TileDisposition {
        self.disposition
    }
}

/// A `delta >= 2` boundary the frame set still has, plus the reason it exists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingSeam {
    coarse: TileKey,
    fine: TileKey,
}

impl PendingSeam {
    /// Returns the coarser side.
    #[must_use]
    pub const fn coarse(self) -> TileKey {
        self.coarse
    }

    /// Returns the finer side.
    #[must_use]
    pub const fn fine(self) -> TileKey {
        self.fine
    }

    /// Returns the level step the seam system would have to stitch.
    #[must_use]
    pub const fn delta(self) -> u8 {
        self.fine.level() - self.coarse.level()
    }
}

/// Counters of one plan call. Every field is an integer so the plan is `Eq`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LodSelectStats {
    visited_tiles: u64,
    culled_frustum: u64,
    culled_horizon: u64,
    splits: u64,
    constraint_passes: u32,
    constraint_splits: u64,
    band_holds: u64,
    coverage_merges: u64,
    frame_splits: u64,
    work_units: u64,
    transitions: u32,
}

impl LodSelectStats {
    /// Returns the number of quadtree nodes examined.
    #[must_use]
    pub const fn visited_tiles(self) -> u64 {
        self.visited_tiles
    }

    /// Returns the number of nodes dropped by the frustum test.
    #[must_use]
    pub const fn culled_frustum(self) -> u64 {
        self.culled_frustum
    }

    /// Returns the number of nodes dropped by the horizon test.
    #[must_use]
    pub const fn culled_horizon(self) -> u64 {
        self.culled_horizon
    }

    /// Returns the number of nodes the error model split.
    #[must_use]
    pub const fn splits(self) -> u64 {
        self.splits
    }

    /// Returns how many refinement passes the 2:1 solver needed.
    #[must_use]
    pub const fn constraint_passes(self) -> u32 {
        self.constraint_passes
    }

    /// Returns how many tiles the 2:1 solver split.
    #[must_use]
    pub const fn constraint_splits(self) -> u64 {
        self.constraint_splits
    }

    /// Returns how many regions the hysteresis band kept from moving.
    #[must_use]
    pub const fn band_holds(self) -> u64 {
        self.band_holds
    }

    /// Returns how many sibling groups the frame set merged into a held parent.
    #[must_use]
    pub const fn coverage_merges(self) -> u64 {
        self.coverage_merges
    }

    /// Returns how many frame tiles the partition builder had to split.
    #[must_use]
    pub const fn frame_splits(self) -> u64 {
        self.frame_splits
    }

    /// Returns the charged work units.
    #[must_use]
    pub const fn work_units(self) -> u64 {
        self.work_units
    }

    /// Returns how many regions changed their displayed level.
    #[must_use]
    pub const fn transitions(self) -> u32 {
        self.transitions
    }
}

/// One frame's worth of LOD selection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainLodPlan {
    config_fingerprint: u64,
    ledger_fingerprint: u64,
    target_tiles: Vec<TileKey>,
    frame_tiles: Vec<PlannedTerrainTile>,
    loads: Vec<TileKey>,
    unloads: Vec<TileKey>,
    pending_seams: Vec<PendingSeam>,
    stats: LodSelectStats,
}

impl TerrainLodPlan {
    /// Returns the digest of the configuration this plan was built for.
    #[must_use]
    pub const fn config_fingerprint(&self) -> u64 {
        self.config_fingerprint
    }

    /// Returns the digest of the ledger this plan was built from.
    #[must_use]
    pub const fn ledger_fingerprint(&self) -> u64 {
        self.ledger_fingerprint
    }

    /// Returns the target partition: the 2:1-validated allocation.
    #[must_use]
    pub fn target_tiles(&self) -> &[TileKey] {
        &self.target_tiles
    }

    /// Returns the frame partition, sorted by tile key.
    #[must_use]
    pub fn frame_tiles(&self) -> &[PlannedTerrainTile] {
        &self.frame_tiles
    }

    /// Returns the tiles to draw this frame, sorted by tile key.
    #[must_use]
    pub fn displayed_tiles(&self) -> Vec<TileKey> {
        self.frame_tiles
            .iter()
            .filter(|tile| tile.display_level.is_some())
            .map(|tile| tile.tile)
            .collect()
    }

    /// Returns the load requests, sorted by tile key.
    #[must_use]
    pub fn loads(&self) -> &[TileKey] {
        &self.loads
    }

    /// Returns the unload requests, sorted by tile key.
    #[must_use]
    pub fn unloads(&self) -> &[TileKey] {
        &self.unloads
    }

    /// Returns the `delta >= 2` boundaries the frame set still has.
    #[must_use]
    pub fn pending_seams(&self) -> &[PendingSeam] {
        &self.pending_seams
    }

    /// Returns the plan's counters.
    #[must_use]
    pub const fn stats(&self) -> LodSelectStats {
        self.stats
    }

    /// Returns a stable digest of the plan.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fold(hash, TERRAIN_LOD_SELECT_TAG);
        hash = fold(hash, u64::from(TERRAIN_LOD_SELECT_VERSION));
        hash = fold(hash, self.config_fingerprint);
        hash = fold(hash, self.ledger_fingerprint);
        hash = fold(hash, self.target_tiles.len() as u64);
        for tile in &self.target_tiles {
            hash = fold_tile(hash, *tile);
        }
        hash = fold(hash, self.frame_tiles.len() as u64);
        for tile in &self.frame_tiles {
            hash = fold_tile(hash, tile.tile);
            hash = fold(hash, u64::from(tile.candidate_level));
            hash = fold(hash, u64::from(tile.display_level.unwrap_or(u8::MAX)));
            hash = fold(hash, tile.screen_error_milli_px as u64);
            hash = fold(hash, u64::from(disposition_tag(tile.disposition)));
        }
        hash = fold(hash, self.loads.len() as u64);
        for tile in &self.loads {
            hash = fold_tile(hash, *tile);
        }
        hash = fold(hash, self.unloads.len() as u64);
        for tile in &self.unloads {
            hash = fold_tile(hash, *tile);
        }
        hash = fold(hash, self.pending_seams.len() as u64);
        for seam in &self.pending_seams {
            hash = fold_tile(hash, seam.coarse);
            hash = fold_tile(hash, seam.fine);
        }
        hash = fold(hash, self.stats.transitions as u64);
        hash = fold(hash, self.stats.constraint_passes as u64);
        fold(hash, self.stats.work_units)
    }

    /// Verifies every invariant this module claims, against the request and the
    /// ledger the plan was built from.
    ///
    /// This is the whole-frame check: the target set must be 2:1, the frame set
    /// must be a partition, every drawn tile must be resident now, requests must
    /// be clean (a load is never of a resident tile, an unload never touches a
    /// drawn tile, no tile is both), every target tile must be covered by a frame
    /// tile or requested, and every pending seam must be explained by a request.
    /// Budgets are re-checked against the same dimensions the planner enforces.
    pub fn verify(
        &self,
        request: &LodSelectRequest,
        ledger: &TerrainLodLedger,
    ) -> Result<(), LodSelectError> {
        let config = request.config;
        let budget = request.budget;
        if self.config_fingerprint != config.fingerprint() {
            return Err(LodSelectError::NonFinite);
        }
        verify_two_to_one(&self.target_tiles)?;
        verify_partition(&self.frame_tiles, &mut WorkMeter::new(budget.max_work))?;
        if self.target_tiles.len() as u64 > u64::from(budget.max_tiles)
            || self.frame_tiles.len() as u64 > u64::from(budget.max_tiles)
        {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Tiles,
                required: self.target_tiles.len().max(self.frame_tiles.len()) as u64,
                limit: u64::from(budget.max_tiles),
            });
        }
        if self.loads.len() as u64 + self.unloads.len() as u64 > u64::from(budget.max_requests) {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Requests,
                required: (self.loads.len() + self.unloads.len()) as u64,
                limit: u64::from(budget.max_requests),
            });
        }
        if u64::from(self.stats.transitions) > u64::from(budget.max_transitions) {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Transitions,
                required: u64::from(self.stats.transitions),
                limit: u64::from(budget.max_transitions),
            });
        }
        if self.loads.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(LodSelectError::ConstraintIterationLimit { passes: 0 });
        }
        if self.unloads.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(LodSelectError::ConstraintIterationLimit { passes: 0 });
        }
        for tile in &self.target_tiles {
            if !self
                .frame_tiles
                .iter()
                .any(|frame| tile_contains(frame.tile, *tile))
            {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: *tile,
                    fine: *tile,
                });
            }
        }
        let display: BTreeSet<TileKey> = self
            .frame_tiles
            .iter()
            .filter(|tile| tile.display_level.is_some())
            .map(|tile| tile.tile)
            .collect();
        for tile in &display {
            if !ledger.is_resident(*tile) {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: *tile,
                    fine: *tile,
                });
            }
        }
        for tile in &self.frame_tiles {
            let expected = ledger.is_resident(tile.tile).then_some(tile.tile.level());
            if tile.display_level != expected {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: tile.tile,
                    fine: tile.tile,
                });
            }
            if tile.display_level.is_none() && !self.loads.contains(&tile.tile) {
                let mut cursor = tile.tile;
                let mut found = false;
                while let Some(parent) = cursor.parent() {
                    if self.loads.contains(&parent) {
                        found = true;
                        break;
                    }
                    cursor = parent;
                }
                if !found {
                    return Err(LodSelectError::ConstraintViolation {
                        coarse: tile.tile,
                        fine: tile.tile,
                    });
                }
            }
        }
        let loads: BTreeSet<TileKey> = self.loads.iter().copied().collect();
        let unloads: BTreeSet<TileKey> = self.unloads.iter().copied().collect();
        for tile in &unloads {
            if display.contains(tile) || !ledger.is_resident(*tile) {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: *tile,
                    fine: *tile,
                });
            }
        }
        for tile in &loads {
            if ledger.is_resident(*tile) {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: *tile,
                    fine: *tile,
                });
            }
        }
        if loads.intersection(&unloads).next().is_some() {
            return Err(LodSelectError::ConstraintViolation {
                coarse: self.loads[0],
                fine: self.loads[0],
            });
        }
        for seam in &self.pending_seams {
            if seam.delta() <= LOD_SELECT_MAX_NEIGHBOR_DELTA {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: seam.coarse,
                    fine: seam.fine,
                });
            }
            let mut cursor = seam.coarse;
            let mut explained = false;
            for _ in 0..=MAX_TILE_LEVEL {
                if loads.contains(&cursor) {
                    explained = true;
                    break;
                }
                match cursor.parent() {
                    Some(parent) => cursor = parent,
                    None => break,
                }
            }
            if !explained {
                return Err(LodSelectError::ConstraintViolation {
                    coarse: seam.coarse,
                    fine: seam.fine,
                });
            }
        }
        Ok(())
    }
}

/// Errors cannot be constructed from the outside; keeping the surface closed
/// means every refusal path is testable from inside this module's tests.
impl core::fmt::Display for LodSelectError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFinite => write!(formatter, "non-finite input"),
            Self::RadiusOutOfRange { radius_mm } => {
                write!(formatter, "planet radius {radius_mm} mm out of range")
            }
            Self::UnsupportedFaceCount { faces } => {
                write!(formatter, "unsupported face count {faces}")
            }
            Self::CellsPerEdgeOutOfRange { cells } => {
                write!(formatter, "cells per edge {cells} out of range")
            }
            Self::MaxScreenErrorOutOfRange { milli_px } => {
                write!(formatter, "screen error budget {milli_px} milli-px invalid")
            }
            Self::PixelsPerRadianOutOfRange { q16 } => {
                write!(formatter, "pixels per radian {q16} q16 invalid")
            }
            Self::MaxLodOutOfRange { max_lod } => {
                write!(formatter, "max lod {max_lod} out of range")
            }
            Self::CameraInsidePlanet => write!(formatter, "camera is inside the planet"),
            Self::BudgetExceeded {
                dimension,
                required,
                limit,
            } => write!(
                formatter,
                "{} budget exceeded: {required} > {limit}",
                dimension.label()
            ),
            Self::ConstraintIterationLimit { passes } => {
                write!(
                    formatter,
                    "2:1 refinement did not converge in {passes} passes"
                )
            }
            Self::ConstraintViolation { coarse, fine } => write!(
                formatter,
                "adjacency violation between {:?} and {:?}",
                coarse, fine
            ),
            Self::OverlappingTiles { coarse, fine } => {
                write!(formatter, "overlapping tiles {:?} and {:?}", coarse, fine)
            }
            Self::DisplayOverlap { coarse, fine } => write!(
                formatter,
                "displayed tiles {:?} and {:?} overlap",
                coarse, fine
            ),
        }
    }
}

/// Selects the LOD plan for one frame.
///
/// The call is a pure function of its two arguments: no clock, no randomness, no
/// interior mutability, and the ledger is only read. Two calls with equal inputs
/// return equal plans, field for field, including [`TerrainLodPlan::fingerprint`].
///
/// # Errors
///
/// Returns [`LodSelectError::CameraInsidePlanet`] when the eye is below the
/// surface, [`LodSelectError::BudgetExceeded`] when any of the four budgets is
/// too small for the plan the camera demands, and the constraint variants when
/// the 2:1 refinement cannot produce a verified partition.
pub fn select_terrain_lod(
    request: &LodSelectRequest,
    ledger: &TerrainLodLedger,
) -> Result<TerrainLodPlan, LodSelectError> {
    let config = request.config;
    if config.face_count() != LOD_SELECT_FACE_COUNT {
        return Err(LodSelectError::UnsupportedFaceCount {
            faces: config.face_count(),
        });
    }
    ledger.validate_display_partition()?;
    let camera = request.camera;
    check_camera(config, camera)?;
    let mut state = Planner {
        config,
        camera,
        budget: request.budget,
        ledger,
        work: 0,
        stats: LodSelectStats::default(),
        slack_mm: slack_mm(config),
        camera_length: camera_length_mm(camera.position_mm()),
    };
    // Stage 1: error-driven quadtree descent.
    let strict = state.traverse()?;
    // Stage 2: 2:1 refinement to a fixed point.
    let target = state.solve_two_to_one(strict)?;
    // Stage 3: the finished target must pass the full pairwise check.
    verify_two_to_one(&target.iter().copied().collect::<Vec<_>>())?;
    // Stage 4: residency- and band-gated frame set.
    let frame = state.build_frame(&target)?;
    // Stage 5: requests.
    let (loads, unloads, transitions) = state.requests(&target, &frame)?;
    // Stage 6: assemble and check the budgets one last time.
    let plan = state.assemble(&target, frame, loads, unloads, transitions)?;
    plan.verify(request, ledger)?;
    Ok(plan)
}

/// Returns whether `outer` is `inner` or one of its ancestors.
#[must_use]
pub fn tile_contains(outer: TileKey, inner: TileKey) -> bool {
    if outer.face() != inner.face() || outer.level() > inner.level() {
        return false;
    }
    let shift = inner.level() - outer.level();
    (inner.x() >> shift) == outer.x() && (inner.y() >> shift) == outer.y()
}

/// Returns the ancestor of `tile` at `level`, or `None` when `level` is finer.
#[must_use]
pub fn tile_ancestor(tile: TileKey, level: u8) -> Option<TileKey> {
    if level > tile.level() {
        return None;
    }
    let shift = tile.level() - level;
    TileKey::new(tile.face(), level, tile.x() >> shift, tile.y() >> shift).ok()
}

/// Returns the descendant of `tile` at `level` containing the tile's centre.
#[must_use]
pub fn tile_descendant(tile: TileKey, level: u8) -> Option<TileKey> {
    if level < tile.level() {
        return None;
    }
    let shift = level - tile.level();
    let x = (u64::from(tile.x()) << shift) + (1_u64 << shift) / 2;
    let y = (u64::from(tile.y()) << shift) + (1_u64 << shift) / 2;
    let side = 1_u64 << level;
    if x >= side || y >= side {
        return None;
    }
    TileKey::new(tile.face(), level, x as u32, y as u32).ok()
}

/// Returns the conservative millimetre box of a tile.
///
/// The box holds the exact per-axis extremes of the curved patch, not just the
/// four corners. A tile is the gnomonic image of a square, so each face
/// component is `sigma * f(u, v) / |d(u, v)|` with `f` one of `u`, `v` or `1`;
/// such a component grows with `|u|` (or `|v|`) and shrinks with the other
/// coordinate, so its extreme over the square sits at a corner of the parameter
/// square, or at the point where the free coordinate is as close to zero as the
/// square allows. A box around the four corners alone would clip that bulge --
/// the face centre of a root tile is `R` away on the normal axis while its
/// corners are only `R/sqrt(3)` -- which would let a visible tile be culled.
///
/// The result is inflated by `max(LOD_SELECT_BOUNDS_SLACK_MM, radius/1e6)` and
/// rounded outwards, so it also covers the f32 direction precision of the mesh
/// builders, which is far coarser than the f64 arithmetic used here.
#[must_use]
pub fn tile_bounds_mm(tile: TileKey, radius_mm: i64) -> TileBoundsMm {
    let side = f64::from(tile.side_len());
    let u0 = f64::from(tile.x()) / side * 2.0 - 1.0;
    let u1 = f64::from(tile.x() + 1) / side * 2.0 - 1.0;
    let v0 = f64::from(tile.y()) / side * 2.0 - 1.0;
    let v1 = f64::from(tile.y() + 1) / side * 2.0 - 1.0;
    let u_shallow = pick_shallow(u0, u1);
    let u_deep = pick_deep(u0, u1);
    let v_shallow = pick_shallow(v0, v1);
    let v_deep = pick_deep(v0, v1);
    let sources = axis_sources(tile.face());
    let signs = axis_signs(tile.face());
    let radius = radius_mm as f64;
    let slack = slack_mm_f64(radius_mm);
    let mut low = [0_i64; 3];
    let mut high = [0_i64; 3];
    for axis in 0..3 {
        let rising = signs[axis] > 0;
        let (u_high, v_high, u_low, v_low) = match sources[axis] {
            // Driven by `u`: the extreme in `u` pairs with the shallow or the
            // deep end of `v`, because the component shrinks as `|v|` grows.
            0 => (
                if rising { u1 } else { u0 },
                v_shallow,
                if rising { u0 } else { u1 },
                v_deep,
            ),
            // Driven by `v`, with the roles of the two coordinates exchanged.
            1 => (
                u_shallow,
                if rising { v1 } else { v0 },
                u_deep,
                if rising { v0 } else { v1 },
            ),
            // Driven by the constant face normal: the component is largest where
            // the denominator is smallest.
            _ => {
                if rising {
                    (u_shallow, v_shallow, u_deep, v_deep)
                } else {
                    (u_deep, v_deep, u_shallow, v_shallow)
                }
            }
        };
        let top = face_direction_f64(tile.face(), u_high, v_high)[axis] * radius;
        let bottom = face_direction_f64(tile.face(), u_low, v_low)[axis] * radius;
        low[axis] = libm::floor(bottom.min(top) - slack).max(i64::MIN as f64) as i64;
        high[axis] = libm::ceil(top.max(bottom) + slack).min(i64::MAX as f64) as i64;
    }
    TileBoundsMm {
        min: low,
        max: high,
    }
}

/// Returns the centre point of a tile on the sphere, in signed millimetres.
#[must_use]
pub fn tile_center_mm(tile: TileKey, radius_mm: i64) -> [i64; 3] {
    let side = f64::from(tile.side_len());
    let u = (f64::from(tile.x()) + 0.5) / side * 2.0 - 1.0;
    let v = (f64::from(tile.y()) + 0.5) / side * 2.0 - 1.0;
    let direction = face_direction_f64(tile.face(), u, v);
    let mut center = [0_i64; 3];
    for axis in 0..3 {
        let coordinate = libm::round(direction[axis] * radius_mm as f64);
        center[axis] = coordinate.max(i64::MIN as f64).min(i64::MAX as f64) as i64;
    }
    center
}

/// Returns the screen-space error of a geometric error at a distance, in
/// milli-pixels, rounded up.
///
/// `screen = geometric_error * pixels_per_radian / distance`. Rounding up makes
/// "exactly at the budget" the accepted side and "one milli-pixel over" the
/// rejected side, which is the direction that keeps geometry rather than drops
/// it.
///
/// # Errors
///
/// Returns [`LodSelectError::NonFinite`] on a non-positive input.
pub fn screen_error_milli_pixels_ceil(
    geometric_error_um: i64,
    pixels_per_radian_q16: i64,
    distance_um: i64,
) -> Result<i64, LodSelectError> {
    if geometric_error_um <= 0 || pixels_per_radian_q16 <= 0 || distance_um <= 0 {
        return Err(LodSelectError::NonFinite);
    }
    let numerator = i128::from(geometric_error_um)
        * i128::from(pixels_per_radian_q16)
        * LOD_SELECT_MILLI_PIXELS;
    let denominator = i128::from(LOD_SELECT_PIXELS_PER_RADIAN_Q16) * i128::from(distance_um);
    let value = ceil_div_i128(numerator, denominator);
    if value > i128::from(i64::MAX) {
        return Ok(i64::MAX);
    }
    Ok(value as i64)
}

/// Returns `true` when the two tiles share a positive-length boundary.
///
/// The returned edge is the edge of `a` that touches `b`. Containment (a tile
/// inside the other) is not adjacency, and neither is corner-only contact: both
/// are refused, because the seam modules stitch rows, not points.
#[must_use]
pub fn tiles_adjacent(a: TileKey, b: TileKey) -> Option<TileEdge> {
    if a == b {
        return None;
    }
    let (coarse, fine, a_is_coarse) = if a.level() <= b.level() {
        (a, b, true)
    } else {
        (b, a, false)
    };
    let probe = tile_ancestor(fine, coarse.level())?;
    if probe == coarse {
        // `fine` is inside `coarse`: an overlap, not a boundary.
        return None;
    }
    for edge in TileEdge::ALL {
        let (neighbor, back) = coarse.neighbor_with_edge(edge);
        if neighbor == probe && flush_on_edge(fine, probe, back) {
            return Some(if a_is_coarse { edge } else { back });
        }
    }
    None
}

/// Verifies that a tile set satisfies `|delta| <= 1` on every shared boundary.
///
/// This is the exported whole-frame assertion: it walks every pair, which costs
/// `n * (n - 1) / 2` adjacency tests, and reports the first offending pair in
/// stable tile order. Tests use it to prove that a solved plan really is 2:1 and
/// that a hand-built counterexample is not.
pub fn verify_two_to_one(tiles: &[TileKey]) -> Result<(), LodSelectError> {
    let mut sorted = tiles.to_vec();
    sorted.sort();
    sorted.dedup();
    for (index, coarse) in sorted.iter().enumerate() {
        for fine in sorted.iter().skip(index + 1) {
            if tiles_adjacent(*coarse, *fine).is_none() {
                continue;
            }
            let delta = fine.level().abs_diff(coarse.level());
            if delta > LOD_SELECT_MAX_NEIGHBOR_DELTA {
                let (low, high) = if coarse.level() <= fine.level() {
                    (*coarse, *fine)
                } else {
                    (*fine, *coarse)
                };
                return Err(LodSelectError::ConstraintViolation {
                    coarse: low,
                    fine: high,
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

/// Mutable per-call state. Kept in one struct so every charge and counter is
/// funnelled through the same place.
struct Planner<'a> {
    config: TerrainLodSelectConfig,
    camera: LodSelectCamera,
    budget: LodSelectBudget,
    ledger: &'a TerrainLodLedger,
    work: u64,
    stats: LodSelectStats,
    slack_mm: f64,
    camera_length: f64,
}

/// Work accounting shared by the planner and the plan verifier.
struct WorkMeter {
    work: u64,
    max_work: u64,
}

impl WorkMeter {
    const fn new(max_work: u64) -> Self {
        Self { work: 0, max_work }
    }

    fn charge(&mut self, units: u64) -> Result<(), LodSelectError> {
        self.work = self.work.saturating_add(units);
        if self.work > self.max_work {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Work,
                required: self.work,
                limit: self.max_work,
            });
        }
        Ok(())
    }
}

impl Planner<'_> {
    fn charge(&mut self, units: u64) -> Result<(), LodSelectError> {
        self.work = self.work.saturating_add(units);
        self.stats.work_units = self.work;
        if self.work > self.budget.max_work {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Work,
                required: self.work,
                limit: self.budget.max_work,
            });
        }
        Ok(())
    }

    /// Stage 1: descend from the face roots while the level is too coarse.
    fn traverse(&mut self) -> Result<BTreeSet<TileKey>, LodSelectError> {
        let mut stack: Vec<TileKey> = Vec::new();
        for face in CubeFace::ALL.iter().rev() {
            stack.push(TileKey::root(*face));
        }
        let mut coverage: BTreeSet<TileKey> = BTreeSet::new();
        while let Some(tile) = stack.pop() {
            self.charge(LOD_SELECT_WORK_PER_TILE)?;
            self.stats.visited_tiles += 1;
            if tile.level() > 0 {
                let bounds = self.bounds(tile);
                if self.camera.frustum().culls(&bounds, self.slack_mm) {
                    self.stats.culled_frustum += 1;
                    continue;
                }
                if self.beyond_horizon(&bounds) {
                    self.stats.culled_horizon += 1;
                    continue;
                }
            }
            let cap = self.cap_for(tile);
            if cap < tile.level() {
                // A cap below the node's own level cannot lower it; the region is
                // pinned by the coarse side instead. Nothing to do but emit.
                if coverage.len() as u64 >= u64::from(self.budget.max_tiles) {
                    return Err(LodSelectError::BudgetExceeded {
                        dimension: BudgetDimension::Tiles,
                        required: coverage.len() as u64 + 1,
                        limit: u64::from(self.budget.max_tiles),
                    });
                }
                coverage.insert(tile);
                continue;
            }
            let level = self.target_level(tile, cap)?;
            if level > tile.level() {
                let children = tile
                    .children()
                    .map_err(|_| LodSelectError::MaxLodOutOfRange {
                        max_lod: tile.level(),
                    })?;
                for child in children.iter().rev() {
                    stack.push(*child);
                }
                self.stats.splits += 1;
                continue;
            }
            if coverage.len() as u64 >= u64::from(self.budget.max_tiles) {
                return Err(LodSelectError::BudgetExceeded {
                    dimension: BudgetDimension::Tiles,
                    required: coverage.len() as u64 + 1,
                    limit: u64::from(self.budget.max_tiles),
                });
            }
            coverage.insert(tile);
        }
        Ok(coverage)
    }

    /// Returns the coarsest level in `[tile.level(), cap]` whose screen error
    /// fits the budget, or `cap` when even that is too coarse.
    fn target_level(&mut self, tile: TileKey, cap: u8) -> Result<u8, LodSelectError> {
        let distance_um = self.distance_um(tile)?;
        let mut level = tile.level();
        while level < cap {
            self.charge(1)?;
            let error = self.error_mp(tile, level, distance_um)?;
            if error <= self.config.max_screen_error_milli_px() {
                return Ok(level);
            }
            level += 1;
        }
        Ok(level)
    }

    /// Returns the per-tile LOD ceiling: the configuration ceiling lowered by any
    /// ledger cap covering the tile.
    fn cap_for(&self, tile: TileKey) -> u8 {
        self.config.max_lod().min(self.ledger.level_cap(tile))
    }

    fn bounds(&self, tile: TileKey) -> TileBoundsMm {
        tile_bounds_mm(tile, self.config.radius_mm())
    }

    /// Returns `true` only when every point of the box is below the planet's
    /// horizon as seen from the camera.
    ///
    /// The test maximises `dot(unit(camera), p)` over the box and compares it to
    /// the radius, so a box that straddles the horizon is kept. Because the box
    /// contains the whole curved tile, a culled tile really is invisible.
    fn beyond_horizon(&self, bounds: &TileBoundsMm) -> bool {
        if self.camera_length <= 0.0 || self.camera_length <= self.config.radius_mm() as f64 {
            return false;
        }
        let axis = [
            self.camera.position_mm()[0] as f64 / self.camera_length,
            self.camera.position_mm()[1] as f64 / self.camera_length,
            self.camera.position_mm()[2] as f64 / self.camera_length,
        ];
        let mut farthest = 0.0;
        for (index, component) in axis.iter().enumerate() {
            let low = component * bounds.min()[index] as f64;
            let high = component * bounds.max()[index] as f64;
            farthest += if low > high { low } else { high };
        }
        // A surface point `p` is visible from a camera at distance `d` exactly
        // when `cam . p >= radius^2`, that is when `unit . p >= radius^2 / d`.
        // Comparing against `radius` instead would shrink the visible cap from
        // 19.8 degrees to under one degree at 400 km and drop tiles the camera
        // can plainly see.
        let radius = self.config.radius_mm() as f64;
        let horizon = radius * radius / self.camera_length;
        farthest < horizon - self.slack_mm
    }

    fn distance_um(&mut self, tile: TileKey) -> Result<i64, LodSelectError> {
        let center = tile_center_mm(tile, self.config.radius_mm());
        let camera = self.camera.position_mm();
        let mut squared = 0.0;
        for axis in 0..3 {
            let delta = (center[axis] as f64) - (camera[axis] as f64);
            squared += delta * delta;
        }
        let distance_mm = libm::sqrt(squared);
        if !distance_mm.is_finite() {
            return Err(LodSelectError::NonFinite);
        }
        let distance_um = libm::ceil(distance_mm * 1000.0);
        if distance_um < 1.0 {
            return Ok(1);
        }
        if distance_um > i64::MAX as f64 {
            return Err(LodSelectError::NonFinite);
        }
        Ok(distance_um as i64)
    }

    fn error_mp(&self, _tile: TileKey, level: u8, distance_um: i64) -> Result<i64, LodSelectError> {
        let geometric = self.config.geometric_error_um(level)?;
        screen_error_milli_pixels_ceil(geometric, self.config.pixels_per_radian_q16(), distance_um)
    }

    /// Stage 2: refine every coarse side of a `delta >= 2` pair until a pass
    /// changes nothing.
    fn solve_two_to_one(
        &mut self,
        strict: BTreeSet<TileKey>,
    ) -> Result<BTreeSet<TileKey>, LodSelectError> {
        let mut tiles = strict;
        let max_passes = u32::from(self.config.max_lod()) + 1;
        let mut passes = 0_u32;
        loop {
            passes += 1;
            if passes > max_passes {
                return Err(LodSelectError::ConstraintIterationLimit { passes });
            }
            let snapshot: Vec<TileKey> = tiles.iter().copied().collect();
            let mut to_split: Vec<TileKey> = Vec::new();
            for tile in &snapshot {
                let Some((deepest, fine)) = self.deepest_adjacent(&tiles, *tile)? else {
                    continue;
                };
                if deepest <= tile.level() + LOD_SELECT_MAX_NEIGHBOR_DELTA {
                    continue;
                }
                // Refinement is the preferred remedy, but a per-tile cap forbids
                // it. Splitting past the cap would draw geometry that the cap
                // says does not exist, so the pair is refused instead.
                if tile.level() >= self.cap_for(*tile) {
                    return Err(LodSelectError::ConstraintViolation {
                        coarse: *tile,
                        fine,
                    });
                }
                to_split.push(*tile);
            }
            if to_split.is_empty() {
                self.stats.constraint_passes = passes - 1;
                return Ok(tiles);
            }
            for tile in to_split {
                if !tiles.remove(&tile) {
                    continue;
                }
                let children = tile
                    .children()
                    .map_err(|_| LodSelectError::ConstraintIterationLimit { passes })?;
                for child in children {
                    self.charge(LOD_SELECT_WORK_PER_NEIGHBOR)?;
                    tiles.insert(child);
                }
                self.stats.constraint_splits += 1;
                if tiles.len() as u64 > u64::from(self.budget.max_tiles) {
                    return Err(LodSelectError::BudgetExceeded {
                        dimension: BudgetDimension::Tiles,
                        required: tiles.len() as u64,
                        limit: u64::from(self.budget.max_tiles),
                    });
                }
            }
        }
    }

    /// Returns the deepest level adjacent to `tile` across any of its edges.
    ///
    /// Only the deepest side matters: a neighbour shallower than `tile` never
    /// forces a split, and a neighbour deeper by two or more does. A region with
    /// no tile across an edge (culled or outside the drawn set) imposes no
    /// constraint, because no seam is stitched there.
    fn deepest_adjacent(
        &mut self,
        tiles: &BTreeSet<TileKey>,
        tile: TileKey,
    ) -> Result<Option<(u8, TileKey)>, LodSelectError> {
        let mut deepest: Option<(u8, TileKey)> = None;
        for edge in TileEdge::ALL {
            self.charge(LOD_SELECT_WORK_PER_NEIGHBOR)?;
            let Some((level, key)) = self.adjacent_level_across(tiles, tile, edge)? else {
                continue;
            };
            deepest = Some(match deepest {
                Some((seen, previous)) => {
                    if level > seen {
                        (level, key)
                    } else {
                        (seen, previous)
                    }
                }
                None => (level, key),
            });
        }
        Ok(deepest)
    }

    fn adjacent_level_across(
        &mut self,
        tiles: &BTreeSet<TileKey>,
        tile: TileKey,
        edge: TileEdge,
    ) -> Result<Option<(u8, TileKey)>, LodSelectError> {
        let sibling = tile.neighbor(edge);
        if tiles.contains(&sibling) {
            return Ok(Some((tile.level(), sibling)));
        }
        // At most one coarser tile can cover the whole span across the edge: the
        // coarse grid either contains the tile's interval or is disjoint from it.
        for level in (0..tile.level()).rev() {
            self.charge(1)?;
            let Some(ancestor) = tile_ancestor(tile, level) else {
                continue;
            };
            let coarse = ancestor.neighbor(edge);
            if tiles.contains(&coarse) {
                return Ok(Some((level, coarse)));
            }
        }
        // Otherwise the span is covered by finer descendants of `sibling`, and
        // only if the set actually has geometry in that subtree: without this
        // guard the search descends to the level ceiling along every empty
        // edge, which is exponential in the depth of the missing detail.
        if !tiles
            .iter()
            .any(|candidate| tile_contains(sibling, *candidate))
        {
            return Ok(None);
        }
        let mut frontier: Vec<TileKey> = Vec::new();
        frontier.push(sibling);
        let mut deepest: Option<(u8, TileKey)> = None;
        let back = tile.neighbor_with_edge(edge).1;
        while let Some(node) = frontier.pop() {
            self.charge(1)?;
            if node.level() >= MAX_TILE_LEVEL {
                continue;
            }
            let children = node
                .children()
                .map_err(|_| LodSelectError::MaxLodOutOfRange {
                    max_lod: node.level(),
                })?;
            for child in children {
                if !flush_on_edge(child, sibling, back) {
                    continue;
                }
                if tiles.contains(&child) {
                    deepest = Some(match deepest {
                        Some((level, key)) => {
                            if child.level() > level {
                                (child.level(), child)
                            } else {
                                (level, key)
                            }
                        }
                        None => (child.level(), child),
                    });
                } else if tiles
                    .iter()
                    .any(|candidate| tile_contains(child, *candidate))
                {
                    // Descend only where the set has geometry: the sibling may
                    // hold detail under one of its edges while the others are
                    // empty all the way to the level ceiling.
                    frontier.push(child);
                }
            }
        }
        Ok(deepest)
    }

    /// Stage 4: turn the target partition into the frame partition.
    ///
    /// For every target tile the band decides a candidate level; the candidate is
    /// then mapped to the tile at that level (an ancestor for a coarse hold, a
    /// descendant for a finer hold) and lowered to the nearest resident ancestor
    /// so a cold region still draws its coarsest available cover. Candidates are
    /// normalised into a partition by keeping the coarsest first.
    fn build_frame(&mut self, target: &BTreeSet<TileKey>) -> Result<Vec<TileKey>, LodSelectError> {
        let mut candidates: Vec<TileKey> = Vec::new();
        for tile in target {
            self.charge(LOD_SELECT_WORK_PER_NEIGHBOR)?;
            let cap = self.cap_for(*tile);
            let candidate = self.resolve_candidate_level(*tile, cap)?;
            let mapped: Vec<TileKey> = if candidate <= tile.level() {
                match tile_ancestor(*tile, candidate) {
                    Some(ancestor) => alloc::vec![ancestor],
                    None => alloc::vec![*tile],
                }
            } else {
                // A finer hold keeps the previously drawn level, so every
                // descendant at that level is a frame tile: replacing the target
                // tile by one of its children would leave three quarters of the
                // region undrawn.
                match descendants_at(*tile, candidate) {
                    Some(descendants) => descendants,
                    None => alloc::vec![*tile],
                }
            };
            for mapped_tile in mapped {
                // Lower to the nearest resident ancestor: a region that is not
                // loaded yet must still draw whatever coarse cover exists,
                // otherwise the world has a hole exactly where the camera is
                // heading.
                let mut resident = mapped_tile;
                loop {
                    self.charge(LOD_SELECT_WORK_PER_PAIR)?;
                    if self.ledger.is_resident(resident) {
                        break;
                    }
                    match resident.parent() {
                        Some(parent) => resident = parent,
                        None => break,
                    }
                }
                if resident != mapped_tile {
                    self.stats.coverage_merges += 1;
                }
                candidates.push(resident);
            }
        }
        // Finest first: a coarse candidate must be split around the fine tiles
        // that are already in the frame, never the other way round. Inserting the
        // coarsest first would let the root swallow every fine tile below it.
        candidates.sort_by(|a, b| b.level().cmp(&a.level()).then(a.cmp(b)));
        let mut frame: BTreeSet<TileKey> = BTreeSet::new();
        for candidate in candidates {
            self.insert_partition(&mut frame, candidate)?;
        }
        Ok(frame.into_iter().collect())
    }

    /// Adds one tile to a quadtree partition, splitting whatever it overlaps.
    ///
    /// The frame has to be a partition: two drawn tiles may not overlap, and the
    /// finest resident cover has to survive. Adding a tile that contains an
    /// already kept one therefore splits it into its four children and descends
    /// again, which fills the rest of the coarse tile at the coarsest level that
    /// is disjoint from the fine one. Without the descent a coarse resident
    /// ancestor would evict the detail drawn below it, which is a visible pop of
    /// several levels in one frame.
    ///
    /// A split needs all four children resident, because each one becomes a drawn
    /// tile. When they are not, the coarse tile keeps the region and the finer
    /// tiles inside it are dropped for this frame only: drawing nothing would be a
    /// hole, and drawing unloaded geometry is impossible. The drop is counted in
    /// `coverage_merges` and both the children and the dropped tiles are in the
    /// request set, so the partition reaches its finest cover one plan later.
    fn insert_partition(
        &mut self,
        frame: &mut BTreeSet<TileKey>,
        tile: TileKey,
    ) -> Result<(), LodSelectError> {
        let mut pending: Vec<TileKey> = Vec::new();
        pending.push(tile);
        let mut passes = 0u32;
        while let Some(current) = pending.pop() {
            passes = passes.saturating_add(1);
            if passes > LOD_SELECT_PARTITION_PASSES {
                return Err(LodSelectError::ConstraintIterationLimit { passes });
            }
            if frame.iter().any(|kept| tile_contains(*kept, current)) {
                continue;
            }
            let overlapped = frame
                .iter()
                .find(|kept| tile_contains(current, **kept))
                .copied();
            match overlapped {
                None => {
                    frame.insert(current);
                }
                Some(inner) => {
                    let children = match current.children() {
                        Ok(children) => children,
                        Err(_) => {
                            return Err(LodSelectError::ConstraintViolation {
                                coarse: current,
                                fine: inner,
                            });
                        }
                    };
                    let mut all_resident = true;
                    for child in children {
                        if !self.ledger.is_resident(child) {
                            all_resident = false;
                        }
                    }
                    if !all_resident {
                        frame.retain(|kept| !tile_contains(current, *kept));
                        frame.insert(current);
                        self.stats.coverage_merges = self.stats.coverage_merges.saturating_add(1);
                        continue;
                    }
                    self.stats.frame_splits = self.stats.frame_splits.saturating_add(1);
                    for child in children {
                        self.charge(LOD_SELECT_WORK_PER_TILE)?;
                        pending.push(child);
                    }
                }
            }
        }
        Ok(())
    }

    /// Applies the hysteresis band to one target tile.
    ///
    /// `base` is the target level of the tile. The current display level `prev` is
    /// kept while the error stays inside the band; outside it, the level moves
    /// towards `base`, one step at a time in the coarsening direction so a long
    /// pull-back cannot drop eight levels in one frame.
    fn resolve_candidate_level(&mut self, tile: TileKey, cap: u8) -> Result<u8, LodSelectError> {
        let distance_um = self.distance_um(tile)?;
        let base = tile.level().min(cap);
        let Some(prev) = self.ledger.display_level_covering(tile) else {
            return Ok(base);
        };
        let prev = prev.min(cap);
        if prev < base {
            // The display is coarser than the model asks for, so the candidate is
            // the strict target: nothing here may hold the display back. The frame
            // can only draw what is resident, so the drawn level climbs one rung
            // per plan while the ladder lands, and `candidate_level` keeps telling
            // the renderer what the error model actually wants.
            return Ok(base);
        }
        let error_prev = self.error_mp(tile, prev, distance_um)?;
        if error_prev > self.config.keep_threshold_milli_px() {
            // The current level is beyond the band: take the strict target.
            return Ok(base.max(prev.saturating_add(1)).min(cap));
        }
        if prev > 0 {
            let error_coarser = self.error_mp(tile, prev - 1, distance_um)?;
            if error_coarser <= self.config.release_threshold_milli_px() {
                self.stats.band_holds += 1;
                return Ok((prev - 1).max(base).min(cap));
            }
        }
        // The band holds at most one level above the target. A camera that pulls
        // back by several levels therefore loses detail in one step instead of
        // staircase-ing, and the frame set stays bounded at four tiles per target
        // tile.
        Ok(prev.min(base.saturating_add(LOD_SELECT_HOLD_LEVELS)))
    }

    /// Stage 5: derive loads, unloads, and the transition count.
    fn requests(
        &mut self,
        target: &BTreeSet<TileKey>,
        frame: &[TileKey],
    ) -> Result<(Vec<TileKey>, Vec<TileKey>, u32), LodSelectError> {
        let mut wanted: BTreeSet<TileKey> = BTreeSet::new();
        for tile in target {
            wanted.insert(*tile);
            // The whole ancestor rail, not just the parent: a frame that falls
            // back to a resident ancestor is only a seam while the rungs between
            // the two levels are still in flight, and a seam is only acceptable
            // when a request explains it.
            let mut rail = *tile;
            while let Some(parent) = rail.parent() {
                wanted.insert(parent);
                self.charge(LOD_SELECT_WORK_PER_NEIGHBOR)?;
                rail = parent;
            }
            for edge in TileEdge::ALL {
                self.charge(LOD_SELECT_WORK_PER_NEIGHBOR)?;
                wanted.insert(tile.neighbor(edge));
                if let Some(coarser) = tile.coarser_neighbor(edge) {
                    wanted.insert(coarser);
                }
            }
        }
        for tile in frame {
            wanted.insert(*tile);
        }
        let mut loads: Vec<TileKey> = Vec::new();
        for tile in &wanted {
            if self.ledger.is_resident(*tile) {
                continue;
            }
            self.charge(LOD_SELECT_WORK_PER_REQUEST)?;
            loads.push(*tile);
        }
        // Retained: everything the next frame could draw or fall back to. The
        // band is one level, so a held parent's children and a drawn tile's whole
        // ancestor chain stay resident.
        let mut retained: BTreeSet<TileKey> = wanted.clone();
        for tile in frame {
            retained.insert(*tile);
            if let Ok(children) = tile.children() {
                for child in children {
                    retained.insert(child);
                }
            }
            let mut cursor = tile.parent();
            while let Some(parent) = cursor {
                retained.insert(parent);
                cursor = parent.parent();
            }
        }
        let mut unloads: Vec<TileKey> = Vec::new();
        for tile in self.ledger.resident() {
            if retained.contains(&tile) {
                continue;
            }
            self.charge(LOD_SELECT_WORK_PER_REQUEST)?;
            unloads.push(tile);
        }
        let mut transitions = 0_u32;
        for tile in frame {
            self.charge(LOD_SELECT_WORK_PER_PAIR)?;
            // A region that was not drawn before is a first draw, not a switch;
            // counting it would make every new tile at a frustum edge look like
            // jitter.
            if let Some(level) = self.ledger.display_level_covering(*tile)
                && level != tile.level()
            {
                transitions = transitions.saturating_add(1);
            }
        }
        Ok((loads, unloads, transitions))
    }

    /// Stage 6: assemble the plan and check the last budgets.
    fn assemble(
        &mut self,
        target: &BTreeSet<TileKey>,
        frame: Vec<TileKey>,
        loads: Vec<TileKey>,
        unloads: Vec<TileKey>,
        transitions: u32,
    ) -> Result<TerrainLodPlan, LodSelectError> {
        if target.len() as u64 > u64::from(self.budget.max_tiles)
            || frame.len() as u64 > u64::from(self.budget.max_tiles)
        {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Tiles,
                required: target.len().max(frame.len()) as u64,
                limit: u64::from(self.budget.max_tiles),
            });
        }
        if loads.len() as u64 + unloads.len() as u64 > u64::from(self.budget.max_requests) {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Requests,
                required: (loads.len() + unloads.len()) as u64,
                limit: u64::from(self.budget.max_requests),
            });
        }
        if u64::from(transitions) > u64::from(self.budget.max_transitions) {
            return Err(LodSelectError::BudgetExceeded {
                dimension: BudgetDimension::Transitions,
                required: u64::from(transitions),
                limit: u64::from(self.budget.max_transitions),
            });
        }
        self.stats.transitions = transitions;
        let mut planned: Vec<PlannedTerrainTile> = Vec::new();
        for tile in &frame {
            self.charge(LOD_SELECT_WORK_PER_TILE)?;
            let candidate = candidate_level_of(*tile, target);
            let distance_um = self.distance_um(*tile)?;
            let screen_error = self.error_mp(*tile, candidate, distance_um)?;
            let display = self.ledger.is_resident(*tile).then_some(tile.level());
            let disposition = match display {
                None => TileDisposition::PendingLoad,
                Some(level) if candidate > level => TileDisposition::HeldCoarser,
                Some(level) if candidate < level => TileDisposition::HeldFiner,
                Some(_) => TileDisposition::Displayed,
            };
            planned.push(PlannedTerrainTile {
                tile: *tile,
                candidate_level: candidate,
                display_level: display,
                screen_error_milli_px: screen_error,
                disposition,
            });
        }
        let pending_seams = collect_pending_seams(&frame, &mut self.work, self.budget.max_work)?;
        Ok(TerrainLodPlan {
            config_fingerprint: self.config.fingerprint(),
            ledger_fingerprint: self.ledger.fingerprint(),
            target_tiles: target.iter().copied().collect(),
            frame_tiles: planned,
            loads,
            unloads,
            pending_seams,
            stats: self.stats,
        })
    }
}

/// Returns the candidate level of one frame tile: the deepest target level inside
/// its region, and never below the tile's own level.
///
/// This is the level the streaming system should provide. It differs from the
/// drawn level in both directions: a held-coarse tile draws coarser than its
/// candidate while its children load, and a held-fine tile draws finer than its
/// candidate while the hysteresis band keeps it.
fn candidate_level_of(tile: TileKey, target: &BTreeSet<TileKey>) -> u8 {
    let mut candidate = tile.level();
    for target_tile in target {
        if tile_contains(tile, *target_tile) {
            candidate = candidate.max(target_tile.level());
        }
    }
    candidate
}

/// Returns every descendant of `tile` at `level`, or `None` when the tile has no
/// children at that level.
fn descendants_at(tile: TileKey, level: u8) -> Option<Vec<TileKey>> {
    let mut current: Vec<TileKey> = alloc::vec![tile];
    let mut cursor = tile.level();
    while cursor < level {
        let mut next = Vec::new();
        for item in current {
            let children = item.children().ok()?;
            for child in children {
                next.push(child);
            }
        }
        current = next;
        cursor += 1;
    }
    Some(current)
}

/// Returns every `delta >= 2` boundary of a tile set, in stable order.
fn collect_pending_seams(
    frame: &[TileKey],
    work: &mut u64,
    max_work: u64,
) -> Result<Vec<PendingSeam>, LodSelectError> {
    let mut seams: Vec<PendingSeam> = Vec::new();
    for (index, left) in frame.iter().enumerate() {
        for right in frame.iter().skip(index + 1) {
            *work = work.saturating_add(LOD_SELECT_WORK_PER_PAIR);
            if *work > max_work {
                return Err(LodSelectError::BudgetExceeded {
                    dimension: BudgetDimension::Work,
                    required: *work,
                    limit: max_work,
                });
            }
            if tiles_adjacent(*left, *right).is_none() {
                continue;
            }
            let delta = right.level().abs_diff(left.level());
            if delta <= LOD_SELECT_MAX_NEIGHBOR_DELTA {
                continue;
            }
            let (coarse, fine) = if left.level() <= right.level() {
                (*left, *right)
            } else {
                (*right, *left)
            };
            seams.push(PendingSeam { coarse, fine });
        }
    }
    Ok(seams)
}

/// Verifies that a tile list is a partition: no overlaps, stable order.
fn verify_partition(
    frame: &[PlannedTerrainTile],
    meter: &mut WorkMeter,
) -> Result<(), LodSelectError> {
    let mut previous: Option<TileKey> = None;
    for tile in frame {
        meter.charge(LOD_SELECT_WORK_PER_PAIR)?;
        if let Some(last) = previous
            && last >= tile.tile
        {
            return Err(LodSelectError::OverlappingTiles {
                coarse: last,
                fine: tile.tile,
            });
        }
        previous = Some(tile.tile);
    }
    for (index, left) in frame.iter().enumerate() {
        for right in frame.iter().skip(index + 1) {
            meter.charge(LOD_SELECT_WORK_PER_PAIR)?;
            if tiles_adjacent(left.tile, right.tile).is_some() {
                continue;
            }
            if tile_contains(left.tile, right.tile) || tile_contains(right.tile, left.tile) {
                return Err(LodSelectError::OverlappingTiles {
                    coarse: left.tile,
                    fine: right.tile,
                });
            }
        }
    }
    Ok(())
}

fn check_camera(
    config: TerrainLodSelectConfig,
    camera: LodSelectCamera,
) -> Result<(), LodSelectError> {
    let position = camera.position_mm();
    let mut squared: i128 = 0;
    for axis in position {
        let value = i128::from(axis);
        squared = squared.saturating_add(value.saturating_mul(value));
    }
    let radius = i128::from(config.radius_mm());
    let floor = radius.saturating_sub(i128::from(LOD_SELECT_BOUNDS_SLACK_MM));
    if squared < floor.saturating_mul(floor) {
        return Err(LodSelectError::CameraInsidePlanet);
    }
    let planes = camera.frustum().planes();
    if planes
        .iter()
        .any(|plane| plane.iter().any(|value| !value.is_finite()))
    {
        return Err(LodSelectError::NonFinite);
    }
    Ok(())
}

fn camera_length_mm(position: [i64; 3]) -> f64 {
    let mut squared = 0.0;
    for axis in position {
        let value = axis as f64;
        squared += value * value;
    }
    libm::sqrt(squared)
}

fn slack_mm(config: TerrainLodSelectConfig) -> f64 {
    slack_mm_f64(config.radius_mm())
}

fn slack_mm_f64(radius_mm: i64) -> f64 {
    let relative = radius_mm.max(0) as f64 / 1_000_000.0;
    let base = LOD_SELECT_BOUNDS_SLACK_MM as f64;
    if relative > base {
        relative
    } else {
        base
    }
}

/// The f64 twin of [`crate::cube_sphere::face_uv_to_direction`].
///
/// Duplicated (rather than converted from the f32 version) so the tile bounds do
/// not inherit f32 rounding; the inflation in [`tile_bounds_mm`] covers the
/// difference to the mesh builder's f32 positions.
fn face_direction_f64(face: CubeFace, u: f64, v: f64) -> [f64; 3] {
    let cube = match face {
        CubeFace::PositiveX => [1.0, v, -u],
        CubeFace::NegativeX => [-1.0, v, u],
        CubeFace::PositiveY => [u, 1.0, -v],
        CubeFace::NegativeY => [u, -1.0, v],
        CubeFace::PositiveZ => [u, v, 1.0],
        CubeFace::NegativeZ => [-u, v, -1.0],
    };
    let length = libm::sqrt(cube[0] * cube[0] + cube[1] * cube[1] + cube[2] * cube[2]);
    if !length.is_finite() || length <= 0.0 {
        return [0.0, 0.0, 1.0];
    }
    [cube[0] / length, cube[1] / length, cube[2] / length]
}

/// Returns the end of `[low, high]` closest to zero, which is an end point or
/// zero itself when the interval straddles it.
fn pick_shallow(low: f64, high: f64) -> f64 {
    if low > 0.0 {
        low
    } else if high < 0.0 {
        high
    } else {
        0.0
    }
}

/// Returns the end of `[low, high]` farthest from zero.
fn pick_deep(low: f64, high: f64) -> f64 {
    if low.abs() >= high.abs() {
        low
    } else {
        high
    }
}

/// Returns which face-local coordinate drives each output axis: `0` for `u`,
/// `1` for `v` and `2` for the constant face normal.
fn axis_sources(face: CubeFace) -> [u8; 3] {
    match face {
        CubeFace::PositiveX | CubeFace::NegativeX => [2, 1, 0],
        CubeFace::PositiveY | CubeFace::NegativeY => [0, 2, 1],
        CubeFace::PositiveZ | CubeFace::NegativeZ => [0, 1, 2],
    }
}

/// Returns the sign each output axis carries before the direction is
/// normalised, matching `face_direction_f64`.
fn axis_signs(face: CubeFace) -> [i8; 3] {
    match face {
        CubeFace::PositiveX => [1, 1, -1],
        CubeFace::NegativeX => [-1, 1, 1],
        CubeFace::PositiveY => [1, 1, -1],
        CubeFace::NegativeY => [1, -1, 1],
        CubeFace::PositiveZ => [1, 1, 1],
        CubeFace::NegativeZ => [-1, 1, -1],
    }
}

fn flush_on_edge(tile: TileKey, holder: TileKey, edge: TileEdge) -> bool {
    if tile.level() < holder.level() || !tile_contains(holder, tile) {
        return false;
    }
    let shift = u32::from(tile.level() - holder.level());
    let factor = 1_u32 << shift;
    let low_x = holder.x().saturating_mul(factor);
    let low_y = holder.y().saturating_mul(factor);
    match edge {
        TileEdge::West => tile.x() == low_x,
        TileEdge::East => tile.x() + 1 == low_x.saturating_add(factor),
        TileEdge::South => tile.y() == low_y,
        TileEdge::North => tile.y() + 1 == low_y.saturating_add(factor),
    }
}

fn ceil_div_i128(numerator: i128, denominator: i128) -> i128 {
    if numerator <= 0 || denominator <= 0 {
        return 0;
    }
    numerator / denominator + i128::from(numerator % denominator != 0)
}

fn fold_tile(hash: u64, tile: TileKey) -> u64 {
    let mut hash = fold(hash, u64::from(tile.face().index()));
    hash = fold(hash, u64::from(tile.level()));
    hash = fold(hash, u64::from(tile.x()));
    fold(hash, u64::from(tile.y()))
}

fn disposition_tag(disposition: TileDisposition) -> u8 {
    match disposition {
        TileDisposition::Displayed => 1,
        TileDisposition::HeldCoarser => 2,
        TileDisposition::HeldFiner => 3,
        TileDisposition::PendingLoad => 4,
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalise3(vector: [f64; 3]) -> Result<[f64; 3], LodSelectError> {
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(LodSelectError::NonFinite);
    }
    let length = libm::sqrt(dot3(vector, vector));
    if !length.is_finite() || length <= 0.0 {
        return Err(LodSelectError::NonFinite);
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}
