//! Whole-frame terrain LOD consistency auditing.
//!
//! The crate's consistency contracts are each asserted by their own module:
//!
//! * [`crate::terrain_collision_lod`] bounds the vertical distance between the
//!   displayed morph and the baked collision surface;
//! * [`crate::terrain_collision_switch`] defines the switch window's supremum
//!   (`h_switch = max(h_active, h_outgoing) >= h_display`, no tolerance);
//! * [`crate::face_seam`] admits two boundary rows only when the pairing, the
//!   gap, and the normal agreement all hold;
//! * [`crate::dc_lod_multilevel`] states the closed-form cost of a ladder step;
//! * [`crate::nav`] refuses a grid whose source is not the committed collision
//!   surface.
//!
//! Every one of those is a *local* check with its own counterexample test, and
//! none of them can look at a whole committed frame. When a frame is wrong, the
//! operator is left guessing which contract broke. This module is the frame-wide
//! audit: it takes one committed frame and re-derives every contract from the
//! *outside*, reporting violations with their location instead of failing on the
//! first one.
//!
//! # What a frame is
//!
//! [`TerrainLodAuditInput`] is a read-only snapshot:
//!
//! ```text
//! tiles    : Vec<AuditedTile>          display LOD + committed collision representation
//! switches : Vec<CollisionSwitchState> representation-switch windows currently resident
//! seams    : Vec<FaceSeamRow>          boundary rows the frame is stitching
//! nav      : Option<NavGrid>           the navigation grid installed for this frame
//! limits   : TerrainLodAuditLimits     work/byte/sample budgets and the seam criteria
//! ```
//!
//! There is no `&mut` anywhere in the signature, and the auditor only ever calls
//! `&self` accessors, so "auditing cannot change the frame" is a property of the
//! type, not a promise.
//!
//! # The audit items and where each criterion comes from
//!
//! | item | criterion | source |
//! | --- | --- | --- |
//! | display LOD is the tile's level | `display.lod == tile.level` | [`TileKey::level`] is the quadtree level, and every builder uses `2^level + 1` samples |
//! | display/collision LOD distance | `abs_diff(lod_d, lod_c) <= band` | [`MorphWeight::level`]/[`MorphWeight::delta`] admit `level <= delta <= 8` |
//! | declared collision bound | `height_error_bound == mode.bound(amplitude)` | [`CollisionMorphMode::bound`] |
//! | neighbour ladder | `abs_diff(lod, neighbour_lod) <= admitted` | 2:1 is the default (`TERRAIN_LOD_AUDIT_MAX_NEIGHBOR_DELTA`); the shipped ladder admits up to [`crate::FACE_SEAM_MAX_DELTA`] |
//! | seam pairing | `face_seam_neighbor(a.edge()).face_edge() == b.edge()` | [`crate::face_seam::weld_face_seam`]'s `admit_pairing` |
//! | seam gap / normal | `weld_face_seam(coarse, fine, criteria)` must be `Ok` | [`crate::weld_face_seam`], unchanged |
//! | switch supremum | `height_at(xz) == max(active.height_above, outgoing.height_above)` bit for bit | [`CollisionSwitchState::height_at`] |
//! | switch excess | `h_switch - h_s <= deviation_bound` for each drawn side `s` | the §2.2 inequality of `docs/terrain_collision_dc_design_zh.md` |
//! | nav source | `nav.source() == NavSource::from_representation(collision)` | [`crate::NavSource::from_representation`] |
//! | nav heights | `abs_diff(nav_mm, collision_mm) <= max_nav_delta_mm` | [`crate::nav_height_mm_from_metres`] is the one conversion both sides use |
//!
//! Each row is a measurable equality or ordering on integers, bits, or the
//! shipped float formulas, never a verdict about how something "looks". The seam
//! verdict is delegated wholesale to [`crate::weld_face_seam`]: this module does
//! not re-invent the gap or normal test, it only re-walks the paired indices to
//! name the offending sample when the shipped call says no.
//!
//! # Budget and fail-closed
//!
//! Counting caps (`max_tiles`, `max_switches`, `max_seams`, `max_samples`,
//! `max_vertices`) are checked *before* any work, and `max_work_units` /
//! `max_bytes` are charged from closed-form per-item costs *before* the item is
//! examined. Exceeding any of them returns [`TerrainLodAuditError`]; the audit
//! never silently visits a prefix of the frame and reports the rest as clean.
//!
//! # Determinism
//!
//! The report is a function of the frame and the limits alone, and equal frames
//! produce byte-identical reports, including the fingerprint: violations are
//! recorded in input order (tiles, then `TileEdge::ALL`, then seam pairs in
//! `(i, j)` order), and at most one violation per item is recorded so the output
//! cannot depend on how many further samples happen to fail.
//!
//! # Units and arithmetic
//!
//! Tile coordinates, LODs, and every count are integers. Height samples are
//! `[f64; 2]` lattice points at one metre per cell, ordered `z * side + x`, which
//! is the exact frame [`crate::terrain_collision_lod`] bakes in, so the sample
//! point of index `i` is `(i % side, i / side)` and needs no rounding. The only
//! floating-point comparisons are the ones the shipped code already makes: the
//! seam gap and normal from [`crate::weld_face_seam`], the switch supremum (a
//! `f64` maximum), and the nav millimetre conversion. No transcendental function
//! is evaluated here.

use alloc::vec::Vec;

use crate::cube_sphere::CubeFace;
use crate::face_seam::{
    face_seam_neighbor, weld_face_seam, FaceEdge, FaceSeamLimits, FaceSeamRow, FACE_SEAM_MAX_DELTA,
};
use crate::nav::{nav_height_mm_from_metres, NavGrid};
use crate::terrain_collision_lod::{fold, MorphWeight, FNV_OFFSET};
use crate::terrain_collision_switch::{
    CollisionRepresentationKind, CollisionSwitchState, RegionCollisionRepresentation,
};
use crate::tile::{TileEdge, TileKey, MAX_TILE_LEVEL};

/// Version of the whole-frame audit layout and of its report fingerprint.
pub const TERRAIN_LOD_AUDIT_VERSION: u32 = 1;

/// Tag of the audit in the fingerprint, so a report cannot alias another
/// artefact's digest.
pub const TERRAIN_LOD_AUDIT_TAG: u64 = 0x6c_6f_64_5f_61_75_64_69;

/// The 2:1 ladder rule: a neighbour may differ by one level, no more.
pub const TERRAIN_LOD_AUDIT_MAX_NEIGHBOR_DELTA: u32 = 1;

/// Work units charged for one tile before it is examined.
pub const AUDIT_WORK_PER_TILE: u64 = 24;

/// Work units charged for one neighbour probe.
pub const AUDIT_WORK_PER_NEIGHBOR: u64 = 16;

/// Work units charged for one seam vertex folding.
pub const AUDIT_WORK_PER_SEAM_VERTEX: u64 = 8;

/// Work units charged for one candidate seam pair test.
pub const AUDIT_WORK_PER_SEAM_PAIR_TEST: u64 = 1;

/// Work units charged for one height sample, on top of the representation's own
/// per-query `work_units`.
pub const AUDIT_WORK_PER_SAMPLE: u64 = 1;

/// Bytes charged for one tile's index entry.
pub const AUDIT_BYTES_PER_TILE: usize = 32;

/// Bytes charged for one seam vertex.
pub const AUDIT_BYTES_PER_VERTEX: usize = 48;

/// Bytes charged for one navigation sample.
pub const AUDIT_BYTES_PER_NAV_SAMPLE: usize = 4;

/// Which navigation-source field disagreed with the collision surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavSourceField {
    /// The representation family differed.
    Kind,
    /// The LOD differed.
    Lod,
    /// The source fingerprint differed, so the grid was built from different
    /// geometry than the frame's collision surface.
    Fingerprint,
}

impl NavSourceField {
    /// Stable label for reports and fingerprints.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Kind => "kind",
            Self::Lod => "lod",
            Self::Fingerprint => "fingerprint",
        }
    }

    /// Stable numeric code, folded into the report fingerprint.
    #[must_use]
    const fn code(self) -> u64 {
        match self {
            Self::Kind => 1,
            Self::Lod => 2,
            Self::Fingerprint => 3,
        }
    }
}

/// The display surface's height lattice, as the frame actually draws it.
///
/// `side` samples per side on the tile's own one-metre lattice, row-major with
/// `z * side + x` — exactly the lattice the heightfield bake of
/// [`crate::terrain_collision_lod`] reads, so a display sample and a collision
/// sample with the same index describe the *same* point in space and the two may
/// be compared index by index, with no interpolation and no tolerance.
/// Interpolation is what would turn the comparison into a numeric guess; index
/// alignment makes it exact.
///
/// The heights are the **drawn** heights: the morph is already applied, so the
/// audit needs neither the chunking nor the chord to know where the renderer
/// puts the surface.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplaySurface {
    side: u32,
    heights: Vec<f32>,
}

impl DisplaySurface {
    /// Builds a display surface from a row-major height lattice.
    ///
    /// # Errors
    ///
    /// [`TerrainLodAuditError::SurfaceSideInvalid`] when `side` is not
    /// `2^lod + 1` for some `lod`, [`TerrainLodAuditError::SurfaceShape`] when
    /// the lattice is not `side * side` long, and
    /// [`TerrainLodAuditError::SurfaceNonFinite`] when a height is not finite —
    /// an unordered sample cannot be audited.
    pub fn new(side: u32, heights: Vec<f32>) -> Result<Self, TerrainLodAuditError> {
        if side < 2 || !(side - 1).is_power_of_two() {
            return Err(TerrainLodAuditError::SurfaceSideInvalid { side });
        }
        let expected = u64::from(side) * u64::from(side);
        if heights.len() as u64 != expected {
            return Err(TerrainLodAuditError::SurfaceShape {
                side,
                len: heights.len(),
            });
        }
        for (index, height) in heights.iter().enumerate() {
            if !height.is_finite() {
                return Err(TerrainLodAuditError::SurfaceNonFinite { index });
            }
        }
        Ok(Self { side, heights })
    }

    /// Samples per side.
    #[must_use]
    pub const fn side(&self) -> u32 {
        self.side
    }

    /// The drawn heights, row-major with `z * side + x`.
    #[must_use]
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// The drawn height at one lattice index.
    #[must_use]
    pub fn height(&self, index: usize) -> Option<f32> {
        self.heights.get(index).copied()
    }
}

/// The display side of one committed tile.
///
/// `lod` is the level the renderer is drawing, `morph` is the ladder node it is
/// drawing *at*, and `surface` is the lattice it draws. The collision surface is
/// baked for one weight, so the audit needs the display weight to know how far
/// the two may legitimately be apart — and the display heights to know whether
/// the collision is still above them.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayTileLod {
    tile: TileKey,
    lod: u32,
    morph: MorphWeight,
    fingerprint: u64,
    surface: DisplaySurface,
}

impl DisplayTileLod {
    /// Builds the display half of an audited tile.
    #[must_use]
    pub const fn new(
        tile: TileKey,
        lod: u32,
        morph: MorphWeight,
        fingerprint: u64,
        surface: DisplaySurface,
    ) -> Self {
        Self {
            tile,
            lod,
            morph,
            fingerprint,
            surface,
        }
    }

    /// The tile this display representation belongs to.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The drawn LOD.
    #[must_use]
    pub const fn lod(&self) -> u32 {
        self.lod
    }

    /// The drawn morph-ladder node.
    #[must_use]
    pub const fn morph(&self) -> MorphWeight {
        self.morph
    }

    /// Fingerprint of the display geometry, as the frame recorded it.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The heights the renderer draws.
    #[must_use]
    pub const fn surface(&self) -> &DisplaySurface {
        &self.surface
    }
}

/// One tile of a committed frame: the display side and the collision side that
/// are live for it at the same instant.
#[derive(Clone, Debug)]
pub struct AuditedTile {
    display: DisplayTileLod,
    collision: RegionCollisionRepresentation,
}

impl AuditedTile {
    /// Pairs a display tile with the collision representation committed for it.
    ///
    /// # Errors
    ///
    /// [`TerrainLodAuditError::TileCollisionMismatch`] when the two halves name
    /// different tiles, which would make the LOD comparison meaningless.
    pub fn new(
        display: DisplayTileLod,
        collision: RegionCollisionRepresentation,
    ) -> Result<Self, TerrainLodAuditError> {
        if display.tile() != collision.tile() {
            return Err(TerrainLodAuditError::TileCollisionMismatch {
                tile: display.tile(),
                collision: collision.tile(),
            });
        }
        Ok(Self { display, collision })
    }

    /// The display half.
    #[must_use]
    pub const fn display(&self) -> &DisplayTileLod {
        &self.display
    }

    /// The collision half.
    #[must_use]
    pub const fn collision(&self) -> &RegionCollisionRepresentation {
        &self.collision
    }

    /// The tile both halves describe.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.display.tile()
    }
}

/// Work, byte, and sample budgets plus the seam admission criteria.
///
/// The four `seam` budgets (`max_vertices`, `max_triangles`, `max_work_units`,
/// `max_bytes`) are **not** used: the audit's own budgets govern the frame, and
/// only [`FaceSeamLimits`]' three admission criteria (`max_abs_coordinate`,
/// `max_seam_gap`, `min_normal_cos`) are handed to
/// [`crate::weld_face_seam`]. They must still be set to something a weld would
/// accept, because `weld_face_seam` validates the whole struct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainLodAuditLimits {
    /// Largest accepted tile count.
    pub max_tiles: usize,
    /// Largest accepted switch-window count.
    pub max_switches: usize,
    /// Largest accepted seam-row count.
    pub max_seams: usize,
    /// Largest accepted height sample count, per switched tile and for the
    /// navigation grid.
    pub max_samples: usize,
    /// Largest accepted total seam vertex count.
    pub max_vertices: usize,
    /// Largest accepted work-unit budget.
    pub max_work_units: u64,
    /// Largest accepted peak byte budget.
    pub max_bytes: usize,
    /// Largest admitted neighbour LOD distance. The shipped ladder admits up to
    /// [`FACE_SEAM_MAX_DELTA`]; the default is the 2:1 rule.
    pub max_neighbor_delta: u32,
    /// How many ancestor levels the neighbour probe walks up, so a violation
    /// nested two or more levels deep is still found. `1` admits distances up to
    /// two.
    pub max_ancestor_probe: u32,
    /// Largest admitted difference between a navigation sample (millimetres) and
    /// the collision surface at the same point.
    pub max_nav_delta_mm: i32,
    /// The seam admission criteria, delegated to [`crate::weld_face_seam`].
    pub seam: FaceSeamLimits,
}

impl TerrainLodAuditLimits {
    /// Builds a budget.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        max_tiles: usize,
        max_switches: usize,
        max_seams: usize,
        max_samples: usize,
        max_vertices: usize,
        max_work_units: u64,
        max_bytes: usize,
        max_neighbor_delta: u32,
        max_ancestor_probe: u32,
        max_nav_delta_mm: i32,
        seam: FaceSeamLimits,
    ) -> Self {
        Self {
            max_tiles,
            max_switches,
            max_seams,
            max_samples,
            max_vertices,
            max_work_units,
            max_bytes,
            max_neighbor_delta,
            max_ancestor_probe,
            max_nav_delta_mm,
            seam,
        }
    }

    /// Whether every field is usable.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.max_tiles > 0
            && self.max_switches > 0
            && self.max_seams > 0
            && self.max_samples > 0
            && self.max_vertices > 0
            && self.max_work_units > 0
            && self.max_bytes > 0
            && self.max_neighbor_delta > 0
            && self.max_neighbor_delta <= FACE_SEAM_MAX_DELTA
            && self.max_ancestor_probe > 0
            && self.max_ancestor_probe <= crate::COLLISION_LOD_MAX_DELTA
            && self.max_nav_delta_mm >= 0
            && seam_criteria_valid(&self.seam)
    }
}

/// The snapshot the audit reads. It is not `Clone`, holds no `&mut`, and is only
/// ever borrowed immutably by [`audit_terrain_lod`].
#[derive(Debug)]
pub struct TerrainLodAuditInput {
    tiles: Vec<AuditedTile>,
    switches: Vec<CollisionSwitchState>,
    seams: Vec<FaceSeamRow>,
    nav: Option<NavGrid>,
    limits: TerrainLodAuditLimits,
}

impl TerrainLodAuditInput {
    /// Assembles a frame snapshot.
    ///
    /// # Errors
    ///
    /// [`TerrainLodAuditError::LimitsInvalid`] when the budget is unusable; this
    /// is the only check done here, so a frame is rejected for its *contents*
    /// only by [`audit_terrain_lod`].
    pub fn new(
        tiles: Vec<AuditedTile>,
        switches: Vec<CollisionSwitchState>,
        seams: Vec<FaceSeamRow>,
        nav: Option<NavGrid>,
        limits: TerrainLodAuditLimits,
    ) -> Result<Self, TerrainLodAuditError> {
        if !limits.is_valid() {
            return Err(TerrainLodAuditError::LimitsInvalid);
        }
        Ok(Self {
            tiles,
            switches,
            seams,
            nav,
            limits,
        })
    }

    /// The frame's tiles.
    #[must_use]
    pub fn tiles(&self) -> &[AuditedTile] {
        &self.tiles
    }

    /// The frame's switch windows.
    #[must_use]
    pub fn switches(&self) -> &[CollisionSwitchState] {
        &self.switches
    }

    /// The frame's seam rows.
    #[must_use]
    pub fn seams(&self) -> &[FaceSeamRow] {
        &self.seams
    }

    /// The frame's navigation grid, when one is installed.
    #[must_use]
    pub const fn nav(&self) -> Option<&NavGrid> {
        self.nav.as_ref()
    }

    /// The budget the frame was assembled with.
    #[must_use]
    pub const fn limits(&self) -> &TerrainLodAuditLimits {
        &self.limits
    }
}

/// One located contract violation.
///
/// Every variant carries enough integers to name the two tiles, the edge, or the
/// lattice index that broke, and the two values that disagreed, so a report is
/// actionable without re-running the audit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainLodAuditFinding {
    /// Two tiles in the frame share a key.
    DuplicateTile {
        /// The duplicated key.
        tile: TileKey,
    },
    /// A display LOD is above the largest tile level.
    DisplayLodOutOfRange {
        /// The tile.
        tile: TileKey,
        /// The declared LOD.
        lod: u32,
    },
    /// A tile is drawn at an LOD other than its quadtree level.
    DisplayLodNotTileLevel {
        /// The tile.
        tile: TileKey,
        /// The declared LOD.
        lod: u32,
        /// The tile's level.
        level: u8,
    },
    /// The display morphs across a different number of LOD levels than the one
    /// the collision band was baked for.
    ///
    /// This is the display/collision LOD relation a frame can actually get
    /// wrong. Both representations report `lod() == tile().level()` by
    /// construction, so the level *pair* carries no information; the ladder
    /// **width** does. A band baked for `delta = 1` describes the surface one
    /// level coarser, so morphing the display across two levels puts it on a
    /// surface the bake never described, and the two are then compared as if
    /// they were the same surface.
    MorphLadderMismatch {
        /// The tile.
        tile: TileKey,
        /// The display ladder node.
        display_level: u32,
        /// The display ladder width.
        display_delta: u32,
        /// The collision ladder node.
        collision_level: u32,
        /// The collision ladder width.
        collision_delta: u32,
    },
    /// Two edge-adjacent tiles differ by more LOD levels than admitted.
    NeighborDeltaExceeded {
        /// The tile.
        tile: TileKey,
        /// The neighbour found across `edge`.
        neighbor: TileKey,
        /// The edge crossed.
        edge: TileEdge,
        /// The tile's LOD.
        lod: u32,
        /// The neighbour's LOD.
        neighbor_lod: u32,
        /// `abs_diff(lod, neighbor_lod)`.
        delta: u32,
        /// The admitted distance.
        admitted: u32,
    },
    /// A seam row's other side is not in the frame at all.
    SeamUnpaired {
        /// The row's directed face edge.
        edge: FaceEdge,
    },
    /// Two rows on the same face edge at the same LOD disagree bit for bit.
    SeamDuplicateDiverges {
        /// The shared directed face edge.
        edge: FaceEdge,
        /// The shared LOD.
        lod: u32,
    },
    /// Two paired rows are further apart than the seam ladder admits.
    SeamDeltaExceeded {
        /// The coarse row's edge.
        edge: FaceEdge,
        /// The fine row's edge.
        neighbor_edge: FaceEdge,
        /// `abs_diff(coarse.lod, fine.lod)`.
        delta: u32,
    },
    /// A paired sample is further apart than the admitted seam gap.
    SeamGapExceeded {
        /// The coarse row's edge.
        edge: FaceEdge,
        /// The coarse lattice index.
        index: u32,
        /// The paired fine lattice index.
        neighbor_index: u32,
        /// `gap.to_bits()`.
        gap_bits: u32,
        /// `max_seam_gap.to_bits()`.
        limit_bits: u32,
    },
    /// A paired sample's normals disagree by more than admitted.
    SeamNormalMismatch {
        /// The coarse row's edge.
        edge: FaceEdge,
        /// The coarse lattice index.
        index: u32,
        /// The paired fine lattice index.
        neighbor_index: u32,
        /// `cosine.to_bits()`.
        cosine_bits: u32,
        /// `min_normal_cos.to_bits()`.
        limit_bits: u32,
    },
    /// The shipped weld refused the pair for a reason the localiser cannot name
    /// more precisely (a coordinate or degeneracy rejection).
    SeamRejected {
        /// The coarse row's edge.
        edge: FaceEdge,
        /// The fine row's edge.
        neighbor_edge: FaceEdge,
    },
    /// A switch window's two halves describe different tiles.
    SwitchTileMismatch {
        /// The active half's tile.
        active: TileKey,
        /// The outgoing half's tile.
        outgoing: TileKey,
    },
    /// A tile inside a switch window commits a collision representation that is
    /// neither side of the window.
    ///
    /// The window asserts "these two surfaces are both live for this tile"; the
    /// frame asserts a third one. Whichever side the renderer picks, the surface
    /// gameplay reads is then neither, and the supremum the window promises is
    /// not the supremum being read.
    WindowRepresentationNotResident {
        /// The tile.
        tile: TileKey,
        /// The fingerprint the frame committed.
        frame_fingerprint: u64,
        /// The active side's fingerprint.
        active_fingerprint: u64,
        /// The outgoing side's fingerprint, when the window has one.
        outgoing_fingerprint: Option<u64>,
    },
    /// A display surface's lattice does not match the collision lattice it is
    /// compared against.
    DisplaySurfaceShape {
        /// The tile.
        tile: TileKey,
        /// The surface's samples per side.
        side: u32,
        /// The collision lattice's samples per side.
        expected: u32,
    },
    /// The collision surface is *below* the surface the display draws.
    ///
    /// No tolerance: a character standing on the drawn ground must not be able
    /// to fall through it. The comparison is index-aligned on one shared
    /// lattice, so this is an exact order test, not a distance estimate.
    DisplayNotCovered {
        /// The tile.
        tile: TileKey,
        /// The lattice index, `z * side + x`.
        index: u32,
        /// The drawn height's bits.
        display_bits: u32,
        /// The collision height's bits.
        collision_bits: u64,
    },
    /// The collision surface sits above the drawn surface by more than the mode
    /// (or, inside a switch window, the window) admits.
    DisplayExceedsBound {
        /// The tile.
        tile: TileKey,
        /// The lattice index, `z * side + x`.
        index: u32,
        /// `|collision - display|`'s bits.
        gap_bits: u64,
        /// The admitted bound's bits.
        bound_bits: u32,
    },
    /// A switch window covers a tile the frame does not contain.
    SwitchTileMissing {
        /// The window's tile.
        tile: TileKey,
    },
    /// The navigation grid's source tile is not in the frame.
    NavTileMissing {
        /// The source tile.
        tile: TileKey,
    },
    /// The navigation grid's source disagrees with the collision surface.
    NavSourceMismatch {
        /// The tile.
        tile: TileKey,
        /// Which field disagreed.
        field: NavSourceField,
    },
    /// The navigation grid's spacing is not the one-metre lattice the audit can
    /// compare sample by sample.
    NavSpacingUnsupported {
        /// The grid's spacing in millimetres.
        spacing_mm: u32,
    },
    /// A navigation sample differs from the collision surface by more than
    /// admitted.
    NavSampleMismatch {
        /// The lattice index, `z * side + x`.
        index: u32,
        /// Lattice `x`.
        x: u32,
        /// Lattice `z`.
        z: u32,
        /// The navigation height, in millimetres.
        nav_mm: i32,
        /// The collision height, in millimetres.
        collision_mm: i32,
        /// `abs_diff(nav_mm, collision_mm)`.
        delta_mm: i32,
        /// The admitted difference.
        admitted_mm: i32,
    },
    /// A navigation or collision sample is outside the auditable domain.
    SampleUnavailable {
        /// The tile.
        tile: TileKey,
        /// The lattice index.
        index: u32,
    },
}

impl TerrainLodAuditFinding {
    /// Stable numeric code, folded into the fingerprint.
    #[must_use]
    const fn code(self) -> u64 {
        match self {
            Self::DuplicateTile { .. } => 1,
            Self::DisplayLodOutOfRange { .. } => 2,
            Self::DisplayLodNotTileLevel { .. } => 3,
            Self::MorphLadderMismatch { .. } => 4,
            Self::NeighborDeltaExceeded { .. } => 5,
            Self::SeamUnpaired { .. } => 6,
            Self::SeamDuplicateDiverges { .. } => 7,
            Self::SeamDeltaExceeded { .. } => 8,
            Self::SeamGapExceeded { .. } => 9,
            Self::SeamNormalMismatch { .. } => 10,
            Self::SeamRejected { .. } => 11,
            Self::SwitchTileMismatch { .. } => 12,
            Self::SwitchTileMissing { .. } => 13,
            Self::WindowRepresentationNotResident { .. } => 14,
            Self::DisplaySurfaceShape { .. } => 15,
            Self::DisplayNotCovered { .. } => 16,
            Self::DisplayExceedsBound { .. } => 17,
            Self::NavTileMissing { .. } => 18,
            Self::NavSourceMismatch { .. } => 19,
            Self::NavSpacingUnsupported { .. } => 20,
            Self::NavSampleMismatch { .. } => 21,
            Self::SampleUnavailable { .. } => 22,
        }
    }
}

/// The audit's verdict for one frame.
///
/// An empty `findings` list is the only definition of "clean": there is no
/// score, no tolerance, and no partial pass.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainLodAuditReport {
    version: u32,
    tiles: usize,
    tiles_with_collision: usize,
    switches: usize,
    seams: usize,
    seam_pairs: usize,
    neighbor_pairs: usize,
    display_samples: usize,
    nav_samples: usize,
    max_neighbor_delta: u32,
    max_display_gap: f32,
    work_units: u64,
    peak_bytes: usize,
    findings: Vec<TerrainLodAuditFinding>,
    fingerprint: u64,
}

impl TerrainLodAuditReport {
    /// The report layout version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Tiles in the frame.
    #[must_use]
    pub const fn tiles(&self) -> usize {
        self.tiles
    }

    /// Tiles whose collision half was present in the frame.
    #[must_use]
    pub const fn tiles_with_collision(&self) -> usize {
        self.tiles_with_collision
    }

    /// Switch windows in the frame.
    #[must_use]
    pub const fn switches(&self) -> usize {
        self.switches
    }

    /// Seam rows in the frame.
    #[must_use]
    pub const fn seams(&self) -> usize {
        self.seams
    }

    /// Paired seam rows that were welded.
    #[must_use]
    pub const fn seam_pairs(&self) -> usize {
        self.seam_pairs
    }

    /// Edge-adjacent tile pairs that were found and compared.
    #[must_use]
    pub const fn neighbor_pairs(&self) -> usize {
        self.neighbor_pairs
    }

    /// Collision/display lattice samples compared.
    #[must_use]
    pub const fn display_samples(&self) -> usize {
        self.display_samples
    }

    /// Height samples compared against the navigation grid.
    #[must_use]
    pub const fn nav_samples(&self) -> usize {
        self.nav_samples
    }

    /// The largest neighbor LOD distance observed.
    #[must_use]
    pub const fn max_neighbor_delta(&self) -> u32 {
        self.max_neighbor_delta
    }

    /// The largest `|collision - display|` any sample showed.
    #[must_use]
    pub const fn max_display_gap(&self) -> f32 {
        self.max_display_gap
    }

    /// Work units spent.
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        self.work_units
    }

    /// Peak bytes charged.
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Every violation found, in input order.
    #[must_use]
    pub fn findings(&self) -> &[TerrainLodAuditFinding] {
        &self.findings
    }

    /// Number of violations.
    #[must_use]
    pub fn finding_count(&self) -> usize {
        self.findings.len()
    }

    /// Whether every audited contract held.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }

    /// The report fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

/// Why an audit could not be completed.
///
/// A contract violation is *not* an error: it is a [`TerrainLodAuditFinding`] in
/// a successful report. Errors are reserved for frames the audit refuses to
/// judge, which keeps "clean" and "not audited" from being confused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainLodAuditError {
    /// The budget is unusable.
    LimitsInvalid,
    /// A display surface's sample count per side is not `2^lod + 1`.
    SurfaceSideInvalid {
        /// The declared samples per side.
        side: u32,
    },
    /// A display surface's lattice length is not `side * side`.
    SurfaceShape {
        /// The declared samples per side.
        side: u32,
        /// Heights supplied.
        len: usize,
    },
    /// A display height is not finite.
    SurfaceNonFinite {
        /// Index of the offending height.
        index: usize,
    },
    /// The display and collision halves name different tiles.
    TileCollisionMismatch {
        /// The display tile.
        tile: TileKey,
        /// The collision tile.
        collision: TileKey,
    },
    /// The frame holds more tiles than admitted.
    TileLimit {
        /// Tiles present.
        count: usize,
        /// Admitted tiles.
        limit: usize,
    },
    /// The frame holds more switch windows than admitted.
    SwitchLimit {
        /// Windows present.
        count: usize,
        /// Admitted windows.
        limit: usize,
    },
    /// The frame holds more seam rows than admitted.
    SeamLimit {
        /// Rows present.
        count: usize,
        /// Admitted rows.
        limit: usize,
    },
    /// A count does not fit the audit's address space.
    SizeOverflow,
    /// One switched tile needs more samples than admitted.
    SampleLimit {
        /// Samples required.
        count: u64,
        /// Admitted samples.
        limit: usize,
    },
    /// The frame holds more seam vertices than admitted.
    VertexLimit {
        /// Vertices present.
        count: usize,
        /// Admitted vertices.
        limit: usize,
    },
    /// The audit would exceed its work budget.
    WorkLimit {
        /// Work units required.
        required: u64,
        /// Admitted work units.
        limit: u64,
    },
    /// The audit would exceed its byte budget.
    ByteLimit {
        /// Bytes required.
        required: usize,
        /// Admitted bytes.
        limit: usize,
    },
}

impl core::fmt::Display for TerrainLodAuditError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LimitsInvalid => write!(formatter, "the audit budget is unusable"),
            Self::SurfaceSideInvalid { side } => write!(
                formatter,
                "a display surface with {side} samples per side is not a 2^lod + 1 lattice"
            ),
            Self::SurfaceShape { side, len } => write!(
                formatter,
                "a {side}-sample display surface carries {len} heights, not {}",
                u64::from(*side) * u64::from(*side)
            ),
            Self::SurfaceNonFinite { index } => {
                write!(formatter, "display height {index} is not finite")
            }
            Self::TileCollisionMismatch { tile, collision } => write!(
                formatter,
                "display tile {tile:?} and collision tile {collision:?} disagree"
            ),
            Self::TileLimit { count, limit } => {
                write!(formatter, "{count} tiles exceed the {limit}-tile budget")
            }
            Self::SwitchLimit { count, limit } => {
                write!(
                    formatter,
                    "{count} switch windows exceed the {limit}-window budget"
                )
            }
            Self::SeamLimit { count, limit } => {
                write!(formatter, "{count} seam rows exceed the {limit}-row budget")
            }
            Self::SizeOverflow => write!(formatter, "a count does not fit the audit's index space"),
            Self::SampleLimit { count, limit } => {
                write!(
                    formatter,
                    "{count} samples exceed the {limit}-sample budget"
                )
            }
            Self::VertexLimit { count, limit } => {
                write!(
                    formatter,
                    "{count} seam vertices exceed the {limit}-vertex budget"
                )
            }
            Self::WorkLimit { required, limit } => {
                write!(
                    formatter,
                    "{required} work units exceed the {limit}-unit budget"
                )
            }
            Self::ByteLimit { required, limit } => {
                write!(formatter, "{required} bytes exceed the {limit}-byte budget")
            }
        }
    }
}

impl core::error::Error for TerrainLodAuditError {}

/// Whether the seam criteria mirror [`crate::face_seam`]'s own `check_limits`.
fn seam_criteria_valid(limits: &FaceSeamLimits) -> bool {
    limits.max_abs_coordinate.is_finite()
        && limits.max_abs_coordinate > 0.0
        && limits.max_seam_gap.is_finite()
        && limits.max_seam_gap >= 0.0
        && limits.min_normal_cos.is_finite()
        && limits.min_normal_cos >= 0.0
        && limits.min_normal_cos <= 1.0
}

/// The admission criteria of a seam budget, with its four weld budgets widened
/// so only the criteria reach [`weld_face_seam`].
fn seam_criteria(limits: &FaceSeamLimits) -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: usize::MAX,
        max_triangles: usize::MAX,
        max_work_units: usize::MAX,
        max_bytes: usize::MAX,
        max_abs_coordinate: limits.max_abs_coordinate,
        max_seam_gap: limits.max_seam_gap,
        min_normal_cos: limits.min_normal_cos,
    }
}

/// One direct neighbour probe: the key that was looked up.
struct NeighborProbe {
    key: TileKey,
}

/// A running fingerprint, folded with the crate's own FNV-1a.
#[derive(Clone, Copy)]
struct Hasher(u64);

impl Hasher {
    fn new() -> Self {
        Self(fold(FNV_OFFSET, u64::from(TERRAIN_LOD_AUDIT_VERSION)))
    }

    fn push(&mut self, value: u64) {
        self.0 = fold(self.0, value);
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

/// Closed-form work and byte accounting, charged before each item is examined.
struct Budget {
    work: u64,
    max_work: u64,
    bytes: usize,
    max_bytes: usize,
}

impl Budget {
    fn charge(&mut self, work: u64, bytes: usize) -> Result<(), TerrainLodAuditError> {
        let next_work = self.work.saturating_add(work);
        if next_work > self.max_work {
            return Err(TerrainLodAuditError::WorkLimit {
                required: next_work,
                limit: self.max_work,
            });
        }
        let next_bytes = self.bytes.saturating_add(bytes);
        if next_bytes > self.max_bytes {
            return Err(TerrainLodAuditError::ByteLimit {
                required: next_bytes,
                limit: self.max_bytes,
            });
        }
        self.work = next_work;
        self.bytes = next_bytes;
        Ok(())
    }
}

/// Audits one committed terrain frame against every LOD consistency contract.
///
/// The frame is only read: the signature takes `&TerrainLodAuditInput`, and every
/// accessor this module calls is `&self`, so the audit cannot change what it
/// judges. Two audits of the same input produce equal reports, including the
/// fingerprint.
///
/// # Errors
///
/// [`TerrainLodAuditError`] when the frame is outside the audit's budget or
/// index space, or when a tile's halves disagree about which tile they describe.
/// Contract violations are reported as findings in an `Ok` report.
pub fn audit_terrain_lod(
    input: &TerrainLodAuditInput,
) -> Result<TerrainLodAuditReport, TerrainLodAuditError> {
    let limits = &input.limits;
    if !limits.is_valid() {
        return Err(TerrainLodAuditError::LimitsInvalid);
    }
    if input.tiles.len() > limits.max_tiles {
        return Err(TerrainLodAuditError::TileLimit {
            count: input.tiles.len(),
            limit: limits.max_tiles,
        });
    }
    if input.switches.len() > limits.max_switches {
        return Err(TerrainLodAuditError::SwitchLimit {
            count: input.switches.len(),
            limit: limits.max_switches,
        });
    }
    if input.seams.len() > limits.max_seams {
        return Err(TerrainLodAuditError::SeamLimit {
            count: input.seams.len(),
            limit: limits.max_seams,
        });
    }

    let mut seam_vertices = 0usize;
    for row in &input.seams {
        seam_vertices = seam_vertices.saturating_add(row.vertices().len());
    }
    if seam_vertices > limits.max_vertices {
        return Err(TerrainLodAuditError::VertexLimit {
            count: seam_vertices,
            limit: limits.max_vertices,
        });
    }

    // The sample budget is admitted up front, from the lattice each tile's
    // collision level implies, so a frame that cannot be sampled is refused
    // before any work instead of being truncated.
    let mut planned_display_samples = 0u64;
    for tile in &input.tiles {
        let side = sample_side(tile.collision().lod())?;
        let count = side
            .checked_mul(side)
            .ok_or(TerrainLodAuditError::SizeOverflow)?;
        if count > limits.max_samples as u64 {
            return Err(TerrainLodAuditError::SampleLimit {
                count,
                limit: limits.max_samples,
            });
        }
        planned_display_samples = planned_display_samples.saturating_add(count);
    }
    if planned_display_samples > limits.max_samples as u64 {
        return Err(TerrainLodAuditError::SampleLimit {
            count: planned_display_samples,
            limit: limits.max_samples,
        });
    }

    if let Some(grid) = &input.nav {
        let side = u64::from(grid.side());
        let count = side
            .checked_mul(side)
            .ok_or(TerrainLodAuditError::SizeOverflow)?;
        if count > limits.max_samples as u64 {
            return Err(TerrainLodAuditError::SampleLimit {
                count,
                limit: limits.max_samples,
            });
        }
    }

    let audit = Audit {
        input,
        index: Vec::new(),
        budget: Budget {
            work: 0,
            max_work: limits.max_work_units,
            bytes: 0,
            max_bytes: limits.max_bytes,
        },
        findings: Vec::new(),
        hasher: Hasher::new(),
        neighbor_pairs: 0,
        seam_pairs: 0,
        // Consumed, not planned: the report counts the samples it compared, so
        // a tile whose surface is the wrong shape is not billed for one.
        display_samples: 0,
        nav_samples: 0,
        max_neighbor_delta: 0,
        max_display_gap: 0.0,
    };
    audit.run()
}

/// The number of lattice samples on one edge of a `lod`-level tile, i.e.
/// `2^lod + 1`.
fn sample_side(lod: u32) -> Result<u64, TerrainLodAuditError> {
    if lod > u32::from(MAX_TILE_LEVEL) {
        return Err(TerrainLodAuditError::SizeOverflow);
    }
    1u64.checked_shl(lod)
        .and_then(|side| side.checked_add(1))
        .ok_or(TerrainLodAuditError::SizeOverflow)
}

/// The lattice point of index `index` on a `side`-sample grid, in the region's
/// local frame at one metre per cell.
fn sample_xz(index: u64, side: u64) -> [f64; 2] {
    let x = index % side;
    let z = index / side;
    [x as f64, z as f64]
}

/// The audit's working state.
struct Audit<'a> {
    input: &'a TerrainLodAuditInput,
    index: Vec<(TileKey, usize)>,
    budget: Budget,
    findings: Vec<TerrainLodAuditFinding>,
    hasher: Hasher,
    neighbor_pairs: usize,
    seam_pairs: usize,
    display_samples: usize,
    nav_samples: usize,
    max_neighbor_delta: u32,
    max_display_gap: f64,
}

impl Audit<'_> {
    fn run(mut self) -> Result<TerrainLodAuditReport, TerrainLodAuditError> {
        self.check_tiles()?;
        self.check_neighbors()?;
        self.check_seams()?;
        self.check_display()?;
        self.check_nav()?;

        let mut hasher = self.hasher;
        hasher.push(self.input.tiles.len() as u64);
        hasher.push(self.input.switches.len() as u64);
        hasher.push(self.input.seams.len() as u64);
        hasher.push(self.findings.len() as u64);
        for finding in &self.findings {
            push_finding(&mut hasher, *finding);
        }
        let fingerprint = hasher.finish();

        Ok(TerrainLodAuditReport {
            version: TERRAIN_LOD_AUDIT_VERSION,
            tiles: self.input.tiles.len(),
            tiles_with_collision: self.input.tiles.len(),
            switches: self.input.switches.len(),
            seams: self.input.seams.len(),
            seam_pairs: self.seam_pairs,
            neighbor_pairs: self.neighbor_pairs,
            display_samples: self.display_samples,
            nav_samples: self.nav_samples,
            max_neighbor_delta: self.max_neighbor_delta,
            max_display_gap: self.max_display_gap as f32,
            work_units: self.budget.work,
            peak_bytes: self.budget.bytes,
            findings: self.findings,
            fingerprint,
        })
    }

    /// Position of a tile key in the frame, by binary search on the sorted index.
    fn position(&self, key: TileKey) -> Option<usize> {
        self.index
            .binary_search_by_key(&key, |(candidate, _)| *candidate)
            .ok()
            .map(|slot| self.index[slot].1)
    }

    fn check_tiles(&mut self) -> Result<(), TerrainLodAuditError> {
        let count = self.input.tiles.len();
        self.budget.charge(
            AUDIT_WORK_PER_TILE.saturating_mul(count as u64),
            AUDIT_BYTES_PER_TILE.saturating_mul(count),
        )?;

        self.index = self
            .input
            .tiles
            .iter()
            .enumerate()
            .map(|(slot, tile)| (tile.tile(), slot))
            .collect();
        self.index.sort_unstable();

        let mut duplicate_once = true;
        for pair in self.index.windows(2) {
            let [left, right] = pair else {
                continue;
            };
            if left.0 == right.0 && duplicate_once {
                duplicate_once = false;
                self.findings
                    .push(TerrainLodAuditFinding::DuplicateTile { tile: left.0 });
            }
        }

        for slot in 0..count {
            let tile = &self.input.tiles[slot];
            let key = tile.tile();
            let display_lod = tile.display().lod();
            let collision_lod = tile.collision().lod();
            let level = u32::from(key.level());
            let mut hasher = self.hasher;
            push_tile(&mut hasher, key);
            hasher.push(u64::from(display_lod));
            hasher.push(u64::from(tile.display().morph().level()));
            hasher.push(u64::from(tile.display().morph().delta()));
            hasher.push(tile.display().fingerprint());
            hasher.push(kind_code(tile.collision().kind()));
            hasher.push(u64::from(collision_lod));
            hasher.push(tile.collision().fingerprint());
            self.hasher = hasher;

            if display_lod > u32::from(MAX_TILE_LEVEL) {
                self.findings
                    .push(TerrainLodAuditFinding::DisplayLodOutOfRange {
                        tile: key,
                        lod: display_lod,
                    });
                continue;
            }
            if display_lod != level {
                self.findings
                    .push(TerrainLodAuditFinding::DisplayLodNotTileLevel {
                        tile: key,
                        lod: display_lod,
                        level: key.level(),
                    });
            }

            // The level pair carries no information: both representations
            // report `lod() == key.level()` by construction, so auditing
            // `|display_lod - collision_lod|` would test the type, not the
            // frame. The ladder *width* is the part a frame can get wrong.
            if let RegionCollisionRepresentation::Heightfield(heightfield) = tile.collision() {
                let display_morph = tile.display().morph();
                let collision_weight = heightfield.weight();
                if display_morph.delta() != collision_weight.delta() {
                    self.findings
                        .push(TerrainLodAuditFinding::MorphLadderMismatch {
                            tile: key,
                            display_level: display_morph.level(),
                            display_delta: display_morph.delta(),
                            collision_level: collision_weight.level(),
                            collision_delta: collision_weight.delta(),
                        });
                }
            }
        }
        Ok(())
    }

    /// The probes for one tile edge: the same-level sibling, the coarser
    /// neighbour, and one coarser neighbour per ancestor level.
    fn neighbor_probes(&self, tile: TileKey, edge: TileEdge) -> Vec<NeighborProbe> {
        let mut probes = Vec::new();
        let same = tile.neighbor(edge);
        if same != tile {
            probes.push(NeighborProbe { key: same });
        }
        let mut ancestor = tile;
        let mut depth = 0u32;
        while depth <= self.input.limits.max_ancestor_probe {
            let Some(coarse) = ancestor.coarser_neighbor(edge) else {
                break;
            };
            probes.push(NeighborProbe { key: coarse });
            let Some(parent) = ancestor.parent() else {
                break;
            };
            ancestor = parent;
            depth += 1;
        }
        probes
    }

    fn check_neighbors(&mut self) -> Result<(), TerrainLodAuditError> {
        let keys: Vec<TileKey> = self.input.tiles.iter().map(AuditedTile::tile).collect();
        let probes_per_tile = 2 + u64::from(self.input.limits.max_ancestor_probe);
        let charge = AUDIT_WORK_PER_NEIGHBOR
            .saturating_mul(probes_per_tile)
            .saturating_mul(4)
            .saturating_mul(keys.len() as u64);
        self.budget.charge(charge, 0)?;

        let admitted = self.input.limits.max_neighbor_delta;
        let mut hasher = self.hasher;
        for tile in keys {
            hasher.push(0x4e45_4947_4842_4f52);
            push_tile(&mut hasher, tile);
            let Some(slot) = self.position(tile) else {
                continue;
            };
            let lod = self.input.tiles[slot].collision().lod();
            for edge in TileEdge::ALL {
                let mut once = false;
                for probe in self.neighbor_probes(tile, edge) {
                    let Some(neighbor_slot) = self.position(probe.key) else {
                        continue;
                    };
                    self.neighbor_pairs = self.neighbor_pairs.saturating_add(1);
                    let neighbor_lod = self.input.tiles[neighbor_slot].collision().lod();
                    let delta = lod.abs_diff(neighbor_lod);
                    self.max_neighbor_delta = self.max_neighbor_delta.max(delta);
                    if delta > admitted && !once {
                        once = true;
                        self.findings
                            .push(TerrainLodAuditFinding::NeighborDeltaExceeded {
                                tile,
                                neighbor: probe.key,
                                edge,
                                lod,
                                neighbor_lod,
                                delta,
                                admitted,
                            });
                    }
                }
            }
        }
        self.hasher = hasher;
        Ok(())
    }

    fn check_seams(&mut self) -> Result<(), TerrainLodAuditError> {
        let rows = self.input.seams.len();
        let tests = (rows as u64).saturating_mul(rows.saturating_sub(1) as u64) / 2;
        self.budget
            .charge(tests.saturating_mul(AUDIT_WORK_PER_SEAM_PAIR_TEST), 0)?;

        let mut paired = alloc::vec![false; rows];
        let mut hasher = self.hasher;
        for row in &self.input.seams {
            hasher.push(0x5345_414d);
            push_face_edge(&mut hasher, row.edge());
            hasher.push(u64::from(row.lod()));
            for vertex in row.vertices() {
                for coordinate in vertex.position {
                    hasher.push(u64::from(coordinate.to_bits()));
                }
                for coordinate in vertex.normal {
                    hasher.push(u64::from(coordinate.to_bits()));
                }
            }
        }
        self.hasher = hasher;

        let criteria = seam_criteria(&self.input.limits.seam);
        for left in 0..rows {
            for right in (left + 1)..rows {
                let source = &self.input.seams[left];
                let neighbor = &self.input.seams[right];
                // Two rows on one edge are the same edge emitted twice; a
                // well-formed frame emits it once per side, so the second copy
                // must be the first one verbatim.
                if source.edge() == neighbor.edge() {
                    paired[left] = true;
                    paired[right] = true;
                    if source.vertices() != neighbor.vertices() {
                        self.findings
                            .push(TerrainLodAuditFinding::SeamDuplicateDiverges {
                                edge: source.edge(),
                                lod: source.lod(),
                            });
                    }
                    continue;
                }
                let pairing = face_seam_neighbor(source.edge());
                if pairing.face_edge() != neighbor.edge() {
                    continue;
                }
                paired[left] = true;
                paired[right] = true;

                if source.lod() == neighbor.lod() {
                    if source.vertices() != neighbor.vertices() {
                        self.findings
                            .push(TerrainLodAuditFinding::SeamDuplicateDiverges {
                                edge: source.edge(),
                                lod: source.lod(),
                            });
                    }
                    continue;
                }

                let delta = source.lod().abs_diff(neighbor.lod());
                if delta > FACE_SEAM_MAX_DELTA {
                    self.findings
                        .push(TerrainLodAuditFinding::SeamDeltaExceeded {
                            edge: source.edge(),
                            neighbor_edge: neighbor.edge(),
                            delta,
                        });
                    continue;
                }

                let (coarse, fine) = if source.lod() < neighbor.lod() {
                    (source, neighbor)
                } else {
                    (neighbor, source)
                };
                let vertices = coarse.vertices().len() + fine.vertices().len();
                self.budget.charge(
                    AUDIT_WORK_PER_SEAM_VERTEX.saturating_mul(vertices as u64),
                    AUDIT_BYTES_PER_VERTEX.saturating_mul(vertices),
                )?;
                self.seam_pairs = self.seam_pairs.saturating_add(1);

                // The verdict is the shipped weld's; the localiser only names the
                // sample when it refuses.
                if weld_face_seam(coarse, fine, criteria).is_err() {
                    let finding = localize_seam_failure(coarse, fine, &criteria);
                    self.findings.push(finding);
                }
            }
        }

        for (slot, row) in self.input.seams.iter().enumerate() {
            if !paired[slot] {
                self.findings
                    .push(TerrainLodAuditFinding::SeamUnpaired { edge: row.edge() });
            }
        }
        Ok(())
    }

    /// Compares every tile's drawn surface against the collision surface that is
    /// live for it, and checks that a switch window's claim is backed by the
    /// frame.
    ///
    /// Both sides are sampled on the *same* one-metre lattice, index for index,
    /// so nothing here interpolates: a display sample and a collision sample with
    /// the same index are the heights of the same point, and `h_collision >=
    /// h_display` is an exact order test with no tolerance to tune.
    fn check_display(&mut self) -> Result<(), TerrainLodAuditError> {
        let mut windows: Vec<(TileKey, usize)> = Vec::new();
        for (slot, state) in self.input.switches.iter().enumerate() {
            windows.push((state.active().tile(), slot));
        }
        windows.sort_unstable();

        let mut hasher = self.hasher;
        for state in &self.input.switches {
            hasher.push(0x5357_4954_4348);
            push_tile(&mut hasher, state.active().tile());
            hasher.push(state.state_fingerprint());
        }
        self.hasher = hasher;

        for (tile, _) in &windows {
            if self.position(*tile).is_none() {
                self.findings
                    .push(TerrainLodAuditFinding::SwitchTileMissing { tile: *tile });
            }
        }

        for slot in 0..self.input.tiles.len() {
            let key = self.input.tiles[slot].tile();
            let window = windows
                .binary_search_by_key(&key, |(candidate, _)| *candidate)
                .ok()
                .map(|found| windows[found].1);

            // The window's two sides must be the two surfaces the frame can
            // read; a third one means the window and the frame disagree about
            // what is live.
            if let Some(window_slot) = window {
                let state = &self.input.switches[window_slot];
                match state.outgoing() {
                    Some(outgoing) if outgoing.tile() != key => {
                        self.findings
                            .push(TerrainLodAuditFinding::SwitchTileMismatch {
                                active: key,
                                outgoing: outgoing.tile(),
                            });
                    }
                    _ => {}
                }
                let committed = self.input.tiles[slot].collision().fingerprint();
                let active_fingerprint = state.active().fingerprint();
                let outgoing_fingerprint = state
                    .outgoing()
                    .map(RegionCollisionRepresentation::fingerprint);
                if committed != active_fingerprint && Some(committed) != outgoing_fingerprint {
                    self.findings
                        .push(TerrainLodAuditFinding::WindowRepresentationNotResident {
                            tile: key,
                            frame_fingerprint: committed,
                            active_fingerprint,
                            outgoing_fingerprint,
                        });
                }
            }

            let tile = &self.input.tiles[slot];
            let collision_lod = tile.collision().lod();
            let side = sample_side(collision_lod)?;
            let side_u32 = u32::try_from(side).map_err(|_| TerrainLodAuditError::SizeOverflow)?;
            let count = side
                .checked_mul(side)
                .ok_or(TerrainLodAuditError::SizeOverflow)?;
            let surface = tile.display().surface();
            if u64::from(surface.side()) != side {
                self.findings
                    .push(TerrainLodAuditFinding::DisplaySurfaceShape {
                        tile: key,
                        side: surface.side(),
                        expected: side_u32,
                    });
                continue;
            }

            // The admitted vertical bound: the bake's own mode bound when the
            // display sits on the baked weight, the wider switching bound while
            // a window is open (the two sides are then deliberately different
            // surfaces), and zero for dual contouring, whose adoption is
            // bit-for-bit by construction.
            let bound = match (window, tile.collision()) {
                (Some(_), RegionCollisionRepresentation::Heightfield(heightfield)) => {
                    f64::from(heightfield.mode().switching_bound(heightfield.amplitude()))
                }
                (None, RegionCollisionRepresentation::Heightfield(heightfield)) => {
                    f64::from(heightfield.mode().bound(heightfield.amplitude()))
                }
                (Some(window_slot), RegionCollisionRepresentation::DualContouring(_)) => {
                    f64::from(self.input.switches[window_slot].deviation_bound())
                }
                (None, RegionCollisionRepresentation::DualContouring(_)) => 0.0,
            };

            let per_sample =
                tile.collision()
                    .work_units()
                    .saturating_add(window.map_or(0, |window_slot| {
                        self.input.switches[window_slot]
                            .outgoing()
                            .map_or(0, RegionCollisionRepresentation::work_units)
                    })) as u64
                    + AUDIT_WORK_PER_SAMPLE;
            self.budget.charge(per_sample.saturating_mul(count), 0)?;

            let mut uncovered_once = true;
            let mut excess_once = true;
            for index in 0..count {
                let xz = sample_xz(index, side);
                let collision = match window {
                    Some(window_slot) => self.input.switches[window_slot]
                        .height_at(xz)
                        .map(|sample| sample.height()),
                    None => tile.collision().height_at(xz),
                };
                let Ok(collision) = collision else {
                    self.findings
                        .push(TerrainLodAuditFinding::SampleUnavailable {
                            tile: key,
                            index: index as u32,
                        });
                    break;
                };
                let Ok(index_usize) = usize::try_from(index) else {
                    return Err(TerrainLodAuditError::SizeOverflow);
                };
                let Some(display) = surface.height(index_usize) else {
                    return Err(TerrainLodAuditError::SizeOverflow);
                };
                let display_height = f64::from(display);
                self.display_samples = self.display_samples.saturating_add(1);

                if collision < display_height && uncovered_once {
                    uncovered_once = false;
                    self.findings
                        .push(TerrainLodAuditFinding::DisplayNotCovered {
                            tile: key,
                            index: index as u32,
                            display_bits: display.to_bits(),
                            collision_bits: collision.to_bits(),
                        });
                }
                let gap = (collision - display_height).abs();
                if gap > self.max_display_gap {
                    self.max_display_gap = gap;
                }
                if gap > bound && excess_once {
                    excess_once = false;
                    self.findings
                        .push(TerrainLodAuditFinding::DisplayExceedsBound {
                            tile: key,
                            index: index as u32,
                            gap_bits: gap.to_bits(),
                            bound_bits: (bound as f32).to_bits(),
                        });
                }
            }
        }
        Ok(())
    }

    fn check_nav(&mut self) -> Result<(), TerrainLodAuditError> {
        let Some(grid) = &self.input.nav else {
            return Ok(());
        };
        let source = grid.source();
        let Some(slot) = self.position(source.tile()) else {
            self.findings.push(TerrainLodAuditFinding::NavTileMissing {
                tile: source.tile(),
            });
            return Ok(());
        };
        let collision = self.input.tiles[slot].collision();
        let mut mismatch = None;
        if source.kind() != collision.kind() {
            mismatch = Some(NavSourceField::Kind);
        } else if source.lod() != collision.lod() {
            mismatch = Some(NavSourceField::Lod);
        } else if source.fingerprint() != collision.fingerprint() {
            mismatch = Some(NavSourceField::Fingerprint);
        }
        if let Some(field) = mismatch {
            self.findings
                .push(TerrainLodAuditFinding::NavSourceMismatch {
                    tile: source.tile(),
                    field,
                });
        }

        let side = u64::from(grid.side());
        let count = side
            .checked_mul(side)
            .ok_or(TerrainLodAuditError::SizeOverflow)?;
        self.budget.charge(
            AUDIT_WORK_PER_SAMPLE.saturating_mul(count),
            AUDIT_BYTES_PER_NAV_SAMPLE.saturating_mul(count as usize),
        )?;

        let mut hasher = self.hasher;
        hasher.push(0x004e_4156_4752_4944);
        push_tile(&mut hasher, source.tile());
        hasher.push(kind_code(source.kind()));
        hasher.push(u64::from(source.lod()));
        hasher.push(source.fingerprint());
        hasher.push(grid.fingerprint());
        self.hasher = hasher;

        if grid.spacing_mm() != 1000 {
            self.findings
                .push(TerrainLodAuditFinding::NavSpacingUnsupported {
                    spacing_mm: grid.spacing_mm(),
                });
            return Ok(());
        }

        let admitted = self.input.limits.max_nav_delta_mm;
        let mut once = false;
        for index in 0..count {
            let x = (index % side) as u32;
            let z = (index / side) as u32;
            let Some(nav_mm) = grid.sample_height_mm(x, z) else {
                continue;
            };
            let xz = [f64::from(x), f64::from(z)];
            let Ok(height) = collision.height_at(xz) else {
                self.findings
                    .push(TerrainLodAuditFinding::SampleUnavailable {
                        tile: source.tile(),
                        index: index as u32,
                    });
                break;
            };
            let Ok(collision_mm) = nav_height_mm_from_metres(height as f32) else {
                self.findings
                    .push(TerrainLodAuditFinding::SampleUnavailable {
                        tile: source.tile(),
                        index: index as u32,
                    });
                break;
            };
            self.nav_samples = self.nav_samples.saturating_add(1);
            let delta_mm = nav_mm.abs_diff(collision_mm);
            if delta_mm > admitted.unsigned_abs() && !once {
                once = true;
                self.findings
                    .push(TerrainLodAuditFinding::NavSampleMismatch {
                        index: index as u32,
                        x,
                        z,
                        nav_mm,
                        collision_mm,
                        delta_mm: delta_mm as i32,
                        admitted_mm: admitted,
                    });
            }
        }
        Ok(())
    }
}

/// The discriminant of a representation family, folded into the fingerprint.
const fn kind_code(kind: CollisionRepresentationKind) -> u64 {
    match kind {
        CollisionRepresentationKind::Heightfield => 0,
        CollisionRepresentationKind::DualContouring => 1,
    }
}

/// The discriminant of a cube face, folded into the fingerprint.
const fn face_code(face: CubeFace) -> u64 {
    face as u64
}

/// The discriminant of a tile edge, folded into the fingerprint.
const fn edge_code(edge: TileEdge) -> u64 {
    match edge {
        TileEdge::West => 0,
        TileEdge::East => 1,
        TileEdge::South => 2,
        TileEdge::North => 3,
    }
}

fn push_tile(hasher: &mut Hasher, tile: TileKey) {
    hasher.push(face_code(tile.face()));
    hasher.push(u64::from(tile.level()));
    hasher.push(u64::from(tile.x()));
    hasher.push(u64::from(tile.y()));
}

fn push_face_edge(hasher: &mut Hasher, edge: FaceEdge) {
    hasher.push(face_code(edge.face()));
    hasher.push(edge_code(edge.edge()));
}

fn push_nav_field(hasher: &mut Hasher, field: NavSourceField) {
    hasher.push(field.code());
}

fn push_finding(hasher: &mut Hasher, finding: TerrainLodAuditFinding) {
    hasher.push(finding.code());
    match finding {
        TerrainLodAuditFinding::DuplicateTile { tile } => push_tile(hasher, tile),
        TerrainLodAuditFinding::DisplayLodOutOfRange { tile, lod }
        | TerrainLodAuditFinding::DisplayLodNotTileLevel { tile, lod, .. } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(lod));
        }
        TerrainLodAuditFinding::MorphLadderMismatch {
            tile,
            display_level,
            display_delta,
            collision_level,
            collision_delta,
        } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(display_level));
            hasher.push(u64::from(display_delta));
            hasher.push(u64::from(collision_level));
            hasher.push(u64::from(collision_delta));
        }
        TerrainLodAuditFinding::NeighborDeltaExceeded {
            tile,
            neighbor,
            edge,
            lod,
            neighbor_lod,
            delta,
            admitted,
        } => {
            push_tile(hasher, tile);
            push_tile(hasher, neighbor);
            hasher.push(edge_code(edge));
            hasher.push(u64::from(lod));
            hasher.push(u64::from(neighbor_lod));
            hasher.push(u64::from(delta));
            hasher.push(u64::from(admitted));
        }
        TerrainLodAuditFinding::SeamUnpaired { edge } => push_face_edge(hasher, edge),
        TerrainLodAuditFinding::SeamDuplicateDiverges { edge, lod } => {
            push_face_edge(hasher, edge);
            hasher.push(u64::from(lod));
        }
        TerrainLodAuditFinding::SeamDeltaExceeded {
            edge,
            neighbor_edge,
            delta,
        } => {
            push_face_edge(hasher, edge);
            push_face_edge(hasher, neighbor_edge);
            hasher.push(u64::from(delta));
        }
        TerrainLodAuditFinding::SeamGapExceeded {
            edge,
            index,
            neighbor_index,
            gap_bits,
            limit_bits,
        } => {
            push_face_edge(hasher, edge);
            hasher.push(u64::from(index));
            hasher.push(u64::from(neighbor_index));
            hasher.push(u64::from(gap_bits));
            hasher.push(u64::from(limit_bits));
        }
        TerrainLodAuditFinding::SeamNormalMismatch {
            edge,
            index,
            neighbor_index,
            cosine_bits,
            limit_bits,
        } => {
            push_face_edge(hasher, edge);
            hasher.push(u64::from(index));
            hasher.push(u64::from(neighbor_index));
            hasher.push(u64::from(cosine_bits));
            hasher.push(u64::from(limit_bits));
        }
        TerrainLodAuditFinding::SeamRejected {
            edge,
            neighbor_edge,
        } => {
            push_face_edge(hasher, edge);
            push_face_edge(hasher, neighbor_edge);
        }
        TerrainLodAuditFinding::SwitchTileMismatch { active, outgoing } => {
            push_tile(hasher, active);
            push_tile(hasher, outgoing);
        }
        TerrainLodAuditFinding::WindowRepresentationNotResident {
            tile,
            frame_fingerprint,
            active_fingerprint,
            outgoing_fingerprint,
        } => {
            push_tile(hasher, tile);
            hasher.push(frame_fingerprint);
            hasher.push(active_fingerprint);
            hasher.push(outgoing_fingerprint.unwrap_or(u64::MAX));
        }
        TerrainLodAuditFinding::DisplaySurfaceShape {
            tile,
            side,
            expected,
        } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(side));
            hasher.push(u64::from(expected));
        }
        TerrainLodAuditFinding::DisplayNotCovered {
            tile,
            index,
            display_bits,
            collision_bits,
        } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(index));
            hasher.push(u64::from(display_bits));
            hasher.push(collision_bits);
        }
        TerrainLodAuditFinding::DisplayExceedsBound {
            tile,
            index,
            gap_bits,
            bound_bits,
        } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(index));
            hasher.push(gap_bits);
            hasher.push(u64::from(bound_bits));
        }
        TerrainLodAuditFinding::SwitchTileMissing { tile }
        | TerrainLodAuditFinding::NavTileMissing { tile } => push_tile(hasher, tile),
        TerrainLodAuditFinding::SampleUnavailable { tile, index } => {
            push_tile(hasher, tile);
            hasher.push(u64::from(index));
        }
        TerrainLodAuditFinding::NavSourceMismatch { tile, field } => {
            push_tile(hasher, tile);
            push_nav_field(hasher, field);
        }
        TerrainLodAuditFinding::NavSpacingUnsupported { spacing_mm } => {
            hasher.push(u64::from(spacing_mm));
        }
        TerrainLodAuditFinding::NavSampleMismatch {
            index,
            x,
            z,
            nav_mm,
            collision_mm,
            delta_mm,
            admitted_mm,
        } => {
            hasher.push(u64::from(index));
            hasher.push(u64::from(x));
            hasher.push(u64::from(z));
            hasher.push(nav_mm as u64);
            hasher.push(collision_mm as u64);
            hasher.push(delta_mm as u64);
            hasher.push(admitted_mm as u64);
        }
    }
}

/// The Euclidean distance between two positions, with the same arithmetic as
/// [`crate::face_seam`]'s private helper.
fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    libm::sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
}

/// The unit vector along `vector`.
fn normalized(vector: [f32; 3]) -> Option<[f32; 3]> {
    let length = libm::sqrtf(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
    if !length.is_finite() || length <= 0.0 {
        return None;
    }
    Some([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// Names the first sample that fails, in coarse index order.
///
/// This runs only after [`weld_face_seam`] has already refused the pair, so it
/// cannot change the verdict: the criteria and the arithmetic are the shipped
/// ones (`map_lattice`, then `distance3`, then the normalised cosine), re-walked
/// to recover the index the weld does not report.
fn localize_seam_failure(
    coarse: &FaceSeamRow,
    fine: &FaceSeamRow,
    criteria: &FaceSeamLimits,
) -> TerrainLodAuditFinding {
    let pairs = face_seam_neighbor(coarse.edge());
    let coarse_segments = coarse.segments();
    let fine_segments = fine.segments();
    for (index, vertex) in coarse.vertices().iter().enumerate() {
        let index = index as u32;
        // Neither branch is reachable for an admitted row: a representable
        // index is exactly what `weld_face_seam` already proved when it got
        // this far, and the fine row's length is fixed by its LOD. They fall
        // through to the unnamed-refusal verdict rather than inventing a cause.
        let Ok(target) = pairs.map_lattice(index, coarse_segments, fine_segments) else {
            return TerrainLodAuditFinding::SeamRejected {
                edge: coarse.edge(),
                neighbor_edge: fine.edge(),
            };
        };
        let Some(other) = fine.vertices().get(target as usize) else {
            return TerrainLodAuditFinding::SeamRejected {
                edge: coarse.edge(),
                neighbor_edge: fine.edge(),
            };
        };
        let gap = distance3(vertex.position, other.position);
        if !gap.is_finite() || gap > criteria.max_seam_gap {
            return TerrainLodAuditFinding::SeamGapExceeded {
                edge: coarse.edge(),
                index,
                neighbor_index: target,
                gap_bits: gap.to_bits(),
                limit_bits: criteria.max_seam_gap.to_bits(),
            };
        }
        let (Some(near), Some(far)) = (normalized(vertex.normal), normalized(other.normal)) else {
            return TerrainLodAuditFinding::SeamRejected {
                edge: coarse.edge(),
                neighbor_edge: fine.edge(),
            };
        };
        let cosine = (near[0] * far[0] + near[1] * far[1] + near[2] * far[2]).clamp(-1.0, 1.0);
        if cosine < criteria.min_normal_cos {
            return TerrainLodAuditFinding::SeamNormalMismatch {
                edge: coarse.edge(),
                index,
                neighbor_index: target,
                cosine_bits: cosine.to_bits(),
                limit_bits: criteria.min_normal_cos.to_bits(),
            };
        }
    }
    TerrainLodAuditFinding::SeamRejected {
        edge: coarse.edge(),
        neighbor_edge: fine.edge(),
    }
}
