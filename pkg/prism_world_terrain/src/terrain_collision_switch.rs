//! Representation switches crossed with LOD switches, without an unavailable gap.
//!
//! A region can change what it *is* (`Heightfield` to `DualContouring`) and what
//! it *costs* (`LOD i` to `LOD j`) at the same frame. This module owns the
//! collision side of that moment, and it is built on one observation:
//!
//! > The display side always draws exactly **one** of the two committed
//! > surfaces. So if the collision side answers with the **supremum** of the two,
//! > it is never below what is drawn - with no tolerance, no epsilon and no
//! > "probably".
//!
//! That is the whole switching contract. During an overlap the committed state
//! holds both surfaces ([`CollisionSwitchState`]) and
//! [`CollisionSwitchState::height_at`] returns `max(h_from, h_to)`;
//! [`CollisionSwitchState::settle`] collapses the overlap back to one surface.
//! The cost of the guarantee is one-sided and measurable: the collision surface
//! sits at most `|h_A - h_B|` above the drawn one, and `|h_A - h_B|` is
//! *measured at commit time* on the two representations' own vertex footprints
//! and refused if it exceeds [`CollisionSwitchLimits::max_switch_deviation`].
//!
//! ## Why the deviation is measured and not derived
//!
//! A heightfield is lattice interpolation and a dual-contoured mesh is an
//! isosurface extraction with one vertex per cell at a QEF minimum, which can
//! sit anywhere inside its cell. There is no closed form for `|h_HF - h_DC|` at
//! an arbitrary `xz`: it is bounded only by the cell extent times the local slope,
//! and the constants depend on the extractor, not on this crate. So the honest
//! contract is not a formula but a bound *enforced by admission*: after
//! [`CollisionSwitchState::switch`] returns `Ok`, the measured deviation is in
//! the receipt and is `<= limits.max_switch_deviation` **by construction**, and
//! no later query can exceed it because neither surface changes once committed.
//! A caller that needs a smaller number passes a smaller budget; a switch that
//! cannot meet it is refused and the previous representation stays installed.
//!
//! ## Why there is no unavailable window
//!
//! [`CollisionSwitchState::active`] is not an `Option`. Every validation happens
//! before the first mutation, and the commit itself is one infallible move, so
//! the state is queryable before the switch, during the switch and after it. A
//! refused switch returns an error and leaves every fingerprint bit unchanged.
//!
//! Queries during an overlap report what they did, never silently:
//! [`SwitchAnswer::Both`] when both surfaces covered the point (the supremum
//! case the guarantee is about), [`SwitchAnswer::Degraded`] when only one did
//! (the answer is that one surface, and the caller can count these), and
//! [`RegionCollisionError::Unavailable`] when neither did.

use crate::surface_query::SurfaceRay;
use crate::terrain_collision::{TerrainCollision, TerrainCollisionError};
use crate::terrain_collision_dc::DcCollisionLodRepresentation;
use crate::terrain_collision_lod::{fold, CollisionLodRepresentation, FNV_OFFSET};
use crate::terrain_representation_transition::RegionRepresentation;
use alloc::vec::Vec;
use core::fmt;

/// Version of the representation-switch collision contract.
pub const TERRAIN_COLLISION_SWITCH_VERSION: u32 = 1;

/// Tag of the switch in the fingerprint, so the two axes cannot alias.
const SWITCH_TAG: u64 = 0x73_77_69_74_63_68;

/// Which family a region's committed collision geometry came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionRepresentationKind {
    /// A heightfield lattice, interpolated exactly like the display patch.
    Heightfield,
    /// A dual-contoured triangle pool, adopted bit for bit from the display.
    DualContouring,
}

impl CollisionRepresentationKind {
    /// The kind of a region representation.
    #[must_use]
    pub const fn from_region_representation(representation: RegionRepresentation) -> Self {
        match representation {
            RegionRepresentation::Heightfield => Self::Heightfield,
            RegionRepresentation::DualContouring => Self::DualContouring,
        }
    }

    /// The region representation this kind corresponds to.
    #[must_use]
    pub const fn to_region_representation(self) -> RegionRepresentation {
        match self {
            Self::Heightfield => RegionRepresentation::Heightfield,
            Self::DualContouring => RegionRepresentation::DualContouring,
        }
    }

    /// A stable name, used by logs and reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Heightfield => "heightfield",
            Self::DualContouring => "dual-contouring",
        }
    }

    /// The tag used by the state fingerprint.
    const fn tag(self) -> u64 {
        match self {
            Self::Heightfield => 1,
            Self::DualContouring => 2,
        }
    }
}

/// One region's committed collision geometry, whatever family produced it.
///
/// The two families keep their own closed contracts and are only unified here,
/// at the switch, where both must answer the same three questions: what is the
/// surface height, what is the nearest hit, and what is the nearest point.
#[derive(Clone, Debug)]
pub enum RegionCollisionRepresentation {
    /// A heightfield lattice representation.
    Heightfield(CollisionLodRepresentation),
    /// A dual-contoured adopted pool.
    DualContouring(DcCollisionLodRepresentation),
}

impl RegionCollisionRepresentation {
    /// Which family this is.
    #[must_use]
    pub const fn kind(&self) -> CollisionRepresentationKind {
        match self {
            Self::Heightfield(_) => CollisionRepresentationKind::Heightfield,
            Self::DualContouring(_) => CollisionRepresentationKind::DualContouring,
        }
    }

    /// The tile this representation covers.
    #[must_use]
    pub const fn tile(&self) -> crate::tile::TileKey {
        match self {
            Self::Heightfield(representation) => representation.tile(),
            Self::DualContouring(representation) => representation.tile(),
        }
    }

    /// The region LOD, which is the tile level on both paths.
    #[must_use]
    pub const fn lod(&self) -> u32 {
        match self {
            Self::Heightfield(representation) => representation.tile().level() as u32,
            Self::DualContouring(representation) => representation.lod(),
        }
    }

    /// The representation fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        match self {
            Self::Heightfield(representation) => representation.fingerprint(),
            Self::DualContouring(representation) => representation.fingerprint(),
        }
    }

    /// The word the display side must reproduce for the collision geometry to be
    /// the drawn geometry.
    ///
    /// For a dual-contoured region this is the adopted pool's word; a heightfield
    /// region is rebuilt rather than adopted, so it reports its own fingerprint
    /// and its declared bound instead of claiming equality.
    #[must_use]
    pub const fn display_fingerprint(&self) -> u64 {
        match self {
            Self::Heightfield(representation) => representation.fingerprint(),
            Self::DualContouring(representation) => representation.pool_fingerprint(),
        }
    }

    /// Resident bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        match self {
            Self::Heightfield(representation) => representation.bytes(),
            Self::DualContouring(representation) => representation.bytes(),
        }
    }

    /// Work units the build spent.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        match self {
            Self::Heightfield(representation) => representation.stats().work_units,
            Self::DualContouring(representation) => representation.work_units(),
        }
    }

    /// Vertices in the collision pool.
    #[must_use]
    pub const fn vertices(&self) -> usize {
        match self {
            Self::Heightfield(representation) => representation.stats().vertices,
            Self::DualContouring(representation) => representation.stats().vertices,
        }
    }

    /// Triangles in the collision pool.
    #[must_use]
    pub const fn triangles(&self) -> usize {
        match self {
            Self::Heightfield(representation) => representation.stats().triangles,
            Self::DualContouring(representation) => representation.stats().triangles,
        }
    }

    /// The declared height error of this representation against its own display
    /// surface.
    #[must_use]
    pub fn height_error_bound(&self) -> f32 {
        match self {
            Self::Heightfield(representation) => representation.height_error_bound(),
            Self::DualContouring(representation) => representation.height_error_bound(),
        }
    }

    /// The surface height above `xz`, as a downward ray sees it.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Unavailable`] when no triangle covers `xz` and
    /// [`RegionCollisionError::Refused`] for a refused query.
    pub fn height_at(&self, xz: [f64; 2]) -> Result<f64, RegionCollisionError> {
        match self.height_above(xz)? {
            Some(height) => Ok(height),
            None => Err(RegionCollisionError::Unavailable),
        }
    }

    /// The surface height above `xz`, or `None` when nothing covers it.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Refused`] when the underlying query refused for a
    /// reason that is not "no surface here".
    pub fn height_above(&self, xz: [f64; 2]) -> Result<Option<f64>, RegionCollisionError> {
        let sample = match self {
            Self::Heightfield(representation) => representation.height_at(xz),
            Self::DualContouring(representation) => representation.height_at(xz),
        };
        match sample {
            Ok(sample) => Ok(Some(sample.height())),
            Err(TerrainCollisionError::OutsideSurface | TerrainCollisionError::OutsideLattice) => {
                Ok(None)
            }
            Err(_) => Err(RegionCollisionError::Refused { kind: self.kind() }),
        }
    }

    /// The nearest ray hit against this representation.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Refused`] when the underlying raycast refused.
    pub fn raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<SwitchRayHit>, RegionCollisionError> {
        let hit = match self {
            Self::Heightfield(representation) => representation.raycast(ray, t_max),
            Self::DualContouring(representation) => representation.raycast(ray, t_max),
        };
        match hit {
            Ok(Some(hit)) => Ok(Some(SwitchRayHit {
                kind: self.kind(),
                triangle: hit.triangle(),
                t: hit.t(),
                position: hit.position(),
            })),
            Ok(None) => Ok(None),
            Err(_) => Err(RegionCollisionError::Refused { kind: self.kind() }),
        }
    }

    /// The closest point of this representation to `point`.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Refused`] when the underlying query refused.
    pub fn closest_point(
        &self,
        point: [f64; 3],
    ) -> Result<RegionClosestPoint, RegionCollisionError> {
        let closest = match self {
            Self::Heightfield(representation) => representation
                .closest_point(point)
                .map(|closest| (closest.triangle(), closest.position(), closest.distance())),
            Self::DualContouring(representation) => representation
                .closest_point(point)
                .map(|closest| (closest.triangle(), closest.position(), closest.distance())),
        };
        match closest {
            Ok((triangle, position, distance)) => Ok(RegionClosestPoint {
                kind: self.kind(),
                triangle,
                position,
                distance,
            }),
            Err(_) => Err(RegionCollisionError::Refused { kind: self.kind() }),
        }
    }

    /// The committed collision geometry.
    fn collision(&self) -> &TerrainCollision {
        match self {
            Self::Heightfield(representation) => representation.collision(),
            Self::DualContouring(representation) => representation.collision(),
        }
    }

    /// The number of samples [`Self::push_footprint`] appends.
    ///
    /// One per collision vertex plus one per collision triangle, which is what
    /// the deviation pass pays for before deduplication.
    fn footprint_len(&self) -> usize {
        let collision = self.collision();
        collision.vertex_count() + collision.triangle_count()
    }

    /// Appends the `xz` footprint of this surface to `keys`.
    ///
    /// Every collision vertex contributes its own `xz`, and every collision
    /// triangle contributes the `xz` of its centroid. Vertices alone are not
    /// enough: a refined lattice shares its parent's nodes exactly, so a
    /// vertex-only sample set reports a deviation of zero for a
    /// `LOD i -> LOD i+1` switch even though the two surfaces differ between the
    /// shared nodes. The centroids are always strictly inside the surface, so
    /// they see the refinement.
    fn push_footprint(&self, keys: &mut Vec<[u64; 2]>) {
        let collision = self.collision();
        let positions = collision.positions();
        for position in positions {
            keys.push([
                f64::from(position[0]).to_bits(),
                f64::from(position[2]).to_bits(),
            ]);
        }
        for triangle in collision.indices() {
            if let Some(centroid) = triangle_centroid(positions, triangle) {
                keys.push([centroid[0].to_bits(), centroid[1].to_bits()]);
            }
        }
    }
}

/// One ray hit of the switch, named by the surface that produced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchRayHit {
    kind: CollisionRepresentationKind,
    triangle: u32,
    t: f64,
    position: [f64; 3],
}

impl SwitchRayHit {
    /// The representation the hit came from.
    #[must_use]
    pub const fn kind(&self) -> CollisionRepresentationKind {
        self.kind
    }

    /// The triangle of that representation.
    #[must_use]
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// The ray parameter of the hit.
    #[must_use]
    pub const fn t(&self) -> f64 {
        self.t
    }

    /// The hit point.
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }
}

/// One closest point of the switch, named by the surface that produced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionClosestPoint {
    kind: CollisionRepresentationKind,
    triangle: u32,
    position: [f64; 3],
    distance: f64,
}

impl RegionClosestPoint {
    /// The representation the point came from.
    #[must_use]
    pub const fn kind(&self) -> CollisionRepresentationKind {
        self.kind
    }

    /// The triangle of that representation.
    #[must_use]
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// The closest point.
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// The distance from the query point.
    #[must_use]
    pub const fn distance(&self) -> f64 {
        self.distance
    }
}

/// How a switch query was answered.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SwitchAnswer {
    /// No overlap was in progress; exactly one representation answered.
    Single,
    /// Both resident representations covered the point; the answer is their
    /// supremum, which is the case the switching guarantee is about.
    Both,
    /// An overlap was in progress but only one representation covered the point.
    /// The answer is that surface; count these, they are not the promised case.
    Degraded,
}

/// One answered height of the switch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchHeightSample {
    height: f64,
    answer: SwitchAnswer,
}

impl SwitchHeightSample {
    /// The answered surface height.
    #[must_use]
    pub const fn height(&self) -> f64 {
        self.height
    }

    /// How the answer was formed.
    #[must_use]
    pub const fn answer(&self) -> SwitchAnswer {
        self.answer
    }

    /// Whether the answer is the supremum of two covering surfaces.
    #[must_use]
    pub const fn is_supremum(&self) -> bool {
        matches!(self.answer, SwitchAnswer::Both)
    }
}

/// Budgets of the representation switch.
///
/// The switch is the only place where two representations are resident at once,
/// so the budgets bound the *union*, not each side. Every field is checked
/// before the first allocation of the deviation pass, and a refused switch
/// leaves the state's fingerprints untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionSwitchLimits {
    /// Largest admitted size of the incoming representation.
    pub max_active_bytes: usize,
    /// Largest admitted size of both representations together.
    pub max_resident_bytes: usize,
    /// Largest admitted build work of the incoming representation.
    pub max_active_work_units: usize,
    /// Largest admitted raw deviation sample count, before deduplication.
    ///
    /// The raw count is `vertices + triangles` of both representations, because
    /// the deviation pass samples every collision vertex and every collision
    /// triangle centroid. Deduplication can only shrink it, so this is an upper
    /// bound on what the pass actually costs.
    pub max_deviation_samples: usize,
    /// Largest admitted deviation work, `samples * (triangles_a + triangles_b)`.
    pub max_deviation_work: usize,
    /// Largest admitted measured `|h_from - h_to|`, in metres.
    pub max_switch_deviation: f32,
}

impl CollisionSwitchLimits {
    /// Builds a limit set.
    #[must_use]
    pub const fn new(
        max_active_bytes: usize,
        max_resident_bytes: usize,
        max_active_work_units: usize,
        max_deviation_samples: usize,
        max_deviation_work: usize,
        max_switch_deviation: f32,
    ) -> Self {
        Self {
            max_active_bytes,
            max_resident_bytes,
            max_active_work_units,
            max_deviation_samples,
            max_deviation_work,
            max_switch_deviation,
        }
    }

    /// Whether every bound is usable.
    ///
    /// A zero deviation budget is valid and means "only two surfaces that agree
    /// may overlap".
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.max_active_bytes > 0
            && self.max_resident_bytes > 0
            && self.max_active_work_units > 0
            && self.max_deviation_samples > 0
            && self.max_deviation_work > 0
            && self.max_switch_deviation.is_finite()
            && self.max_switch_deviation >= 0.0
    }
}

/// What one admitted switch measured and installed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionSwitchReceipt {
    /// Kind of the representation that was active before the switch.
    pub previous_kind: CollisionRepresentationKind,
    /// Kind of the representation installed by the switch.
    pub active_kind: CollisionRepresentationKind,
    /// LOD before the switch.
    pub previous_lod: u32,
    /// LOD after the switch.
    pub active_lod: u32,
    /// Fingerprint before the switch.
    pub previous_fingerprint: u64,
    /// Fingerprint after the switch.
    pub active_fingerprint: u64,
    /// Fingerprint of the representation this switch superseded as the overlap
    /// partner, if any.
    pub superseded_fingerprint: Option<u64>,
    /// Deduplicated sample count the deviation was measured on.
    pub samples: usize,
    /// Samples where only one of the two surfaces covered the point.
    pub uncovered: usize,
    /// The measured supremum of `|h_from - h_to|`.
    pub measured_deviation: f32,
    /// The budget the measurement was admitted against.
    pub declared_bound: f32,
    /// Bytes resident after the switch, both representations together.
    pub resident_bytes: usize,
    /// Deviation work spent, `samples * (triangles_a + triangles_b)`.
    pub deviation_work: usize,
}

impl CollisionSwitchReceipt {
    /// Whether the switch changed the representation family.
    #[must_use]
    pub const fn switched_representation(&self) -> bool {
        !matches!(
            (self.previous_kind, self.active_kind),
            (
                CollisionRepresentationKind::Heightfield,
                CollisionRepresentationKind::Heightfield
            ) | (
                CollisionRepresentationKind::DualContouring,
                CollisionRepresentationKind::DualContouring
            )
        )
    }

    /// Whether the switch changed the LOD.
    #[must_use]
    pub const fn switched_lod(&self) -> bool {
        self.previous_lod != self.active_lod
    }

    /// Whether one commit moved both axes.
    #[must_use]
    pub const fn switched_both(&self) -> bool {
        self.switched_representation() && self.switched_lod()
    }

    /// Whether every sample was covered by both surfaces.
    #[must_use]
    pub const fn fully_covered(&self) -> bool {
        self.uncovered == 0
    }

    /// The number of samples both sides covered.
    #[must_use]
    pub const fn covered(&self) -> usize {
        self.samples - self.uncovered
    }
}

/// The committed collision state of one region across a switch.
///
/// [`active`](Self::active) is never unwritten and
/// [`outgoing`](Self::outgoing) is the surface being superseded, so a query
/// always has at least one surface to ask. See the module documentation for the
/// supremum contract this buys.
#[derive(Clone, Debug)]
pub struct CollisionSwitchState {
    active: RegionCollisionRepresentation,
    outgoing: Option<RegionCollisionRepresentation>,
    deviation_bound: f32,
}

impl CollisionSwitchState {
    /// Commits `active` as the first representation, with no overlap.
    #[must_use]
    pub const fn new(active: RegionCollisionRepresentation) -> Self {
        Self {
            active,
            outgoing: None,
            deviation_bound: 0.0,
        }
    }

    /// The representation a query prefers and a settle keeps.
    #[must_use]
    pub const fn active(&self) -> &RegionCollisionRepresentation {
        &self.active
    }

    /// The representation being superseded, while an overlap is in progress.
    #[must_use]
    pub const fn outgoing(&self) -> Option<&RegionCollisionRepresentation> {
        self.outgoing.as_ref()
    }

    /// The active representation's fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.active.fingerprint()
    }

    /// A word over both resident representations and the applied bound, so a
    /// refused switch is detectable as "this word did not move".
    #[must_use]
    pub fn state_fingerprint(&self) -> u64 {
        let mut hash = fold(FNV_OFFSET, u64::from(TERRAIN_COLLISION_SWITCH_VERSION));
        hash = fold(hash, SWITCH_TAG);
        hash = fold(hash, self.active.kind().tag());
        hash = fold(hash, self.active.fingerprint());
        match &self.outgoing {
            Some(outgoing) => {
                hash = fold(hash, 1);
                hash = fold(hash, outgoing.kind().tag());
                hash = fold(hash, outgoing.fingerprint());
            }
            None => hash = fold(hash, 0),
        }
        fold(hash, u64::from(self.deviation_bound.to_bits()))
    }

    /// The measured deviation the active overlap was admitted with.
    ///
    /// `0.0` when no overlap is in progress.
    #[must_use]
    pub const fn deviation_bound(&self) -> f32 {
        self.deviation_bound
    }

    /// Whether two representations are resident.
    #[must_use]
    pub const fn is_overlapping(&self) -> bool {
        self.outgoing.is_some()
    }

    /// The surface height above `xz`.
    ///
    /// During an overlap the two covering surfaces are combined with `max`, so
    /// the answer is never below either of them and therefore never below the
    /// surface the display side draws.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Unavailable`] when no resident representation
    /// covers `xz`, and [`RegionCollisionError::Refused`] when a resident
    /// representation refused the query.
    pub fn height_at(&self, xz: [f64; 2]) -> Result<SwitchHeightSample, RegionCollisionError> {
        let from = self.active.height_above(xz)?;
        let to = match &self.outgoing {
            Some(outgoing) => outgoing.height_above(xz)?,
            None => None,
        };
        match (from, to) {
            (Some(from), Some(to)) => Ok(SwitchHeightSample {
                height: if from >= to { from } else { to },
                answer: SwitchAnswer::Both,
            }),
            (Some(height), None) => Ok(SwitchHeightSample {
                height,
                answer: if self.outgoing.is_some() {
                    SwitchAnswer::Degraded
                } else {
                    SwitchAnswer::Single
                },
            }),
            (None, Some(height)) => Ok(SwitchHeightSample {
                height,
                answer: SwitchAnswer::Degraded,
            }),
            (None, None) => Err(RegionCollisionError::Unavailable),
        }
    }

    /// The nearest ray hit of the resident surfaces.
    ///
    /// The nearer hit wins. For a downward ray that is the same ordering as the
    /// supremum height, so the two entry points cannot disagree.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Refused`] when a resident representation refused
    /// the ray.
    pub fn raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<SwitchRayHit>, RegionCollisionError> {
        let from = self.active.raycast(ray, t_max)?;
        let to = match &self.outgoing {
            Some(outgoing) => outgoing.raycast(ray, t_max)?,
            None => None,
        };
        Ok(match (from, to) {
            (Some(from), Some(to)) => Some(if to.t < from.t { to } else { from }),
            (Some(hit), None) | (None, Some(hit)) => Some(hit),
            (None, None) => None,
        })
    }

    /// The closer of the resident surfaces' closest points.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionError::Refused`] when a resident representation refused
    /// the point.
    pub fn closest_point(
        &self,
        point: [f64; 3],
    ) -> Result<RegionClosestPoint, RegionCollisionError> {
        let from = self.active.closest_point(point);
        let to = match &self.outgoing {
            Some(outgoing) => outgoing.closest_point(point),
            None => return from,
        };
        match (from, to) {
            (Ok(from), Ok(to)) => Ok(if to.distance < from.distance {
                to
            } else {
                from
            }),
            (Ok(near), Err(_)) | (Err(_), Ok(near)) => Ok(near),
            (Err(error), Err(_)) => Err(error),
        }
    }

    /// Switches to `next` in one commit, opening an overlap with the surface being
    /// superseded.
    ///
    /// The tile key is **free to change**: a LOD switch moves the tile, and a
    /// representation switch may move it too, so requiring a fixed tile would
    /// forbid exactly the combined switch this type exists for. What the two
    /// sides must share is a sample footprint, not a key.
    ///
    /// Validation order, all before the first mutation: limits, the incoming
    /// byte and work budgets, the resident byte budget, the sample budget, the
    /// deviation work budget, then the measurement itself and its budget. When
    /// every check passes the commit is one infallible move: `next` becomes
    /// active and the previous active becomes the outgoing overlap partner.
    ///
    /// # Errors
    ///
    /// [`RegionCollisionSwitchError`] for an invalid or exceeded budget, or a
    /// measured deviation above the declared one. The state is untouched.
    pub fn switch(
        &mut self,
        next: RegionCollisionRepresentation,
        limits: CollisionSwitchLimits,
    ) -> Result<CollisionSwitchReceipt, RegionCollisionSwitchError> {
        if !limits.is_valid() {
            return Err(RegionCollisionSwitchError::LimitsInvalid);
        }
        if next.bytes() > limits.max_active_bytes {
            return Err(RegionCollisionSwitchError::ActiveByteLimit {
                needed: next.bytes(),
                limit: limits.max_active_bytes,
            });
        }
        if next.work_units() > limits.max_active_work_units {
            return Err(RegionCollisionSwitchError::ActiveWorkLimit {
                needed: next.work_units(),
                limit: limits.max_active_work_units,
            });
        }
        let resident_bytes = self
            .active
            .bytes()
            .checked_add(next.bytes())
            .ok_or(RegionCollisionSwitchError::SizeOverflow)?;
        if resident_bytes > limits.max_resident_bytes {
            return Err(RegionCollisionSwitchError::ResidentByteLimit {
                needed: resident_bytes,
                limit: limits.max_resident_bytes,
            });
        }
        let raw_samples = self
            .active
            .footprint_len()
            .checked_add(next.footprint_len())
            .ok_or(RegionCollisionSwitchError::SizeOverflow)?;
        if raw_samples > limits.max_deviation_samples {
            return Err(RegionCollisionSwitchError::SampleLimit {
                needed: raw_samples,
                limit: limits.max_deviation_samples,
            });
        }
        let triangles = self
            .active
            .triangles()
            .checked_add(next.triangles())
            .ok_or(RegionCollisionSwitchError::SizeOverflow)?;
        // Only now, with every count cleared, is the first sample allocated.
        let mut keys: Vec<[u64; 2]> = Vec::new();
        keys.try_reserve_exact(raw_samples)
            .map_err(|_| RegionCollisionSwitchError::AllocationFailed)?;
        self.active.push_footprint(&mut keys);
        next.push_footprint(&mut keys);
        keys.sort_unstable();
        keys.dedup();
        let samples = keys.len();
        let deviation_work = samples
            .checked_mul(triangles)
            .ok_or(RegionCollisionSwitchError::SizeOverflow)?;
        if deviation_work > limits.max_deviation_work {
            return Err(RegionCollisionSwitchError::DeviationWorkLimit {
                needed: deviation_work,
                limit: limits.max_deviation_work,
            });
        }
        let mut measured = 0.0_f32;
        let mut uncovered = 0_usize;
        let mut covered = 0_usize;
        for key in &keys {
            let xz = [f64::from_bits(key[0]), f64::from_bits(key[1])];
            let from = self.active.height_above(xz)?;
            let to = next.height_above(xz)?;
            match (from, to) {
                (Some(from), Some(to)) => {
                    covered += 1;
                    let deviation = (from - to).abs();
                    if deviation > f64::from(measured) {
                        measured = deviation as f32;
                    }
                }
                (Some(_), None) | (None, Some(_)) => uncovered += 1,
                (None, None) => uncovered += 1,
            }
        }
        if covered == 0 {
            return Err(RegionCollisionSwitchError::NoCommonCoverage);
        }
        if !measured.is_finite() || measured > limits.max_switch_deviation {
            return Err(RegionCollisionSwitchError::DeviationLimit {
                measured,
                limit: limits.max_switch_deviation,
            });
        }
        let previous_kind = self.active.kind();
        let previous_lod = self.active.lod();
        let previous_fingerprint = self.active.fingerprint();
        // The side this switch supersedes is the one being replaced now, not the
        // one an earlier switch left behind.
        let superseded_fingerprint = Some(previous_fingerprint);
        let active_kind = next.kind();
        let active_lod = next.lod();
        let active_fingerprint = next.fingerprint();
        let receipt = CollisionSwitchReceipt {
            previous_kind,
            active_kind,
            previous_lod,
            active_lod,
            previous_fingerprint,
            active_fingerprint,
            superseded_fingerprint,
            samples,
            uncovered,
            measured_deviation: measured,
            declared_bound: limits.max_switch_deviation,
            resident_bytes,
            deviation_work,
        };
        // Single point of commitment: the new surface is installed first, so the
        // state is queryable at every intermediate program point; then the old
        // one becomes the overlap partner.
        let previous = core::mem::replace(&mut self.active, next);
        let superseded = self.outgoing.replace(previous);
        drop(superseded);
        self.deviation_bound = measured;
        Ok(receipt)
    }

    /// Collapses the overlap, keeping the active representation only.
    ///
    /// Returns the superseded surface so a caller can hand its buffers back to
    /// the allocator itself.
    pub fn settle(&mut self) -> Option<RegionCollisionRepresentation> {
        self.deviation_bound = 0.0;
        self.outgoing.take()
    }
}

/// Errors of the switch layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RegionCollisionSwitchError {
    /// A budget is zero, negative, or not finite.
    LimitsInvalid,
    /// The incoming representation exceeds
    /// [`CollisionSwitchLimits::max_active_bytes`].
    ActiveByteLimit {
        /// The size that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// The incoming representation exceeds
    /// [`CollisionSwitchLimits::max_active_work_units`].
    ActiveWorkLimit {
        /// The work that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// The two representations together exceed
    /// [`CollisionSwitchLimits::max_resident_bytes`].
    ResidentByteLimit {
        /// The size that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// The raw deviation sample set exceeds
    /// [`CollisionSwitchLimits::max_deviation_samples`].
    SampleLimit {
        /// The count that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// The deviation pass exceeds
    /// [`CollisionSwitchLimits::max_deviation_work`].
    DeviationWorkLimit {
        /// The work that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// The two surfaces share no footprint, so the deviation is undefined.
    NoCommonCoverage,
    /// The measured deviation exceeds
    /// [`CollisionSwitchLimits::max_switch_deviation`].
    DeviationLimit {
        /// The measured supremum.
        measured: f32,
        /// The admitted maximum.
        limit: f32,
    },
    /// A count or size overflowed `usize`.
    SizeOverflow,
    /// A buffer could not be reserved.
    AllocationFailed,
    /// A resident representation refused a deviation query.
    Query(RegionCollisionError),
}

impl fmt::Display for RegionCollisionSwitchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitsInvalid => write!(formatter, "a switch limit is invalid"),
            Self::ActiveByteLimit { needed, limit } => {
                write!(formatter, "{needed} bytes exceed the admitted {limit}")
            }
            Self::ActiveWorkLimit { needed, limit } => {
                write!(formatter, "{needed} work units exceed the admitted {limit}")
            }
            Self::ResidentByteLimit { needed, limit } => {
                write!(
                    formatter,
                    "{needed} resident bytes exceed the admitted {limit}"
                )
            }
            Self::SampleLimit { needed, limit } => {
                write!(formatter, "{needed} samples exceed the admitted {limit}")
            }
            Self::DeviationWorkLimit { needed, limit } => {
                write!(
                    formatter,
                    "{needed} deviation work exceeds the admitted {limit}"
                )
            }
            Self::NoCommonCoverage => {
                write!(formatter, "the two surfaces share no footprint")
            }
            Self::DeviationLimit { measured, limit } => {
                write!(
                    formatter,
                    "a deviation of {measured} exceeds the admitted {limit}"
                )
            }
            Self::SizeOverflow => write!(formatter, "a count overflowed usize"),
            Self::AllocationFailed => write!(formatter, "a buffer could not be reserved"),
            Self::Query(error) => write!(formatter, "deviation query error: {error}"),
        }
    }
}

impl From<RegionCollisionError> for RegionCollisionSwitchError {
    fn from(error: RegionCollisionError) -> Self {
        Self::Query(error)
    }
}

/// Errors of one switch query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionCollisionError {
    /// No resident representation covers the query point.
    Unavailable,
    /// A resident representation refused the query.
    Refused {
        /// The representation that refused.
        kind: CollisionRepresentationKind,
    },
}

impl fmt::Display for RegionCollisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => write!(formatter, "no resident representation covers the point"),
            Self::Refused { kind } => {
                write!(
                    formatter,
                    "the {} representation refused the query",
                    kind.label()
                )
            }
        }
    }
}

/// The `xz` centroid of one collision triangle.
///
/// Returns `None` when a corner index is out of range; the builders already
/// reject that, so this is a defensive branch rather than a reachable one.
fn triangle_centroid(positions: &[[f32; 3]], triangle: &[u32; 3]) -> Option<[f64; 2]> {
    let mut x = 0.0_f64;
    let mut z = 0.0_f64;
    for corner in triangle {
        let position = positions.get(*corner as usize)?;
        x += f64::from(position[0]);
        z += f64::from(position[2]);
    }
    Some([x / 3.0, z / 3.0])
}
