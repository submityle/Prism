//! Deterministic interactive picking on top of the scene spatial index.
//!
//! This module is a *consumer* of [`crate::spatial_index`]: it reuses the
//! caller-built [`SpatialIndex`] (and therefore the identical `BVH`, path table
//! and total order) and never walks or rebuilds the hierarchy itself. Three
//! selection verbs are exposed:
//!
//! - [`Picker::pick_ray`] — nearest instance along a ray, with the exact entry
//!   parameter, the entry point and the AABB face normal;
//! - [`Picker::pick_rect`] — every instance whose world AABB meets the
//!   conservative convex volume back-projected from a screen rectangle, each
//!   tagged [`RectCoverage::FullyInside`] or [`RectCoverage::Partial`];
//! - [`Picker::drag_candidates`] — snap candidates around the dragged point,
//!   ordered by the exact distance from that point to the instance box.
//!
//! # Filtering
//!
//! `prism_scene` instances carry no render layer or gameplay tag (the existing
//! `layers` module is the override-layer stack, not a mask). A [`PickFilter`]
//! therefore combines exactly the two marks this crate does own: a scene-path
//! prefix ([`SlotPath`], the nested-slot chain from the tree root) and a
//! caller-supplied bit mask stored per instance in [`InstanceMasks`]. All
//! non-empty clauses are intersected: a candidate must match every clause.
//!
//! # Determinism
//!
//! Every decision is integer or exact-rational: [`Plane3`] signs are evaluated
//! in `i128`, ray parameters stay [`RayParam`] ratios compared by
//! cross-multiplication, and distances are exact squared millimetres. Ties are
//! broken by the total order of [`InstanceRef`] (`path_index`, then local id,
//! then entity), never by traversal or insertion order; no hash container is
//! involved. Running one pick twice returns bitwise identical values.
//!
//! # Budgets
//!
//! [`PickLimits`] carries the candidate, result and work budgets. They are
//! **fail-closed**: a pick either returns a complete answer or an explicit
//! [`PickError`] — never a truncated set. A zero budget is legal and refuses
//! any pick that would need it. The work budget is the sum of the index
//! node/instance tests the pick consumed, the candidates it classified and one
//! unit for the reported hit.
//!
//! # Missing orientation
//!
//! Indexed bounds are world AABBs, so an instance has no orientation here. A
//! ray hit therefore reports the *AABB* face normal and the incident point in
//! world millimetres (plus [`PickHit::local_point`] relative to the box
//! minimum) instead of a transformed normal. A caller that owns a real
//! transform can map these into instance space itself.

use alloc::vec::Vec;

use crate::spatial_index::{
    Aabb3, IndexChange, IndexVersion, InstanceRef, QueryStats, Ray3, RayParam, SlotPath,
    SpatialIndex, SpatialIndexError, UpdateReport,
};

/// Largest number of half-spaces a [`PickFrustum`] may combine.
///
/// Four side planes describe the screen rectangle cone; two more are the usual
/// near and far caps.
pub const MAX_FRUSTUM_PLANES: usize = 6;

/// The closed half-space `normal · point + offset <= 0`.
///
/// The inequality is evaluated in `i128` with saturating arithmetic, so a plane
/// built from integer millimetre data never overflows for any `i64` input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane3 {
    normal: [i64; 3],
    offset: i64,
}

impl Plane3 {
    /// Builds a half-space from an integer normal and offset.
    ///
    /// Returns `None` for the zero normal, which describes no half-space.
    #[must_use]
    pub const fn new(normal: [i64; 3], offset: i64) -> Option<Self> {
        if normal[0] == 0 && normal[1] == 0 && normal[2] == 0 {
            return None;
        }
        Some(Self { normal, offset })
    }

    /// The half-space containing the eye and two directions.
    ///
    /// The plane passes through the origin with `normal = a × b`, so the
    /// interior half-space is `normal · point <= 0`: pass frustum corners in
    /// clockwise order as seen from *inside* the volume. Returns `None` when
    /// `a` and `b` are parallel or the cross product leaves `i64`.
    #[must_use]
    pub fn through_origin(a: [i64; 3], b: [i64; 3]) -> Option<Self> {
        let normal = cross(a, b)?;
        Self::new(normal, 0)
    }

    /// The outward normal of the half-space.
    #[must_use]
    pub const fn normal(&self) -> [i64; 3] {
        self.normal
    }

    /// The constant term of the half-space.
    #[must_use]
    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// The exact signed value of the half-space function at `point`.
    #[must_use]
    pub fn evaluate(&self, point: &[i64; 3]) -> i128 {
        let mut total = i128::from(self.offset);
        let mut axis = 0;
        while axis < 3 {
            total = total.saturating_add(
                i128::from(self.normal[axis]).saturating_mul(i128::from(point[axis])),
            );
            axis += 1;
        }
        total
    }

    /// Whether `point` lies in the closed half-space.
    #[must_use]
    pub fn is_inside(&self, point: &[i64; 3]) -> bool {
        self.evaluate(point) <= 0
    }

    /// The exact minimum of the half-space function over `bounds`.
    ///
    /// The minimum is attained at the box corner opposite the normal sign, so
    /// this is an exact integer extremum, not a sample.
    #[must_use]
    pub fn minimum_on_aabb(&self, bounds: &Aabb3) -> i128 {
        self.extreme_on_aabb(bounds, false)
    }

    /// The exact maximum of the half-space function over `bounds`.
    #[must_use]
    pub fn maximum_on_aabb(&self, bounds: &Aabb3) -> i128 {
        self.extreme_on_aabb(bounds, true)
    }

    fn extreme_on_aabb(&self, bounds: &Aabb3, maximum: bool) -> i128 {
        let min = bounds.min();
        let max = bounds.max();
        let mut total = i128::from(self.offset);
        let mut axis = 0;
        while axis < 3 {
            let normal = self.normal[axis];
            let use_max = if maximum { normal > 0 } else { normal < 0 };
            let coordinate = if use_max { max[axis] } else { min[axis] };
            total = total.saturating_add(i128::from(normal).saturating_mul(i128::from(coordinate)));
            axis += 1;
        }
        total
    }
}

/// The cross product of two integer vectors, or `None` when it leaves `i64`.
fn cross(a: [i64; 3], b: [i64; 3]) -> Option<[i64; 3]> {
    let x = i128::from(a[1]) * i128::from(b[2]) - i128::from(a[2]) * i128::from(b[1]);
    let y = i128::from(a[2]) * i128::from(b[0]) - i128::from(a[0]) * i128::from(b[2]);
    let z = i128::from(a[0]) * i128::from(b[1]) - i128::from(a[1]) * i128::from(b[0]);
    if x == 0 && y == 0 && z == 0 {
        return None;
    }
    Some([
        i64::try_from(x).ok()?,
        i64::try_from(y).ok()?,
        i64::try_from(z).ok()?,
    ])
}

/// A conservative convex selection volume: an intersection of half-spaces.
///
/// The volume is normally the back-projection of a screen rectangle: four side
/// planes through the eye plus optional near/far caps, six in total.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickFrustum {
    planes: Vec<Plane3>,
}

impl PickFrustum {
    /// Builds a frustum from four to [`MAX_FRUSTUM_PLANES`] half-spaces.
    ///
    /// Returns `None` outside that range, so a truncated or over-specified
    /// volume is refused instead of silently narrowed.
    #[must_use]
    pub fn from_planes(planes: impl IntoIterator<Item = Plane3>) -> Option<Self> {
        let planes: Vec<Plane3> = planes.into_iter().collect();
        if !(4..=MAX_FRUSTUM_PLANES).contains(&planes.len()) {
            return None;
        }
        Some(Self { planes })
    }

    /// Builds a frustum from the four side planes of a screen rectangle.
    #[must_use]
    pub fn from_sides(sides: [Plane3; 4]) -> Self {
        Self {
            planes: Vec::from(sides),
        }
    }

    /// Adds the near and far caps, or `None` when caps are already present.
    #[must_use]
    pub fn with_caps(mut self, caps: [Plane3; 2]) -> Option<Self> {
        if self.planes.len() + caps.len() > MAX_FRUSTUM_PLANES {
            return None;
        }
        self.planes.extend(caps);
        Some(self)
    }

    /// The half-spaces, in construction order.
    #[must_use]
    pub fn planes(&self) -> &[Plane3] {
        &self.planes
    }

    /// Number of half-spaces in the volume.
    #[must_use]
    pub fn plane_count(&self) -> usize {
        self.planes.len()
    }

    /// Whether `point` satisfies every half-space.
    #[must_use]
    pub fn contains_point(&self, point: &[i64; 3]) -> bool {
        self.planes.iter().all(|plane| plane.is_inside(point))
    }

    /// Whether `bounds` lies entirely inside the volume.
    ///
    /// Exact: the box maximum of every plane is checked, which is equivalent to
    /// checking all eight corners.
    #[must_use]
    pub fn contains_aabb(&self, bounds: &Aabb3) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.maximum_on_aabb(bounds) <= 0)
    }

    /// Whether `bounds` may meet the volume.
    ///
    /// This is the exact box-versus-half-space test applied to every plane: the
    /// box must have at least one point on the inside side of each plane. The
    /// conjunction of six such per-plane tests is a **superset** of the true
    /// box-versus-intersection test — a box that satisfies each plane in a
    /// different corner is reported although no single point satisfies all of
    /// them. Selection deliberately errs this way: a rectangle pick must never
    /// miss an instance whose box touches the volume, and the caller can refine
    /// with [`PickFrustum::contains_aabb`] or its own geometry.
    #[must_use]
    pub fn intersects_aabb(&self, bounds: &Aabb3) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.minimum_on_aabb(bounds) <= 0)
    }
}

/// One face of an instance's world AABB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PickFace {
    /// The `x = min` face, normal `(-1, 0, 0)`.
    MinX,
    /// The `x = max` face, normal `(1, 0, 0)`.
    MaxX,
    /// The `y = min` face, normal `(0, -1, 0)`.
    MinY,
    /// The `y = max` face, normal `(0, 1, 0)`.
    MaxY,
    /// The `z = min` face, normal `(0, 0, -1)`.
    MinZ,
    /// The `z = max` face, normal `(0, 0, 1)`.
    MaxZ,
}

impl PickFace {
    /// The axis this face is perpendicular to (`0 = x`, `1 = y`, `2 = z`).
    #[must_use]
    pub const fn axis(self) -> u8 {
        match self {
            Self::MinX | Self::MaxX => 0,
            Self::MinY | Self::MaxY => 1,
            Self::MinZ | Self::MaxZ => 2,
        }
    }

    /// The outward unit normal of this face.
    #[must_use]
    pub const fn normal(self) -> [i64; 3] {
        match self {
            Self::MinX => [-1, 0, 0],
            Self::MaxX => [1, 0, 0],
            Self::MinY => [0, -1, 0],
            Self::MaxY => [0, 1, 0],
            Self::MinZ => [0, 0, -1],
            Self::MaxZ => [0, 0, 1],
        }
    }

    /// Whether this is the `max` face of its axis.
    #[must_use]
    pub const fn is_max(self) -> bool {
        matches!(self, Self::MaxX | Self::MaxY | Self::MaxZ)
    }
}

const MIN_FACES: [PickFace; 3] = [PickFace::MinX, PickFace::MinY, PickFace::MinZ];
const MAX_FACES: [PickFace; 3] = [PickFace::MaxX, PickFace::MaxY, PickFace::MaxZ];

/// The nearest filtered ray hit.
///
/// `t` is the exact parameter returned by the index, so two hits are only equal
/// when their rational parameters are equal. `point` is that parameter rounded
/// half away from zero to whole millimetres and is reporting only; `face` is
/// decided from the *unrounded* rational point and is `None` when the ray
/// starts strictly inside the box (the entry parameter is then zero and there
/// is no entry face).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickHit {
    /// The hit instance.
    pub instance: InstanceRef,
    /// The exact ray parameter of the hit.
    pub t: RayParam,
    /// The entry point in world millimetres, rounded half away from zero.
    pub point: [i64; 3],
    /// The AABB face the ray entered through, `None` when it started inside.
    pub face: Option<PickFace>,
    /// The world bounds of the hit instance.
    pub bounds: Aabb3,
}

impl PickHit {
    /// The outward normal of the entry face, `None` when the ray started
    /// inside the box.
    #[must_use]
    pub fn normal(&self) -> Option<[i64; 3]> {
        self.face.map(PickFace::normal)
    }

    /// The entry point relative to the instance bounds minimum.
    ///
    /// This is the closest thing to instance-local millimetres the index can
    /// offer: instances carry no orientation, so the box minimum is the origin.
    #[must_use]
    pub fn local_point(&self) -> [i64; 3] {
        let min = self.bounds.min();
        [
            self.point[0].saturating_sub(min[0]),
            self.point[1].saturating_sub(min[1]),
            self.point[2].saturating_sub(min[2]),
        ]
    }
}

/// How a rectangle pick related to an instance box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RectCoverage {
    /// Every point of the box is inside the selection volume.
    FullyInside,
    /// The box meets the volume but is not entirely inside it.
    Partial,
}

/// One rectangle-pick result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RectHit {
    /// The selected instance.
    pub instance: InstanceRef,
    /// Whether the box is entirely inside or only partly.
    pub coverage: RectCoverage,
}

/// One drag-snap candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DragCandidate {
    /// The candidate instance.
    pub instance: InstanceRef,
    /// Exact squared distance in `mm^2` from the current drag point to the box.
    pub distance_squared: i128,
    /// Truncated square root of [`DragCandidate::distance_squared`], for
    /// reporting only; ordering always uses the exact square.
    pub distance_mm: i64,
    /// The closest point of the box to the current drag point, in millimetres.
    pub snap: [i64; 3],
}

/// The caller-supplied bit mask of every indexed instance.
///
/// Masks are kept in [`InstanceRef`] order so lookups are a binary search and
/// the table itself is insertion-order independent. An instance with no entry
/// has mask `0`, so a filter that requires any bit excludes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InstanceMasks {
    entries: Vec<(InstanceRef, u32)>,
}

impl InstanceMasks {
    /// An empty table: every instance has mask `0`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a table from `(instance, mask)` pairs.
    ///
    /// Duplicates keep the last pair supplied; the stable sort is what makes
    /// "last" well defined regardless of the input iteration order.
    #[must_use]
    pub fn from_pairs(pairs: impl IntoIterator<Item = (InstanceRef, u32)>) -> Self {
        let mut sorted: Vec<(InstanceRef, u32)> = pairs.into_iter().collect();
        sorted.sort_by_key(|entry| entry.0);
        let mut entries: Vec<(InstanceRef, u32)> = Vec::with_capacity(sorted.len());
        for entry in sorted {
            match entries.last_mut() {
                Some(last) if last.0 == entry.0 => *last = entry,
                _ => entries.push(entry),
            }
        }
        Self { entries }
    }

    /// Inserts or replaces one instance mask.
    pub fn insert(&mut self, instance: InstanceRef, mask: u32) {
        match self
            .entries
            .binary_search_by(|probe| probe.0.cmp(&instance))
        {
            Ok(index) => self.entries[index].1 = mask,
            Err(index) => self.entries.insert(index, (instance, mask)),
        }
    }

    /// The mask of `instance`; `0` when the table has no entry for it.
    #[must_use]
    pub fn mask_of(&self, instance: InstanceRef) -> u32 {
        match self
            .entries
            .binary_search_by(|probe| probe.0.cmp(&instance))
        {
            Ok(index) => self.entries[index].1,
            Err(_) => 0,
        }
    }

    /// Drops the mask of `instance`, returning the mask it carried.
    ///
    /// The incremental path uses this to forget instances the index removed, so
    /// a recycled [`InstanceRef`] cannot inherit a stale mask.
    pub fn remove(&mut self, instance: InstanceRef) -> Option<u32> {
        match self
            .entries
            .binary_search_by(|probe| probe.0.cmp(&instance))
        {
            Ok(index) => Some(self.entries.remove(index).1),
            Err(_) => None,
        }
    }

    /// Number of masked instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the table is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `(instance, mask)` pairs in [`InstanceRef`] order.
    pub fn iter(&self) -> impl Iterator<Item = (InstanceRef, u32)> + '_ {
        self.entries.iter().copied()
    }
}

/// An intersection of scene-path prefix and bit-mask clauses.
///
/// Every clause that was set must hold: the prefix must be a prefix of the
/// instance's [`SlotPath`], `required` bits must all be present, `any` (when
/// non-zero) must overlap, and no `forbidden` bit may be present. The default
/// filter has no clauses and matches every instance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PickFilter {
    prefix: Option<SlotPath>,
    required: u32,
    any: u32,
    forbidden: u32,
}

impl PickFilter {
    /// A filter with no clauses, matching every instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires the instance path to start with `prefix`.
    #[must_use]
    pub fn with_path_prefix(mut self, prefix: SlotPath) -> Self {
        self.prefix = Some(prefix);
        self
    }

    /// Requires every bit in `bits` to be set on the instance mask.
    #[must_use]
    pub fn with_all_bits(mut self, bits: u32) -> Self {
        self.required |= bits;
        self
    }

    /// Requires at least one bit of `bits` to be set, when `bits` is non-zero.
    #[must_use]
    pub fn with_any_bits(mut self, bits: u32) -> Self {
        self.any |= bits;
        self
    }

    /// Rejects instances carrying any bit of `bits`.
    #[must_use]
    pub fn without_bits(mut self, bits: u32) -> Self {
        self.forbidden |= bits;
        self
    }

    /// The required path prefix, if any.
    #[must_use]
    pub fn path_prefix(&self) -> Option<&SlotPath> {
        self.prefix.as_ref()
    }

    /// The bits every instance must carry.
    #[must_use]
    pub const fn required_bits(&self) -> u32 {
        self.required
    }

    /// The bits at least one of which must be carried.
    #[must_use]
    pub const fn any_bits(&self) -> u32 {
        self.any
    }

    /// The bits an instance must not carry.
    #[must_use]
    pub const fn forbidden_bits(&self) -> u32 {
        self.forbidden
    }

    /// Whether `instance` with scene `path` and `mask` passes every clause.
    #[must_use]
    pub fn matches(&self, path: &SlotPath, mask: u32) -> bool {
        if let Some(prefix) = &self.prefix
            && !path.as_slice().starts_with(prefix.as_slice())
        {
            return false;
        }
        if mask & self.required != self.required {
            return false;
        }
        if self.any != 0 && mask & self.any == 0 {
            return false;
        }
        mask & self.forbidden == 0
    }
}

/// The budgets one pick honours.
///
/// Zero is legal for each budget and fails closed: a pick that would need one
/// candidate, one result or one work unit is refused with the matching
/// [`PickError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickLimits {
    /// Maximum number of instances one pick may consider.
    pub max_candidates: usize,
    /// Maximum number of instances one pick may return.
    pub max_results: usize,
    /// Maximum work one pick may spend; see the module documentation.
    pub max_work: usize,
    /// Radius in millimetres the drag-snap query searches.
    ///
    /// This is a policy value, not a budget: it decides which instances are
    /// candidates at all.
    pub snap_radius_mm: i64,
}

impl Default for PickLimits {
    fn default() -> Self {
        Self {
            max_candidates: 4_096,
            max_results: 1_024,
            max_work: 1 << 20,
            snap_radius_mm: 500,
        }
    }
}

/// A fail-closed pick error; no partial answer is ever returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickError {
    /// The underlying index query failed (its own budget or input check).
    Index(SpatialIndexError),
    /// More instances entered the pick than [`PickLimits::max_candidates`].
    CandidateBudget {
        /// Configured limit.
        limit: usize,
        /// First candidate count that exceeded the limit.
        count: usize,
    },
    /// The pick would return more instances than [`PickLimits::max_results`].
    ResultBudget {
        /// Configured limit.
        limit: usize,
        /// First result count that exceeded the limit.
        count: usize,
    },
    /// The pick spent more work than [`PickLimits::max_work`].
    WorkBudget {
        /// Configured limit.
        limit: usize,
        /// Work spent by the refused pick.
        work: usize,
    },
}

impl From<SpatialIndexError> for PickError {
    fn from(error: SpatialIndexError) -> Self {
        Self::Index(error)
    }
}

/// A deterministic picking front end over one [`SpatialIndex`].
///
/// The picker borrows the index for the lifetime of the pick and reports into
/// its own buffers, so the index result buffer is never aliased.
pub struct Picker {
    index: SpatialIndex,
    masks: InstanceMasks,
    limits: PickLimits,
}

impl Picker {
    /// Wraps an index, its instance masks and the budgets to enforce.
    #[must_use]
    pub fn new(index: SpatialIndex, masks: InstanceMasks, limits: PickLimits) -> Self {
        Self {
            index,
            masks,
            limits,
        }
    }

    /// The wrapped index.
    #[must_use]
    pub fn index(&self) -> &SpatialIndex {
        &self.index
    }

    /// The wrapped index, for refresh calls between picks.
    ///
    /// Refreshing can change which entities own an instance, and masks are
    /// keyed by [`InstanceRef`]; a caller that refreshes must re-enter the
    /// affected masks.
    pub fn index_mut(&mut self) -> &mut SpatialIndex {
        &mut self.index
    }

    /// The version of the wrapped index.
    ///
    /// Pair it with [`Picker::pick_ray_at`] (or the other `_at` verbs) to have a
    /// pick refuse results computed against a different index state.
    #[must_use]
    pub fn version(&self) -> IndexVersion {
        self.index.version()
    }

    /// Applies an incremental batch to the wrapped index.
    ///
    /// This is the adapter that keeps incremental maintenance usable from
    /// picking: the index is updated in place (no rebuild), and the masks of the
    /// instances the batch removed are dropped so their [`InstanceRef`] values
    /// cannot linger. A failure leaves both the index and the mask table
    /// untouched, because the batch is validated before either is mutated.
    ///
    /// Masks of newly inserted instances stay absent, which reads as mask `0`
    /// exactly like any other instance the caller did not mask.
    ///
    /// # Errors
    ///
    /// Every error of [`SpatialIndex::apply_changes`], wrapped in
    /// [`PickError::Index`].
    pub fn apply_changes(&mut self, changes: &[IndexChange]) -> Result<UpdateReport, PickError> {
        let report = self.index.apply_changes(changes)?;
        for change in changes {
            if let IndexChange::Remove(instance) = change {
                self.masks.remove(*instance);
            }
        }
        Ok(report)
    }

    /// [`Picker::pick_ray`] against a named index version.
    ///
    /// # Errors
    ///
    /// [`SpatialIndexError::Stale`] (as [`PickError::Index`]) when the index
    /// moved past `version`, plus every error of [`Picker::pick_ray`].
    pub fn pick_ray_at(
        &mut self,
        version: IndexVersion,
        ray: &Ray3,
        filter: &PickFilter,
    ) -> Result<Option<PickHit>, PickError> {
        self.index.check_version(version)?;
        self.pick_ray(ray, filter)
    }

    /// [`Picker::pick_rect`] against a named index version.
    ///
    /// # Errors
    ///
    /// [`SpatialIndexError::Stale`] (as [`PickError::Index`]) when the index
    /// moved past `version`, plus every error of [`Picker::pick_rect`].
    pub fn pick_rect_at(
        &mut self,
        version: IndexVersion,
        frustum: &PickFrustum,
        bounds: &Aabb3,
        filter: &PickFilter,
    ) -> Result<Vec<RectHit>, PickError> {
        self.index.check_version(version)?;
        self.pick_rect(frustum, bounds, filter)
    }

    /// [`Picker::drag_candidates`] against a named index version.
    ///
    /// # Errors
    ///
    /// [`SpatialIndexError::Stale`] (as [`PickError::Index`]) when the index
    /// moved past `version`, plus every error of
    /// [`Picker::drag_candidates`].
    pub fn drag_candidates_at(
        &mut self,
        version: IndexVersion,
        anchor: InstanceRef,
        previous: [i64; 3],
        current: [i64; 3],
        filter: &PickFilter,
    ) -> Result<Vec<DragCandidate>, PickError> {
        self.index.check_version(version)?;
        self.drag_candidates(anchor, previous, current, filter)
    }

    /// The instance mask table.
    #[must_use]
    pub fn masks(&self) -> &InstanceMasks {
        &self.masks
    }

    /// The budgets this picker enforces.
    #[must_use]
    pub fn limits(&self) -> PickLimits {
        self.limits
    }

    /// Number of indexed instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the index holds no instance.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// The nearest instance along `ray` that `filter` accepts.
    ///
    /// Hits are ranked by the exact ray parameter; equal parameters are decided
    /// by the total order of [`InstanceRef`], so the answer is independent of
    /// traversal order. `Ok(None)` means no accepted instance was hit — the
    /// distinction from a budget error is deliberate.
    pub fn pick_ray(
        &mut self,
        ray: &Ray3,
        filter: &PickFilter,
    ) -> Result<Option<PickHit>, PickError> {
        let (hit, work) = {
            let Self {
                index,
                masks,
                limits: _,
            } = self;
            let masks = &*masks;
            let before = index.stats();
            let hit = index.raycast_where(ray, |instance, path| {
                filter.matches(path, masks.mask_of(instance))
            })?;
            (hit, index_work(before, index.stats()).saturating_add(1))
        };
        if work > self.limits.max_work {
            return Err(PickError::WorkBudget {
                limit: self.limits.max_work,
                work,
            });
        }
        let Some(hit) = hit else {
            return Ok(None);
        };
        let Some(bounds) = self.index.bounds_of(hit.instance) else {
            return Ok(None);
        };
        let denominator = hit.t.denominator();
        let scaled = scaled_point(ray, &hit.t);
        Ok(Some(PickHit {
            instance: hit.instance,
            t: hit.t,
            point: [
                round_scaled(scaled[0], denominator),
                round_scaled(scaled[1], denominator),
                round_scaled(scaled[2], denominator),
            ],
            face: entry_face(&bounds, &scaled, denominator),
            bounds,
        }))
    }

    /// Every instance whose box meets the selection volume, ascending.
    ///
    /// `bounds` must be a conservative world bound of the volume; it is the
    /// coarse pre-query handed to the index, so a too-small box would hide
    /// instances. Each hit is classified [`RectCoverage::FullyInside`] when the
    /// whole box is inside and [`RectCoverage::Partial`] otherwise; see
    /// [`PickFrustum::intersects_aabb`] for the conservative semantics.
    pub fn pick_rect(
        &mut self,
        frustum: &PickFrustum,
        bounds: &Aabb3,
        filter: &PickFilter,
    ) -> Result<Vec<RectHit>, PickError> {
        let (candidates, query_work) = {
            let Self {
                index,
                masks: _,
                limits: _,
            } = self;
            let before = index.stats();
            let candidates = {
                let matched = index.query_aabb(bounds)?;
                matched.to_vec()
            };
            (candidates, index_work(before, index.stats()))
        };
        if candidates.len() > self.limits.max_candidates {
            return Err(PickError::CandidateBudget {
                limit: self.limits.max_candidates,
                count: candidates.len(),
            });
        }
        let mut hits: Vec<RectHit> = Vec::new();
        for &instance in &candidates {
            let Some(path) = self.index.path_of(instance) else {
                continue;
            };
            if !filter.matches(path, self.masks.mask_of(instance)) {
                continue;
            }
            let Some(box_bounds) = self.index.bounds_of(instance) else {
                continue;
            };
            if !frustum.intersects_aabb(&box_bounds) {
                continue;
            }
            if hits.len() >= self.limits.max_results {
                return Err(PickError::ResultBudget {
                    limit: self.limits.max_results,
                    count: self.limits.max_results.saturating_add(1),
                });
            }
            let coverage = if frustum.contains_aabb(&box_bounds) {
                RectCoverage::FullyInside
            } else {
                RectCoverage::Partial
            };
            hits.push(RectHit { instance, coverage });
        }
        let work = query_work.saturating_add(candidates.len());
        if work > self.limits.max_work {
            return Err(PickError::WorkBudget {
                limit: self.limits.max_work,
                work,
            });
        }
        Ok(hits)
    }

    /// Snap candidates around the drag point, nearest first.
    ///
    /// Candidates are the instances whose box comes within
    /// [`PickLimits::snap_radius_mm`] of `current` (the index's exact sphere
    /// query), excluding `anchor` itself, rejected instances, and instances
    /// strictly behind the drag plane through `current` normal to
    /// `current - previous`. Ordering is by exact squared distance, and equal
    /// distances are decided by the total order of [`InstanceRef`].
    pub fn drag_candidates(
        &mut self,
        anchor: InstanceRef,
        previous: [i64; 3],
        current: [i64; 3],
        filter: &PickFilter,
    ) -> Result<Vec<DragCandidate>, PickError> {
        let direction = [
            i128::from(current[0]).saturating_sub(i128::from(previous[0])),
            i128::from(current[1]).saturating_sub(i128::from(previous[1])),
            i128::from(current[2]).saturating_sub(i128::from(previous[2])),
        ];
        let (candidates, query_work) = {
            let Self {
                index,
                masks: _,
                limits,
            } = self;
            let before = index.stats();
            let candidates = {
                let matched = index.query_sphere(current, limits.snap_radius_mm)?;
                matched.to_vec()
            };
            (candidates, index_work(before, index.stats()))
        };
        if candidates.len() > self.limits.max_candidates {
            return Err(PickError::CandidateBudget {
                limit: self.limits.max_candidates,
                count: candidates.len(),
            });
        }
        let mut out: Vec<DragCandidate> = Vec::new();
        for &instance in &candidates {
            if instance == anchor {
                continue;
            }
            let Some(path) = self.index.path_of(instance) else {
                continue;
            };
            if !filter.matches(path, self.masks.mask_of(instance)) {
                continue;
            }
            let Some(box_bounds) = self.index.bounds_of(instance) else {
                continue;
            };
            if dot_at_centre(&box_bounds, current, direction) < 0 {
                continue;
            }
            if out.len() >= self.limits.max_results {
                return Err(PickError::ResultBudget {
                    limit: self.limits.max_results,
                    count: self.limits.max_results.saturating_add(1),
                });
            }
            let distance_squared = box_bounds.squared_distance_to_point(&current);
            out.push(DragCandidate {
                instance,
                distance_squared,
                distance_mm: integer_sqrt(distance_squared),
                snap: closest_point(&box_bounds, &current),
            });
        }
        out.sort_unstable_by(|left, right| {
            left.distance_squared
                .cmp(&right.distance_squared)
                .then(left.instance.cmp(&right.instance))
        });
        let work = query_work.saturating_add(candidates.len());
        if work > self.limits.max_work {
            return Err(PickError::WorkBudget {
                limit: self.limits.max_work,
                work,
            });
        }
        Ok(out)
    }
}

/// `(centre - current) · direction`, clamped to the product range of `i128`.
fn dot_at_centre(bounds: &Aabb3, current: [i64; 3], direction: [i128; 3]) -> i128 {
    let centre = bounds.centre();
    let mut total = 0i128;
    let mut axis = 0;
    while axis < 3 {
        let offset = i128::from(centre[axis]).saturating_sub(i128::from(current[axis]));
        total = total.saturating_add(offset.saturating_mul(direction[axis]));
        axis += 1;
    }
    total
}

/// The nearest point of `bounds` to `point`, per axis clamped.
fn closest_point(bounds: &Aabb3, point: &[i64; 3]) -> [i64; 3] {
    let min = bounds.min();
    let max = bounds.max();
    [
        point[0].clamp(min[0], max[0]),
        point[1].clamp(min[1], max[1]),
        point[2].clamp(min[2], max[2]),
    ]
}

/// Truncated integer square root of a non-negative squared distance.
fn integer_sqrt(value: i128) -> i64 {
    let Ok(value) = u128::try_from(value) else {
        return 0;
    };
    let root = if value < 2 {
        value
    } else {
        let mut current = value;
        let mut next = current.div_ceil(2);
        while next < current {
            current = next;
            next = (current + value / current) / 2;
        }
        current
    };
    i64::try_from(root).unwrap_or(i64::MAX)
}

/// Work the index charged to one pick: node tests plus instance tests.
fn index_work(before: QueryStats, after: QueryStats) -> usize {
    let nodes = after.node_tests.saturating_sub(before.node_tests);
    let instances = after.instance_tests.saturating_sub(before.instance_tests);
    match usize::try_from(nodes.saturating_add(instances)) {
        Ok(work) => work,
        Err(_) => usize::MAX,
    }
}

/// `origin + t * direction` per axis, over the common denominator of `t`.
fn scaled_point(ray: &Ray3, t: &RayParam) -> [i128; 3] {
    let origin = ray.origin();
    let direction = ray.direction();
    let numerator = t.numerator();
    let denominator = t.denominator();
    [
        i128::from(origin[0])
            .saturating_mul(denominator)
            .saturating_add(numerator.saturating_mul(i128::from(direction[0]))),
        i128::from(origin[1])
            .saturating_mul(denominator)
            .saturating_add(numerator.saturating_mul(i128::from(direction[1]))),
        i128::from(origin[2])
            .saturating_mul(denominator)
            .saturating_add(numerator.saturating_mul(i128::from(direction[2]))),
    ]
}

/// Rounds `scaled / denominator` to whole units, half away from zero.
fn round_scaled(scaled: i128, denominator: i128) -> i64 {
    let Ok(denominator) = u128::try_from(denominator) else {
        return 0;
    };
    let magnitude = scaled.unsigned_abs();
    let rounded = magnitude.saturating_mul(2).saturating_add(denominator)
        / denominator.saturating_mul(2).max(1);
    let signed = i64::try_from(rounded).unwrap_or(i64::MAX);
    if scaled < 0 {
        signed.saturating_neg()
    } else {
        signed
    }
}

/// The AABB face the exact point `scaled / denominator` touches, if any.
///
/// The lowest axis wins and, within one axis, the `min` face wins, so an entry
/// exactly through an edge or corner still has one stable answer.
fn entry_face(bounds: &Aabb3, scaled: &[i128; 3], denominator: i128) -> Option<PickFace> {
    let min = bounds.min();
    let max = bounds.max();
    for (axis, &scaled_axis) in scaled.iter().enumerate() {
        let lower = i128::from(min[axis]).saturating_mul(denominator);
        let upper = i128::from(max[axis]).saturating_mul(denominator);
        if scaled_axis == lower {
            return Some(MIN_FACES[axis]);
        }
        if scaled_axis == upper {
            return Some(MAX_FACES[axis]);
        }
    }
    None
}
