//! Rigid body pair narrow phase over an explicit shape description: sphere,
//! oriented box and oriented capsule.
//!
//! The box kernels live in this module (`box_box_contacts` and
//! `box_sphere_contacts`, both re-used unchanged by the generalised path); the
//! sphere-sphere and capsule kernels live in [`super::pair_shape`], whose
//! `endpoint_contacts` is the single dispatch table. A new shape therefore
//! cannot quietly take a private path that the batch wrapper never sees.
//!
//! Everything above the batch wrapper is a *pure geometry* kernel: it never
//! reads or writes a [`PhysicsWorld`]. Only the batch at the bottom touches
//! live body state, and it does so exactly like
//! [`super::SdfBoxContactBatch`] does for the box-vs-field path.
//!
//! # Box vs box
//!
//! The classifier is a full separating-axis test over the fifteen axes of two
//! oriented boxes: the three face axes of each box and the nine cross products
//! of their axis pairs. Sampling eight corners and testing containment is
//! *not* used anywhere: that approximation silently drops three of the four
//! points of a face-face rest, which is exactly the failure mode this kernel
//! has to avoid.
//!
//! For every axis `u` the separation is
//!
//! ```text
//! sep(u) = |d · u| - r_a(u) - r_b(u),   r(u) = Σ_k h_k |u · c_k|
//! ```
//!
//! with `d` the centre difference, `h_k` the half extents and `c_k` the box
//! axes. A strictly positive `sep` on any axis proves disjointness. The
//! candidate with the largest `sep` decides the contact kind: a face axis wins
//! by default, and an edge axis (a cross product) only wins when it is deeper
//! by more than `bias = 1e-3 * max_half_extent + tolerance`. That bias is what
//! keeps a resting face-face stack classified as face-face instead of flipping
//! to a meaningless edge pair whose normal is microradians off vertical.
//!
//! ## Face-face: reference face plus side-plane clipping
//!
//! 1. The face axis with the largest separation belongs to the reference box.
//!    `exit` is that box's outward face normal pointing *at* the incident box.
//! 2. The incident face is the incident box's face whose outward normal is most
//!    anti-parallel to `exit`.
//! 3. The incident quad is clipped by the four side planes of the reference
//!    face (Sutherland-Hodgman, keeping `(v - c_ref) · t <= h_t` for the two
//!    tangent axes `t` and both signs). A quad clipped by four planes has at
//!    most eight vertices.
//! 4. Each surviving vertex `v` carries `pen = h_ref - (v - c_ref) · exit`,
//!    keeping points with `pen >= -tolerance`, so a face-face rest keeps its
//!    whole support polygon and a corner-face rest keeps its single corner.
//!    The witness pair is `(v + pen * exit, v)` when the reference box is the
//!    first body and `(v, v + pen * exit)` when it is the second, which always
//!    satisfies `point_a = point_b + pen * normal`.
//! 5. The deepest four points are retained, then the survivors are sorted by
//!    their quantised tangential coordinates on the reference face, so the
//!    point order is canonical and reproducible across runs.
//!
//! ## Edge-edge
//!
//! The winning cross axis `u_i × u_j` is oriented from the first body to the
//! second. On each body the support edge parallel to the corresponding face
//! axis is picked (the other two coordinates take the sign of the axis dotted
//! with the normal), the closest points between the two segments are computed,
//! and the contact sits at their midpoint with
//! `point_a = mid + pen/2 * n`, `point_b = mid - pen/2 * n`, which again
//! satisfies the manifold contract exactly.
//!
//! ## Swap symmetry
//!
//! The kernel canonicalises a pair by a total order over `(centre, half
//! extents, basis columns)` before classifying, then mirrors normal and points
//! when the caller's order was the other way round. `(A, B)` and `(B, A)`
//! therefore produce *bitwise* mirrored output: the normal is negated bit for
//! bit and every penetration is identical, which is stronger than the "equal
//! within a declared bound" the contract requires.
//!
//! # Box vs sphere
//!
//! The sphere centre is rotated into the box frame, the closest box point is a
//! per-axis clamp, and the answer is closed form:
//!
//! - centre outside the box: `n = (l - clamp(l, ±h)) / gap`,
//!   `pen = r - gap`; one, two or three clamped coordinates classify the
//!   contact as face, edge or corner.
//! - centre inside (or exactly on) the box: `k = argmax_k (|l_k| - h_k)`,
//!   `pen = (h_k - |l_k|) + r`, and the contact point is the projection of the
//!   centre onto face `k`. The depth therefore never collapses to zero or NaN
//!   for a contained centre.
//!
//! # Fixed point and error bounds
//!
//! Positions, half extents and contact points are integers in micrometres
//! (`i64`), orientation columns are the existing Q16.16
//! [`SDF_ORIENTATION_ONE`] integers, and every SAT comparison is integer
//! arithmetic over `i128` intermediates. Half extents convert from millimetres
//! exactly (`mm * 1000`); a centre converts from metres with at most half a
//! micrometre of error per axis. Each rounded dot product contributes at most
//! `0.5 µm` and each support radius at most `1.5 µm`, so a separation is
//! accurate to roughly `4 µm`, comfortably inside the `100 µm` contact
//! tolerance. Square roots, clipping and segment closest points use bounded
//! `f64` and are re-quantised onto the micrometre grid; the conversion to
//! `f32` happens only when a manifold is emitted, at the [`ContactManifold`]
//! boundary.
//!
//! # Budgets
//!
//! Every limit is fail-closed and checked before any output is written:
//! construction rejects an over-full descriptor set, a point cap outside
//! `1..=4`, a worst case above the contact budget, a worst case above the
//! support-evaluation budget and a worst case above the work budget;
//! generation rejects an over-deep manifold before it reaches the caller's
//! buffer and re-checks the measured support-evaluation count.
//!
//! # Support functions and the generalized SAT
//!
//! Before a kernel runs, every pair goes through the support-function layer of
//! [`super::convex_support`]: the placed bodies are projected on the candidate
//! axes of [`super::convex_support::probe_contact`], and a positive minimum
//! interval gap proves the two solids disjoint for *any* convex pair — box,
//! sphere, capsule and any future shape that supplies a support function. The
//! probe is sound but not complete for curved bodies, so it only ever rejects;
//! it never fabricates a contact. Its cost is counted in support evaluations
//! and reserved at construction from the shape kinds alone, which is why the
//! budget cannot be exceeded by an unlucky pose.

use core::cmp::Ordering;
use core::fmt;

use glam::Vec3;

use prism_physics_core::{
    BodyHandle, ContactManifold, ContactPoint, PhysicsWorld, MAX_MANIFOLD_POINTS,
};

use super::pair_shape::SdfPairEndpoint;
use super::{
    SdfFixedBasis, SdfOrientedBox, SdfOrientedCapsule, SdfShapeError, SDF_MAX_HALF_EXTENT_MM,
    SDF_ORIENTATION_ONE,
};

/// Micrometres in one metre; the integer length unit of this module.
pub const SDF_PAIR_UM_PER_M: i64 = 1_000_000;

/// Contact tolerance in micrometres (`1e-4 m`).
///
/// Matches [`prism_physics_core`]'s cuboid tolerance and the `-1e-4 m`
/// penetration floor of [`super::SdfContactCache`].
pub const SDF_PAIR_TOLERANCE_UM: i64 = 100;

/// Maximum contact points one body pair may emit.
pub const SDF_PAIR_MAX_POINTS: usize = MAX_MANIFOLD_POINTS;

/// Work units one body pair consumes from the batch budget.
pub const SDF_PAIR_WORK_PER_PAIR: usize = 32;

/// Work units one emitted contact point consumes from the batch budget.
pub const SDF_PAIR_WORK_PER_POINT: usize = 1;

/// Largest allowed centre offset from the physics origin, in micrometres.
pub const SDF_PAIR_MAX_CENTER_UM: i64 = 1_000_000_000;

/// Fixed-point one for orientation columns.
const AXIS_ONE: i64 = SDF_ORIENTATION_ONE as i64;

/// Smallest `|cross|` worth normalising, as a real sine.
pub(crate) const MIN_CROSS_SINE: f64 = 1.0e-3;

/// Distance below which two centres or witnesses count as coincident, in
/// micrometres.
pub(crate) const COINCIDENT_UM: f64 = 1.0e-9;

/// Largest vertex count of a quad clipped by four side planes.
const MAX_POLYGON: usize = 8;

/// Contact classification produced by the pair kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPairContactKind {
    /// The deepest axis is a face axis of one box and the other box contributes
    /// a clipped face polygon; one to four points.
    FaceFace,
    /// The deepest axis is a cross product of two box edges; one point.
    EdgeEdge,
    /// Box vs sphere with the sphere centre outside the box and one clamped
    /// coordinate.
    SphereFace,
    /// Box vs sphere with the sphere centre outside the box and two clamped
    /// coordinates.
    SphereEdge,
    /// Box vs sphere with the sphere centre outside the box and three clamped
    /// coordinates.
    SphereCorner,
    /// Box vs sphere with the sphere centre inside, on, or on the boundary of
    /// the box.
    SphereInterior,
    /// Two spheres; one point. Coincident centres are the documented
    /// degenerate case and use the `+X` normal.
    SphereSphere,
    /// Capsule vs sphere against the side wall or a cap; one point.
    CapsuleSphere,
    /// Capsule vs box whose closest box feature is a face; one point, or two
    /// when the whole segment lies against the face.
    CapsuleFace,
    /// Capsule vs box whose closest box feature is an edge; one point.
    CapsuleEdge,
    /// Capsule vs box whose closest box feature is a corner; one point.
    CapsuleCorner,
    /// Capsule vs box whose segment enters the box; the deepest face of the
    /// box decides the normal, one point.
    CapsuleInterior,
    /// Capsule vs capsule; one point.
    CapsuleCapsule,
}

/// One contact point of a pair manifold, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPairPoint {
    /// Witness point on the first body.
    pub point_a_m: [f64; 3],
    /// Witness point on the second body.
    pub point_b_m: [f64; 3],
    /// Non-negative penetration depth.
    pub penetration_m: f64,
}

impl SdfPairPoint {
    /// Point at the origin with zero depth; fills unused slots.
    const EMPTY: Self = Self {
        point_a_m: [0.0; 3],
        point_b_m: [0.0; 3],
        penetration_m: 0.0,
    };
}

/// Contact manifold between two rigid bodies, in metres.
///
/// `normal` points from the first body to the second and every point satisfies
/// `point_a = point_b + penetration * normal` up to the micrometre
/// quantisation of the stored points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPairManifold {
    normal: [f64; 3],
    points: [SdfPairPoint; SDF_PAIR_MAX_POINTS],
    count: usize,
    kind: SdfPairContactKind,
}

impl SdfPairManifold {
    /// Unit normal pointing from the first body to the second.
    ///
    /// All zero for an empty manifold.
    #[must_use]
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Contact points in the canonical tangential order documented on the
    /// module; not sorted by depth.
    #[must_use]
    pub fn points(&self) -> &[SdfPairPoint] {
        &self.points[..self.count]
    }

    /// Number of stored contact points.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// True when the two shapes were proven disjoint, or only touch within the
    /// tolerance, and no contact was emitted.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Classification of the deepest axis.
    #[must_use]
    pub const fn kind(&self) -> SdfPairContactKind {
        self.kind
    }

    /// The same geometry seen from the other body.
    ///
    /// The normal is negated and the witness points are exchanged, so this is
    /// exactly what a caller-side swap of the two shapes must produce.
    #[must_use]
    pub fn reversed(&self) -> Self {
        if self.count == 0 {
            return *self;
        }
        let mut points = [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS];
        for (slot, point) in points.iter_mut().zip(self.points.iter()) {
            *slot = SdfPairPoint {
                point_a_m: point.point_b_m,
                point_b_m: point.point_a_m,
                penetration_m: point.penetration_m,
            };
        }
        Self {
            normal: [-self.normal[0], -self.normal[1], -self.normal[2]],
            points,
            count: self.count,
            kind: self.kind,
        }
    }

    /// Keeps the `limit` deepest points, preserving their canonical order.
    ///
    /// Used by the batch's per-pair point cap; `limit == 0` yields an empty
    /// manifold and a cap at or above [`Self::count`] is a no-op.
    #[must_use]
    pub fn truncated(&self, limit: usize) -> Self {
        if limit >= self.count {
            return *self;
        }
        if limit == 0 {
            return Self::empty(self.kind);
        }
        let mut order: [usize; SDF_PAIR_MAX_POINTS] = core::array::from_fn(|slot| slot);
        let points = &self.points;
        order[..self.count].sort_unstable_by(|left, right| {
            points[*right]
                .penetration_m
                .partial_cmp(&points[*left].penetration_m)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.cmp(right))
        });
        let mut chosen = [0usize; SDF_PAIR_MAX_POINTS];
        chosen[..limit].copy_from_slice(&order[..limit]);
        chosen[..limit].sort_unstable();
        let mut kept = [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS];
        for slot in 0..limit {
            kept[slot] = points[chosen[slot]];
        }
        Self {
            normal: self.normal,
            points: kept,
            count: limit,
            kind: self.kind,
        }
    }

    /// Empty manifold of the given classification.
    pub(crate) const fn empty(kind: SdfPairContactKind) -> Self {
        Self {
            normal: [0.0; 3],
            points: [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS],
            count: 0,
            kind,
        }
    }

    /// Manifold holding exactly one contact point.
    pub(crate) const fn single(
        normal: [f64; 3],
        point: SdfPairPoint,
        kind: SdfPairContactKind,
    ) -> Self {
        let mut points = [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS];
        points[0] = point;
        Self {
            normal,
            points,
            count: 1,
            kind,
        }
    }

    /// Manifold holding exactly two contact points, in the given order.
    pub(crate) const fn pair(
        normal: [f64; 3],
        first: SdfPairPoint,
        second: SdfPairPoint,
        kind: SdfPairContactKind,
    ) -> Self {
        let mut points = [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS];
        points[0] = first;
        points[1] = second;
        Self {
            normal,
            points,
            count: 2,
            kind,
        }
    }
}

/// Immutable shape description of one pair endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPairShape {
    /// Oriented box described by its half extents in the body frame.
    Box {
        /// Half extents on the three body axes, in millimetres.
        half_extents_mm: [u32; 3],
    },
    /// Sphere centred on the body origin.
    Sphere {
        /// Sphere radius in millimetres.
        radius_mm: u32,
    },
    /// Capsule swept around a segment on local `X`.
    ///
    /// Either length may be zero, and both have a documented limit meaning:
    /// `half_segment_mm == 0` is a ball, `radius_mm == 0` is the bare segment.
    /// Both zero is rejected by [`SdfOrientedCapsule::new`].
    Capsule {
        /// Half length of the segment along local `X`, in millimetres.
        half_segment_mm: u32,
        /// Sweep radius in millimetres.
        radius_mm: u32,
    },
}

impl SdfPairShape {
    /// Validates the shape against the SDF shape limits.
    fn validate(&self) -> Result<(), SdfPairContactError> {
        match *self {
            Self::Box { half_extents_mm } => {
                SdfOrientedBox::new(half_extents_mm, SdfFixedBasis::IDENTITY)?;
                Ok(())
            }
            Self::Sphere { radius_mm } => {
                if radius_mm == 0 || radius_mm > SDF_MAX_HALF_EXTENT_MM {
                    return Err(SdfPairContactError::InvalidSphereRadius {
                        radius_mm,
                        limit_mm: SDF_MAX_HALF_EXTENT_MM,
                    });
                }
                Ok(())
            }
            Self::Capsule {
                half_segment_mm,
                radius_mm,
            } => {
                SdfOrientedCapsule::new(half_segment_mm, radius_mm, SdfFixedBasis::IDENTITY)
                    .map_err(SdfShapeError::from)?;
                Ok(())
            }
        }
    }
}

/// A box placed in the world: shape, orientation and centre.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPairBox {
    half_extents_mm: [u32; 3],
    basis: SdfFixedBasis,
    center_um: [i64; 3],
}

impl SdfPairBox {
    /// Builds a placed box and validates its shape.
    ///
    /// # Errors
    ///
    /// Returns [`SdfPairContactError::Shape`] for a degenerate half extent or a
    /// non-orthonormal basis, and [`SdfPairContactError::NonFiniteCentre`] /
    /// [`SdfPairContactError::CentreOutOfRange`] for an unusable centre.
    pub fn new(
        half_extents_mm: [u32; 3],
        basis: SdfFixedBasis,
        center_m: [f64; 3],
    ) -> Result<Self, SdfPairContactError> {
        let shape = SdfOrientedBox::new(half_extents_mm, basis)?;
        Self::from_shape(&shape, center_m)
    }

    /// Builds a placed box from an already validated shape.
    ///
    /// # Errors
    ///
    /// Same centre validation as [`Self::new`].
    pub fn from_shape(
        shape: &SdfOrientedBox,
        center_m: [f64; 3],
    ) -> Result<Self, SdfPairContactError> {
        Ok(Self {
            half_extents_mm: shape.half_extents_mm(),
            basis: shape.basis(),
            center_um: quantise_centre(center_m)?,
        })
    }

    /// Half extents on the three body axes, in millimetres.
    #[must_use]
    pub const fn half_extents_mm(&self) -> [u32; 3] {
        self.half_extents_mm
    }

    /// Fixed-point orientation of the box.
    #[must_use]
    pub const fn basis(&self) -> SdfFixedBasis {
        self.basis
    }

    /// Centre in metres, re-read from the micrometre grid.
    #[must_use]
    pub fn center_m(&self) -> [f64; 3] {
        [
            self.center_um[0] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[1] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[2] as f64 / SDF_PAIR_UM_PER_M as f64,
        ]
    }

    /// Centre in integer micrometres from the physics origin.
    #[must_use]
    pub const fn center_um(&self) -> [i64; 3] {
        self.center_um
    }

    /// Half extents in integer micrometres.
    #[must_use]
    pub fn half_extents_um(&self) -> [i64; 3] {
        [
            i64::from(self.half_extents_mm[0]) * 1_000,
            i64::from(self.half_extents_mm[1]) * 1_000,
            i64::from(self.half_extents_mm[2]) * 1_000,
        ]
    }

    /// Orientation columns as Q16.16 integers.
    fn columns(&self) -> [[i64; 3]; 3] {
        let columns = self.basis.columns();
        let mut result = [[0i64; 3]; 3];
        for axis in 0..3 {
            for coordinate in 0..3 {
                result[axis][coordinate] = i64::from(columns[axis][coordinate]);
            }
        }
        result
    }

    /// Column `axis` as a unit vector in `f64`.
    pub(crate) fn axis_f64(&self, axis: usize) -> [f64; 3] {
        let column = self.basis.columns()[axis % 3];
        [
            f64::from(column[0]) / AXIS_ONE as f64,
            f64::from(column[1]) / AXIS_ONE as f64,
            f64::from(column[2]) / AXIS_ONE as f64,
        ]
    }

    /// Total order used to canonicalise a pair before classification.
    fn order_key(&self) -> ([i64; 3], [u32; 3], [[i64; 3]; 3]) {
        (self.center_um, self.half_extents_mm, self.columns())
    }
}

/// A sphere placed in the world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPairSphere {
    radius_mm: u32,
    center_um: [i64; 3],
}

impl SdfPairSphere {
    /// Builds a placed sphere.
    ///
    /// # Errors
    ///
    /// Returns [`SdfPairContactError::InvalidSphereRadius`] outside
    /// `1..=SDF_MAX_HALF_EXTENT_MM`, plus the centre errors documented on
    /// [`SdfPairContactError::NonFiniteCentre`].
    pub fn new(radius_mm: u32, center_m: [f64; 3]) -> Result<Self, SdfPairContactError> {
        SdfPairShape::Sphere { radius_mm }.validate()?;
        Ok(Self {
            radius_mm,
            center_um: quantise_centre(center_m)?,
        })
    }

    /// Sphere radius in millimetres.
    #[must_use]
    pub const fn radius_mm(&self) -> u32 {
        self.radius_mm
    }

    /// Centre in metres, re-read from the micrometre grid.
    #[must_use]
    pub fn center_m(&self) -> [f64; 3] {
        [
            self.center_um[0] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[1] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[2] as f64 / SDF_PAIR_UM_PER_M as f64,
        ]
    }

    /// Centre in integer micrometres from the physics origin.
    #[must_use]
    pub const fn center_um(&self) -> [i64; 3] {
        self.center_um
    }

    /// Radius in integer micrometres.
    #[must_use]
    pub const fn radius_um(&self) -> i64 {
        self.radius_mm as i64 * 1_000
    }
}

/// A capsule placed in the world: shape, orientation and centre.
///
/// The centre is the midpoint of the segment, so the two cap centres are
/// `center ± half_segment * axis` and the solid is their Minkowski sum with the
/// ball of `radius_mm`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPairCapsule {
    half_segment_mm: u32,
    radius_mm: u32,
    basis: SdfFixedBasis,
    center_um: [i64; 3],
}

impl SdfPairCapsule {
    /// Builds a placed capsule and validates its shape.
    ///
    /// # Errors
    ///
    /// Returns [`SdfPairContactError::Shape`] for both lengths zero, an
    /// oversized half segment or radius, or a non-orthonormal basis, and
    /// [`SdfPairContactError::NonFiniteCentre`] /
    /// [`SdfPairContactError::CentreOutOfRange`] for an unusable centre.
    pub fn new(
        half_segment_mm: u32,
        radius_mm: u32,
        basis: SdfFixedBasis,
        center_m: [f64; 3],
    ) -> Result<Self, SdfPairContactError> {
        SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        }
        .validate()?;
        Ok(Self {
            half_segment_mm,
            radius_mm,
            basis,
            center_um: quantise_centre(center_m)?,
        })
    }

    /// Builds a placed capsule from an authored shape and a live centre.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn from_shape(
        shape: &SdfOrientedCapsule,
        center_m: [f64; 3],
    ) -> Result<Self, SdfPairContactError> {
        Self::new(
            shape.half_segment_mm(),
            shape.radius_mm(),
            shape.basis(),
            center_m,
        )
    }

    /// Half length of the segment along local `X`, in millimetres.
    #[must_use]
    pub const fn half_segment_mm(&self) -> u32 {
        self.half_segment_mm
    }

    /// Sweep radius, in millimetres.
    #[must_use]
    pub const fn radius_mm(&self) -> u32 {
        self.radius_mm
    }

    /// Orientation columns as the shared `Q16.16` basis.
    #[must_use]
    pub const fn basis(&self) -> SdfFixedBasis {
        self.basis
    }

    /// Half length of the segment in integer micrometres.
    #[must_use]
    pub const fn half_segment_um(&self) -> i64 {
        self.half_segment_mm as i64 * 1_000
    }

    /// Sweep radius in integer micrometres.
    #[must_use]
    pub const fn radius_um(&self) -> i64 {
        self.radius_mm as i64 * 1_000
    }

    /// Whether the authoring values collapsed the capsule onto its point: a
    /// zero half segment and a zero radius is a single point, which the
    /// constructor rejects, so this is `false` for every admitted capsule.
    #[must_use]
    pub const fn is_point(&self) -> bool {
        self.half_segment_mm == 0 && self.radius_mm == 0
    }

    /// Whether a zero half segment turned the capsule into a sphere of
    /// `radius_mm`.
    #[must_use]
    pub const fn degenerates_to_sphere(&self) -> bool {
        self.half_segment_mm == 0 && self.radius_mm > 0
    }

    /// Whether a zero radius turned the capsule into the segment between its
    /// two endpoints.
    #[must_use]
    pub const fn degenerates_to_segment(&self) -> bool {
        self.half_segment_mm > 0 && self.radius_mm == 0
    }

    /// Centre in metres, re-read from the micrometre grid.
    #[must_use]
    pub fn center_m(&self) -> [f64; 3] {
        [
            self.center_um[0] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[1] as f64 / SDF_PAIR_UM_PER_M as f64,
            self.center_um[2] as f64 / SDF_PAIR_UM_PER_M as f64,
        ]
    }

    /// Centre in integer micrometres from the physics origin.
    #[must_use]
    pub const fn center_um(&self) -> [i64; 3] {
        self.center_um
    }

    /// Unit direction of the segment in the world, as `f64`.
    #[must_use]
    pub fn axis_f64(&self) -> [f64; 3] {
        self.basis.rotate([1.0, 0.0, 0.0])
    }

    /// Unit direction perpendicular to the segment in the world, as `f64`.
    ///
    /// Used as the documented fallback normal when a contact is degenerate.
    #[must_use]
    pub fn radial_f64(&self) -> [f64; 3] {
        self.basis.rotate([0.0, 1.0, 0.0])
    }
}

/// Failure of the pair narrow phase or of its batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPairContactError {
    /// A box shape or basis is invalid.
    Shape(SdfShapeError),
    /// A centre component was not finite.
    NonFiniteCentre {
        /// Offending axis.
        axis: u8,
    },
    /// A centre component left the supported coordinate range.
    CentreOutOfRange {
        /// Offending axis.
        axis: u8,
    },
    /// A sphere radius was zero or too large.
    InvalidSphereRadius {
        /// Offending radius, in millimetres.
        radius_mm: u32,
        /// Largest accepted radius, in millimetres.
        limit_mm: u32,
    },
    /// A descriptor names the sentinel handle.
    InvalidEndpoint,
    /// Both endpoints of a descriptor are the same body.
    DegeneratePair(BodyHandle),
    /// The same body pair appears twice.
    DuplicatePair(BodyHandle),
    /// A descriptor names the SDF world body.
    PairIsWorldBody(BodyHandle),
    /// The SDF world body handle is the sentinel.
    InvalidWorldBody,
    /// The descriptor count exceeds its configured maximum.
    PairLimitExceeded {
        /// Configured pairs.
        required: usize,
        /// Maximum accepted pairs.
        limit: usize,
    },
    /// `max_points_per_pair` is not in `1..=4`.
    InvalidPointLimit {
        /// Offending value.
        value: usize,
    },
    /// The worst-case point count exceeds the configured contact budget.
    ContactLimitExceeded {
        /// Points implied by the descriptor set.
        required: usize,
        /// Maximum accepted points.
        limit: usize,
    },
    /// The worst-case work figure exceeds the configured budget.
    WorkLimitExceeded {
        /// Work units implied by the descriptor set.
        required: usize,
        /// Maximum accepted work units.
        limit: usize,
    },
    /// The worst-case support-evaluation count exceeds the configured budget.
    SupportLimitExceeded {
        /// Support evaluations implied by the descriptor set.
        required: usize,
        /// Maximum accepted support evaluations.
        limit: usize,
    },
    /// Checked arithmetic overflowed.
    ArithmeticOverflow,
    /// A bounded allocation failed.
    AllocationFailed,
    /// A pair endpoint is missing from the world.
    UnknownBody(BodyHandle),
    /// A pair endpoint position or orientation is not finite.
    NonFiniteBodyState(BodyHandle),
    /// A manifold exceeded the per-pair point cap.
    PointLimitExceeded {
        /// Points produced for one pair.
        required: usize,
        /// Maximum accepted points.
        limit: usize,
    },
    /// A manifold component was not finite.
    NonFiniteContact(BodyHandle),
}

impl fmt::Display for SdfPairContactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SDF pair contact error: {self:?}")
    }
}

impl std::error::Error for SdfPairContactError {}

impl From<SdfShapeError> for SdfPairContactError {
    fn from(error: SdfShapeError) -> Self {
        Self::Shape(error)
    }
}

/// Maps a world centre in metres onto the micrometre grid.
fn quantise_centre(center_m: [f64; 3]) -> Result<[i64; 3], SdfPairContactError> {
    let mut center_um = [0i64; 3];
    for axis in 0..3 {
        let value = center_m[axis];
        if !value.is_finite() {
            return Err(SdfPairContactError::NonFiniteCentre { axis: axis as u8 });
        }
        let scaled = value * SDF_PAIR_UM_PER_M as f64;
        if scaled.abs() > SDF_PAIR_MAX_CENTER_UM as f64 {
            return Err(SdfPairContactError::CentreOutOfRange { axis: axis as u8 });
        }
        center_um[axis] = scaled.round() as i64;
    }
    Ok(center_um)
}

/// Rounds a scalar onto the micrometre grid, saturating at the coordinate
/// limit so an arithmetic accident can never teleport a point to the origin.
pub(crate) fn quantise_um(value_um: f64) -> f64 {
    if !value_um.is_finite() {
        return 0.0;
    }
    let limit = SDF_PAIR_MAX_CENTER_UM as f64;
    value_um.round().clamp(-limit, limit)
}

/// Dot product of a micrometre offset and a Q16.16 unit axis, in micrometres.
fn dot_offset_um(offset_um: [i64; 3], axis: [i64; 3]) -> i64 {
    let mut sum = 0i128;
    for index in 0..3 {
        sum += i128::from(offset_um[index]) * i128::from(axis[index]);
    }
    (sum / i128::from(AXIS_ONE)) as i64
}

/// Dot product of two Q16.16 unit vectors, as a Q16.16 cosine.
fn dot_unit_q16(first: [i64; 3], second: [i64; 3]) -> i64 {
    let mut sum = 0i128;
    for index in 0..3 {
        sum += i128::from(first[index]) * i128::from(second[index]);
    }
    (sum / i128::from(AXIS_ONE)) as i64
}

/// Support radius of a box along a unit axis, in micrometres.
fn support_um(half_um: [i64; 3], columns: [[i64; 3]; 3], axis: [i64; 3]) -> i64 {
    let mut sum = 0i128;
    for index in 0..3 {
        let cosine = dot_unit_q16(axis, columns[index]);
        sum += i128::from(half_um[index]) * i128::from(cosine.abs());
    }
    (sum / i128::from(AXIS_ONE)) as i64
}

/// Normalises the cross product of two Q16.16 unit axes.
///
/// Returns `None` when the axes are parallel to within [`MIN_CROSS_SINE`],
/// because the cross axis is then numerically meaningless.
fn cross_axis_q16(first: [i64; 3], second: [i64; 3]) -> Option<[i64; 3]> {
    let cross = [
        i128::from(first[1]) * i128::from(second[2]) - i128::from(first[2]) * i128::from(second[1]),
        i128::from(first[2]) * i128::from(second[0]) - i128::from(first[0]) * i128::from(second[2]),
        i128::from(first[0]) * i128::from(second[1]) - i128::from(first[1]) * i128::from(second[0]),
    ];
    let squares = cross.iter().fold(0.0f64, |accumulator, value| {
        let value = *value as f64;
        accumulator + value * value
    });
    let length = squares.sqrt();
    let unit = AXIS_ONE as f64;
    if !length.is_finite() || length <= MIN_CROSS_SINE * unit * unit {
        return None;
    }
    let mut axis = [0i64; 3];
    for index in 0..3 {
        axis[index] = ((cross[index] as f64 / length) * unit).round() as i64;
    }
    Some(axis)
}

/// The SAT candidate that produced the deepest separation.
#[derive(Clone, Copy, Debug)]
enum SatKind {
    FaceA(usize),
    FaceB(usize),
    Edge(usize, usize),
}

/// Result of a full separating-axis classification.
#[derive(Clone, Copy, Debug)]
struct SatWitness {
    kind: SatKind,
    separation_um: i64,
    axis_q16: [i64; 3],
}

/// Signed separation along one axis.
fn separation_um(
    delta: [i64; 3],
    axis: [i64; 3],
    half_lo: [i64; 3],
    columns_lo: [[i64; 3]; 3],
    half_hi: [i64; 3],
    columns_hi: [[i64; 3]; 3],
) -> i64 {
    let projected = dot_offset_um(delta, axis).abs();
    let reach_lo = support_um(half_lo, columns_lo, axis);
    let reach_hi = support_um(half_hi, columns_hi, axis);
    let separation = i128::from(projected) - i128::from(reach_lo) - i128::from(reach_hi);
    separation as i64
}

/// Runs the fifteen-axis SAT and returns the deepest non-separating witness.
///
/// `None` means a separating axis was found and the boxes are disjoint.
fn classify(lo: &SdfPairBox, hi: &SdfPairBox) -> Option<SatWitness> {
    let half_lo = lo.half_extents_um();
    let half_hi = hi.half_extents_um();
    let columns_lo = lo.columns();
    let columns_hi = hi.columns();
    let delta = [
        hi.center_um()[0] - lo.center_um()[0],
        hi.center_um()[1] - lo.center_um()[1],
        hi.center_um()[2] - lo.center_um()[2],
    ];

    let mut best_face: Option<SatWitness> = None;
    let mut best_edge: Option<SatWitness> = None;

    for axis in 0..3 {
        let separation = separation_um(
            delta,
            columns_lo[axis],
            half_lo,
            columns_lo,
            half_hi,
            columns_hi,
        );
        if separation > SDF_PAIR_TOLERANCE_UM {
            return None;
        }
        let witness = SatWitness {
            kind: SatKind::FaceA(axis),
            separation_um: separation,
            axis_q16: columns_lo[axis],
        };
        if best_face.is_none_or(|best| separation > best.separation_um) {
            best_face = Some(witness);
        }
    }

    for axis in 0..3 {
        let separation = separation_um(
            delta,
            columns_hi[axis],
            half_lo,
            columns_lo,
            half_hi,
            columns_hi,
        );
        if separation > SDF_PAIR_TOLERANCE_UM {
            return None;
        }
        let witness = SatWitness {
            kind: SatKind::FaceB(axis),
            separation_um: separation,
            axis_q16: columns_hi[axis],
        };
        if best_face.is_none_or(|best| separation > best.separation_um) {
            best_face = Some(witness);
        }
    }

    for axis_lo in 0..3 {
        for axis_hi in 0..3 {
            let Some(axis_q16) = cross_axis_q16(columns_lo[axis_lo], columns_hi[axis_hi]) else {
                continue;
            };
            let separation =
                separation_um(delta, axis_q16, half_lo, columns_lo, half_hi, columns_hi);
            if separation > SDF_PAIR_TOLERANCE_UM {
                return None;
            }
            let witness = SatWitness {
                kind: SatKind::Edge(axis_lo, axis_hi),
                separation_um: separation,
                axis_q16,
            };
            if best_edge.is_none_or(|best| separation > best.separation_um) {
                best_edge = Some(witness);
            }
        }
    }

    let face = best_face?;
    let max_half_um = half_lo
        .iter()
        .chain(half_hi.iter())
        .copied()
        .max()
        .unwrap_or(0);
    let bias = max_half_um / 1_000 + SDF_PAIR_TOLERANCE_UM;
    match best_edge {
        Some(edge) if edge.separation_um > face.separation_um + bias => Some(edge),
        _ => Some(face),
    }
}

/// Corners of one box face in the box frame, in the canonical winding
/// `[(-,-), (-,+), (+,+), (+,-)]` over the two non-face axes.
fn face_corners_um(box_shape: &SdfPairBox, axis: usize, sign: i64) -> [[f64; 3]; 4] {
    let half = box_shape.half_extents_um();
    let columns = box_shape.columns();
    let first = (axis + 1) % 3;
    let second = (axis + 2) % 3;
    let signs = [-1i64, -1, 1, 1];
    let others = [-1i64, 1, 1, -1];
    let mut corners = [[0.0f64; 3]; 4];
    for corner in 0..4 {
        let mut point = [0.0f64; 3];
        for coordinate in 0..3 {
            let mut offset =
                i128::from(sign) * i128::from(half[axis]) * i128::from(columns[axis][coordinate]);
            offset += i128::from(signs[corner])
                * i128::from(half[first])
                * i128::from(columns[first][coordinate]);
            offset += i128::from(others[corner])
                * i128::from(half[second])
                * i128::from(columns[second][coordinate]);
            point[coordinate] = (offset / i128::from(AXIS_ONE)) as f64;
        }
        corners[corner] = point;
    }
    corners
}

/// Dot product of two `f64` vectors.
pub(crate) fn dot3(first: [f64; 3], second: [f64; 3]) -> f64 {
    first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
}

/// Linear interpolation between two points.
fn lerp3(from: [f64; 3], to: [f64; 3], t: f64) -> [f64; 3] {
    [
        from[0] + (to[0] - from[0]) * t,
        from[1] + (to[1] - from[1]) * t,
        from[2] + (to[2] - from[2]) * t,
    ]
}

/// Clips a convex polygon against the half space `dot(v, normal) <= limit`.
///
/// Returns the number of vertices written to `output`. A quad clipped by four
///(two-sided) planes never exceeds [`MAX_POLYGON`] vertices.
fn clip_polygon(
    input: &[[f64; 3]; MAX_POLYGON],
    input_len: usize,
    normal: [f64; 3],
    limit: f64,
    output: &mut [[f64; 3]; MAX_POLYGON],
) -> usize {
    if input_len == 0 {
        return 0;
    }
    let mut written = 0usize;
    for index in 0..input_len {
        let current = input[index];
        let previous = input[(index + input_len - 1) % input_len];
        let distance_current = dot3(current, normal) - limit;
        let distance_previous = dot3(previous, normal) - limit;
        let inside_current = distance_current <= 0.0;
        let inside_previous = distance_previous <= 0.0;
        let crossing = || {
            let denominator = distance_previous - distance_current;
            if denominator.abs() <= f64::EPSILON {
                None
            } else {
                Some(lerp3(previous, current, distance_previous / denominator))
            }
        };
        let boundary = if inside_current != inside_previous {
            crossing()
        } else {
            None
        };
        if let (Some(point), true) = (boundary, written < MAX_POLYGON) {
            output[written] = point;
            written += 1;
        }
        if inside_current && written < MAX_POLYGON {
            output[written] = current;
            written += 1;
        }
    }
    written
}

/// Closest points between two segments given by centre, unit direction and half
/// length, clamped to both segments.
pub(crate) fn closest_points_on_segments(
    center_a: [f64; 3],
    direction_a: [f64; 3],
    half_a: f64,
    center_b: [f64; 3],
    direction_b: [f64; 3],
    half_b: f64,
) -> ([f64; 3], [f64; 3]) {
    let offset = [
        center_a[0] - center_b[0],
        center_a[1] - center_b[1],
        center_a[2] - center_b[2],
    ];
    let parallel = dot3(direction_a, direction_b);
    let along_a = dot3(direction_a, offset);
    let along_b = dot3(direction_b, offset);
    let denominator = 1.0 - parallel * parallel;
    let mut on_a = 0.0f64;
    if denominator.abs() > 1.0e-9 {
        on_a = ((parallel * along_b - along_a) / denominator).clamp(-half_a, half_a);
    }
    let mut on_b = along_b + parallel * on_a;
    if on_b < -half_b {
        on_b = -half_b;
        on_a = (parallel * on_b - along_a).clamp(-half_a, half_a);
    } else if on_b > half_b {
        on_b = half_b;
        on_a = (parallel * on_b - along_a).clamp(-half_a, half_a);
    } else {
        on_b = on_b.clamp(-half_b, half_b);
    }
    (
        [
            center_a[0] + direction_a[0] * on_a,
            center_a[1] + direction_a[1] * on_a,
            center_a[2] + direction_a[2] * on_a,
        ],
        [
            center_b[0] + direction_b[0] * on_b,
            center_b[1] + direction_b[1] * on_b,
            center_b[2] + direction_b[2] * on_b,
        ],
    )
}

/// One clipped contact candidate with its canonical ordering key.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    key: (i64, i64),
    penetration_um: f64,
    point: SdfPairPoint,
}

/// Empty candidate, used to fill the fixed buffer.
const EMPTY_CANDIDATE: Candidate = Candidate {
    key: (0, 0),
    penetration_um: 0.0,
    point: SdfPairPoint::EMPTY,
};

/// Converts an integer micrometre triple into metres.
pub(crate) fn from_um(point_um: [f64; 3]) -> [f64; 3] {
    [
        point_um[0] / SDF_PAIR_UM_PER_M as f64,
        point_um[1] / SDF_PAIR_UM_PER_M as f64,
        point_um[2] / SDF_PAIR_UM_PER_M as f64,
    ]
}

/// Generates the box-box manifold for the already canonically ordered pair.
///
/// The returned normal points from `lo` to `hi`.
fn box_box_ordered(lo: &SdfPairBox, hi: &SdfPairBox) -> SdfPairManifold {
    let Some(witness) = classify(lo, hi) else {
        return SdfPairManifold::empty(SdfPairContactKind::FaceFace);
    };
    match witness.kind {
        SatKind::FaceA(axis) => face_manifold(lo, hi, axis, true),
        SatKind::FaceB(axis) => face_manifold(lo, hi, axis, false),
        SatKind::Edge(axis_lo, axis_hi) => edge_manifold(lo, hi, axis_lo, axis_hi, witness),
    }
}

/// Face-face branch: reference face from one box, incident quad from the other.
fn face_manifold(
    lo: &SdfPairBox,
    hi: &SdfPairBox,
    ref_axis: usize,
    reference_is_lo: bool,
) -> SdfPairManifold {
    let reference = if reference_is_lo { lo } else { hi };
    let incident = if reference_is_lo { hi } else { lo };
    let reference_axis = reference.axis_f64(ref_axis);
    let delta = [
        (hi.center_um()[0] - lo.center_um()[0]) as f64,
        (hi.center_um()[1] - lo.center_um()[1]) as f64,
        (hi.center_um()[2] - lo.center_um()[2]) as f64,
    ];
    let towards_hi = dot3(delta, reference_axis) >= 0.0;
    let exit_sign = if towards_hi { 1.0 } else { -1.0 };
    // `exit` points from the reference box towards the incident box; for a
    // reference box that is the second body that is the opposite of the
    // manifold normal.
    let flip = if reference_is_lo { 1.0 } else { -1.0 };
    let exit = [
        reference_axis[0] * exit_sign * flip,
        reference_axis[1] * exit_sign * flip,
        reference_axis[2] * exit_sign * flip,
    ];
    let normal = if reference_is_lo {
        exit
    } else {
        [-exit[0], -exit[1], -exit[2]]
    };

    // Incident face: the face whose outward normal is most anti-parallel.
    let mut incident_axis = 0usize;
    let mut incident_sign = 1i64;
    let mut best_alignment = -1.0f64;
    for axis in 0..3 {
        let alignment = dot3(exit, incident.axis_f64(axis));
        if alignment.abs() > best_alignment {
            best_alignment = alignment.abs();
            incident_axis = axis;
            incident_sign = if alignment >= 0.0 { -1 } else { 1 };
        }
    }

    let reference_half = reference.half_extents_um();
    let reference_center = reference.center_um();
    let incident_center = incident.center_um();
    let offset = [
        (incident_center[0] - reference_center[0]) as f64,
        (incident_center[1] - reference_center[1]) as f64,
        (incident_center[2] - reference_center[2]) as f64,
    ];

    // Incident quad, translated into the reference frame.
    let corners = face_corners_um(incident, incident_axis, incident_sign);
    let mut polygon = [[0.0f64; 3]; MAX_POLYGON];
    for corner in 0..4 {
        for coordinate in 0..3 {
            polygon[corner][coordinate] = corners[corner][coordinate] + offset[coordinate];
        }
    }
    let mut polygon_len = 4usize;

    let first = (ref_axis + 1) % 3;
    let second = (ref_axis + 2) % 3;
    let mut buffer = [[0.0f64; 3]; MAX_POLYGON];
    for tangent in [first, second] {
        let axis = reference.axis_f64(tangent);
        let limit = reference_half[tangent] as f64;
        polygon_len = clip_polygon(&polygon, polygon_len, axis, limit, &mut buffer);
        polygon.copy_from_slice(&buffer);
        let negative = [-axis[0], -axis[1], -axis[2]];
        polygon_len = clip_polygon(&polygon, polygon_len, negative, limit, &mut buffer);
        polygon.copy_from_slice(&buffer);
        if polygon_len == 0 {
            break;
        }
    }
    if polygon_len == 0 {
        // A degenerate clip must not drop a real contact: fall back to the
        // unclipped incident quad, exactly like the reference implementation.
        for corner in 0..4 {
            for coordinate in 0..3 {
                polygon[corner][coordinate] = corners[corner][coordinate] + offset[coordinate];
            }
        }
        polygon_len = 4;
    }

    let reference_face_offset = reference_half[ref_axis] as f64;
    let tangent_axes = [reference.axis_f64(first), reference.axis_f64(second)];
    let tolerance_um = SDF_PAIR_TOLERANCE_UM as f64;
    let mut candidates = [EMPTY_CANDIDATE; MAX_POLYGON];
    let mut candidate_count = 0usize;
    for vertex in polygon.iter().take(polygon_len) {
        let penetration_um = reference_face_offset - dot3(*vertex, exit);
        if penetration_um < -tolerance_um {
            continue;
        }
        let penetration_um = penetration_um.max(0.0);
        let projected = [
            vertex[0] + exit[0] * penetration_um,
            vertex[1] + exit[1] * penetration_um,
            vertex[2] + exit[2] * penetration_um,
        ];
        // Witness points back in world micrometres, quantised onto the grid.
        let incident_world = [
            quantise_um(vertex[0] + reference_center[0] as f64),
            quantise_um(vertex[1] + reference_center[1] as f64),
            quantise_um(vertex[2] + reference_center[2] as f64),
        ];
        let projected_world = [
            quantise_um(projected[0] + reference_center[0] as f64),
            quantise_um(projected[1] + reference_center[1] as f64),
            quantise_um(projected[2] + reference_center[2] as f64),
        ];
        let (point_a_um, point_b_um) = if reference_is_lo {
            (projected_world, incident_world)
        } else {
            (incident_world, projected_world)
        };
        candidates[candidate_count] = Candidate {
            key: (
                quantise_um(dot3(*vertex, tangent_axes[0])) as i64,
                quantise_um(dot3(*vertex, tangent_axes[1])) as i64,
            ),
            penetration_um,
            point: SdfPairPoint {
                point_a_m: from_um(point_a_um),
                point_b_m: from_um(point_b_um),
                penetration_m: penetration_um / SDF_PAIR_UM_PER_M as f64,
            },
        };
        candidate_count += 1;
    }
    if candidate_count == 0 {
        return SdfPairManifold::empty(SdfPairContactKind::FaceFace);
    }

    // Deepest four first, then the canonical tangential order.
    let mut count = candidate_count;
    if count > SDF_PAIR_MAX_POINTS {
        candidates[..count].sort_unstable_by(|left, right| {
            right
                .penetration_um
                .partial_cmp(&left.penetration_um)
                .unwrap_or(Ordering::Equal)
        });
        count = SDF_PAIR_MAX_POINTS;
    }
    candidates[..count].sort_unstable_by(|left, right| {
        left.key
            .0
            .cmp(&right.key.0)
            .then_with(|| left.key.1.cmp(&right.key.1))
    });
    let mut points = [SdfPairPoint::EMPTY; SDF_PAIR_MAX_POINTS];
    for slot in 0..count {
        points[slot] = candidates[slot].point;
    }
    SdfPairManifold {
        normal,
        points,
        count,
        kind: SdfPairContactKind::FaceFace,
    }
}

/// Edge-edge branch: closest points between the two support edges.
fn edge_manifold(
    lo: &SdfPairBox,
    hi: &SdfPairBox,
    axis_lo: usize,
    axis_hi: usize,
    witness: SatWitness,
) -> SdfPairManifold {
    // The raw cross product has no preferred sign; orient it from `lo` to `hi`
    // so the manifold normal always points from the first body to the second.
    let mut normal_q16 = witness.axis_q16;
    let delta = [
        hi.center_um()[0] - lo.center_um()[0],
        hi.center_um()[1] - lo.center_um()[1],
        hi.center_um()[2] - lo.center_um()[2],
    ];
    if dot_offset_um(delta, normal_q16) < 0 {
        normal_q16 = [-normal_q16[0], -normal_q16[1], -normal_q16[2]];
    }
    let normal = [
        normal_q16[0] as f64 / AXIS_ONE as f64,
        normal_q16[1] as f64 / AXIS_ONE as f64,
        normal_q16[2] as f64 / AXIS_ONE as f64,
    ];
    let half_lo = lo.half_extents_um();
    let half_hi = hi.half_extents_um();
    let columns_lo = lo.columns();
    let columns_hi = hi.columns();

    // Support corners: extremal along +normal on the low body, along -normal on
    // the high body, with the edge axis left out.
    let mut support_lo = [0i128; 3];
    let mut support_hi = [0i128; 3];
    for coordinate in 0..3 {
        support_lo[coordinate] = i128::from(lo.center_um()[coordinate]);
        support_hi[coordinate] = i128::from(hi.center_um()[coordinate]);
    }
    for other in 0..3 {
        if other == axis_lo {
            continue;
        }
        let cosine = dot_unit_q16(normal_q16, columns_lo[other]);
        let sign = if cosine >= 0 { 1i128 } else { -1 };
        for coordinate in 0..3 {
            support_lo[coordinate] +=
                sign * i128::from(half_lo[other]) * i128::from(columns_lo[other][coordinate])
                    / i128::from(AXIS_ONE);
        }
    }
    for other in 0..3 {
        if other == axis_hi {
            continue;
        }
        let cosine = dot_unit_q16(normal_q16, columns_hi[other]);
        let sign = if cosine >= 0 { -1i128 } else { 1 };
        for coordinate in 0..3 {
            support_hi[coordinate] +=
                sign * i128::from(half_hi[other]) * i128::from(columns_hi[other][coordinate])
                    / i128::from(AXIS_ONE);
        }
    }

    let (closest_lo, closest_hi) = closest_points_on_segments(
        [
            support_lo[0] as f64,
            support_lo[1] as f64,
            support_lo[2] as f64,
        ],
        lo.axis_f64(axis_lo),
        half_lo[axis_lo] as f64,
        [
            support_hi[0] as f64,
            support_hi[1] as f64,
            support_hi[2] as f64,
        ],
        hi.axis_f64(axis_hi),
        half_hi[axis_hi] as f64,
    );
    let midpoint = [
        (closest_lo[0] + closest_hi[0]) * 0.5,
        (closest_lo[1] + closest_hi[1]) * 0.5,
        (closest_lo[2] + closest_hi[2]) * 0.5,
    ];
    let penetration_um = (-(witness.separation_um as f64)).max(0.0);
    let half_penetration = penetration_um * 0.5;
    let point = SdfPairPoint {
        point_a_m: from_um([
            quantise_um(midpoint[0] + normal[0] * half_penetration),
            quantise_um(midpoint[1] + normal[1] * half_penetration),
            quantise_um(midpoint[2] + normal[2] * half_penetration),
        ]),
        point_b_m: from_um([
            quantise_um(midpoint[0] - normal[0] * half_penetration),
            quantise_um(midpoint[1] - normal[1] * half_penetration),
            quantise_um(midpoint[2] - normal[2] * half_penetration),
        ]),
        penetration_m: penetration_um / SDF_PAIR_UM_PER_M as f64,
    };
    SdfPairManifold::single(normal, point, SdfPairContactKind::EdgeEdge)
}

/// Box vs box contact manifold.
///
/// The normal points from `a` to `b`; reversing the arguments negates the
/// normal bit for bit and reproduces every penetration exactly.
///
/// # Errors
///
/// Only shape and centre validation can fail; the classifier itself is total.
pub fn box_box_contacts(
    a: &SdfPairBox,
    b: &SdfPairBox,
) -> Result<SdfPairManifold, SdfPairContactError> {
    match a.order_key().cmp(&b.order_key()) {
        Ordering::Greater => Ok(box_box_ordered(b, a).reversed()),
        _ => Ok(box_box_ordered(a, b)),
    }
}

/// Box vs sphere contact manifold; the normal points from the box to the
/// sphere and `point_a` is the witness on the box.
///
/// # Errors
///
/// Only shape and centre validation can fail.
pub fn box_sphere_contacts(
    shape: &SdfPairBox,
    sphere: &SdfPairSphere,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(box_sphere_kernel(shape, sphere))
}

/// Sphere vs box contact manifold; the normal points from the sphere to the
/// box and `point_a` is the witness on the sphere.
///
/// # Errors
///
/// Only shape and centre validation can fail.
pub fn sphere_box_contacts(
    sphere: &SdfPairSphere,
    shape: &SdfPairBox,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(box_sphere_kernel(shape, sphere).reversed())
}

/// Closed-form box vs sphere kernel; the normal points from the box to the
/// sphere and `point_a` is the witness on the box.
fn box_sphere_kernel(shape: &SdfPairBox, sphere: &SdfPairSphere) -> SdfPairManifold {
    let half = shape.half_extents_um();
    let center_box = shape.center_um();
    let delta = [
        (sphere.center_um()[0] - center_box[0]) as f64,
        (sphere.center_um()[1] - center_box[1]) as f64,
        (sphere.center_um()[2] - center_box[2]) as f64,
    ];
    let local: [f64; 3] = core::array::from_fn(|axis| dot3(delta, shape.axis_f64(axis)));
    let clamped = [
        local[0].clamp(-(half[0] as f64), half[0] as f64),
        local[1].clamp(-(half[1] as f64), half[1] as f64),
        local[2].clamp(-(half[2] as f64), half[2] as f64),
    ];
    let outside = [
        local[0] - clamped[0],
        local[1] - clamped[1],
        local[2] - clamped[2],
    ];
    let gap = (outside[0] * outside[0] + outside[1] * outside[1] + outside[2] * outside[2]).sqrt();
    let radius = sphere.radius_um() as f64;

    let mut normal_local = [0.0f64; 3];
    let mut closest_local = clamped;
    let penetration_um: f64;
    let kind: SdfPairContactKind;

    if gap > COINCIDENT_UM {
        let clamped_axes = (0..3).filter(|axis| outside[*axis] != 0.0).count();
        kind = match clamped_axes {
            0 | 1 => SdfPairContactKind::SphereFace,
            2 => SdfPairContactKind::SphereEdge,
            _ => SdfPairContactKind::SphereCorner,
        };
        penetration_um = radius - gap;
        if penetration_um <= 0.0 {
            return SdfPairManifold::empty(SdfPairContactKind::SphereFace);
        }
        for axis in 0..3 {
            normal_local[axis] = outside[axis] / gap;
        }
    } else {
        // Centre inside, on, or on the boundary of the box: the deepest face
        // decides. `argmax(|l_k| - h_k)` is the negated distance to the nearest
        // face, so a contained centre never yields a zero or NaN depth.
        let mut face = 0usize;
        let mut best = f64::NEG_INFINITY;
        for axis in 0..3 {
            let margin = local[axis].abs() - half[axis] as f64;
            if margin > best {
                best = margin;
                face = axis;
            }
        }
        let sign = if local[face] >= 0.0 { 1.0 } else { -1.0 };
        normal_local[face] = sign;
        closest_local = local;
        closest_local[face] = sign * half[face] as f64;
        penetration_um = (half[face] as f64 - local[face].abs()) + radius;
        kind = SdfPairContactKind::SphereInterior;
    }

    // Rotate the local frame back into the world.
    let mut normal = [0.0f64; 3];
    let mut closest_delta = [0.0f64; 3];
    for axis in 0..3 {
        let column = shape.axis_f64(axis);
        for coordinate in 0..3 {
            normal[coordinate] += column[coordinate] * normal_local[axis];
            closest_delta[coordinate] += column[coordinate] * closest_local[axis];
        }
    }
    let box_point = from_um([
        quantise_um(center_box[0] as f64 + closest_delta[0]),
        quantise_um(center_box[1] as f64 + closest_delta[1]),
        quantise_um(center_box[2] as f64 + closest_delta[2]),
    ]);
    let sphere_point = from_um([
        quantise_um(sphere.center_um()[0] as f64 - normal[0] * radius),
        quantise_um(sphere.center_um()[1] as f64 - normal[1] * radius),
        quantise_um(sphere.center_um()[2] as f64 - normal[2] * radius),
    ]);
    SdfPairManifold::single(
        normal,
        SdfPairPoint {
            point_a_m: box_point,
            point_b_m: sphere_point,
            penetration_m: penetration_um / SDF_PAIR_UM_PER_M as f64,
        },
        kind,
    )
}

/// Immutable descriptor of one body pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPairDescriptor {
    /// First body of the pair; the manifold normal points from it to the second.
    pub body_a: BodyHandle,
    /// Second body of the pair.
    pub body_b: BodyHandle,
    /// Shape attached to `body_a`.
    pub shape_a: SdfPairShape,
    /// Shape attached to `body_b`.
    pub shape_b: SdfPairShape,
}

impl SdfPairDescriptor {
    /// Canonical, order-independent key of the body pair.
    fn pair_key(&self) -> ((u32, u32), (u32, u32)) {
        let first = (self.body_a.index(), self.body_a.generation());
        let second = (self.body_b.index(), self.body_b.generation());
        if first <= second {
            (first, second)
        } else {
            (second, first)
        }
    }
}

/// Hard limits for one immutable pair batch and its reusable scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPairBatchLimits {
    /// Maximum number of pair descriptors.
    pub max_pairs: usize,
    /// Maximum contact points one pair may emit, in `1..=4`.
    pub max_points_per_pair: usize,
    /// Maximum contact points one generation may publish.
    pub max_contacts: usize,
    /// Maximum support-function evaluations one generation may spend.
    ///
    /// One pair costs at most
    /// [`super::convex_support::worst_case_support_evaluations`], which is
    /// derived from the two shape kinds, so the check is exact before any work
    /// happens.
    pub max_support_evaluations: usize,
    /// Maximum work units one generation may spend.
    pub max_work: usize,
}

impl SdfPairBatchLimits {
    /// Creates explicit limits; they are validated when the batch is built.
    #[must_use]
    pub const fn new(
        max_pairs: usize,
        max_points_per_pair: usize,
        max_contacts: usize,
        max_support_evaluations: usize,
        max_work: usize,
    ) -> Self {
        Self {
            max_pairs,
            max_points_per_pair,
            max_contacts,
            max_support_evaluations,
            max_work,
        }
    }
}

/// Counts from one successfully published pair batch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfPairBatchReport {
    /// Pairs evaluated.
    pub pairs: usize,
    /// Contact points emitted.
    pub contacts: usize,
    /// Pairs that emitted at least one point.
    pub pairs_with_contacts: usize,
    /// Support-function evaluations spent by the disjointness probe.
    pub support_evaluations: usize,
    /// Deepest penetration emitted, in metres.
    pub max_penetration_m: f32,
}

/// Immutable pair descriptor set plus reusable narrow-phase scratch.
#[derive(Debug)]
pub struct SdfPairContactBatch {
    pairs: Vec<SdfPairDescriptor>,
    world_body: Option<BodyHandle>,
    limits: SdfPairBatchLimits,
    scratch: Vec<ContactManifold>,
}

impl SdfPairContactBatch {
    /// Builds and validates a pair batch.
    ///
    /// # Errors
    ///
    /// Returns the first validation failure: a bad point cap, an over-full
    /// descriptor set, an invalid or duplicated body pair, an unsupported shape
    /// combination, an over-budget worst case, or a failed reservation.
    pub fn new(
        pairs: &[SdfPairDescriptor],
        world_body: Option<BodyHandle>,
        limits: SdfPairBatchLimits,
    ) -> Result<Self, SdfPairContactError> {
        if limits.max_points_per_pair == 0 || limits.max_points_per_pair > SDF_PAIR_MAX_POINTS {
            return Err(SdfPairContactError::InvalidPointLimit {
                value: limits.max_points_per_pair,
            });
        }
        if world_body == Some(BodyHandle::INVALID) {
            return Err(SdfPairContactError::InvalidWorldBody);
        }
        if pairs.len() > limits.max_pairs {
            return Err(SdfPairContactError::PairLimitExceeded {
                required: pairs.len(),
                limit: limits.max_pairs,
            });
        }
        let mut sorted = Vec::new();
        sorted
            .try_reserve_exact(pairs.len())
            .map_err(|_| SdfPairContactError::AllocationFailed)?;
        for pair in pairs {
            if pair.body_a == BodyHandle::INVALID || pair.body_b == BodyHandle::INVALID {
                return Err(SdfPairContactError::InvalidEndpoint);
            }
            if pair.body_a == pair.body_b {
                return Err(SdfPairContactError::DegeneratePair(pair.body_a));
            }
            if let Some(field) =
                world_body.filter(|field| pair.body_a == *field || pair.body_b == *field)
            {
                return Err(SdfPairContactError::PairIsWorldBody(field));
            }
            pair.shape_a.validate()?;
            pair.shape_b.validate()?;
            sorted.push(*pair);
        }
        sorted.sort_unstable_by_key(SdfPairDescriptor::pair_key);
        for window in sorted.windows(2) {
            if window[0].pair_key() == window[1].pair_key() {
                return Err(SdfPairContactError::DuplicatePair(window[0].body_a));
            }
        }
        let worst_contacts = sorted
            .len()
            .checked_mul(limits.max_points_per_pair)
            .ok_or(SdfPairContactError::ArithmeticOverflow)?;
        if worst_contacts > limits.max_contacts {
            return Err(SdfPairContactError::ContactLimitExceeded {
                required: worst_contacts,
                limit: limits.max_contacts,
            });
        }
        let worst_work = worst_contacts
            .checked_mul(SDF_PAIR_WORK_PER_POINT)
            .and_then(|points| {
                sorted
                    .len()
                    .checked_mul(SDF_PAIR_WORK_PER_PAIR)
                    .and_then(|pairs| pairs.checked_add(points))
            })
            .ok_or(SdfPairContactError::ArithmeticOverflow)?;
        if worst_work > limits.max_work {
            return Err(SdfPairContactError::WorkLimitExceeded {
                required: worst_work,
                limit: limits.max_work,
            });
        }
        let mut worst_support = 0usize;
        for pair in &sorted {
            let per_pair =
                super::convex_support::worst_case_support_evaluations(pair.shape_a, pair.shape_b);
            worst_support = worst_support
                .checked_add(per_pair)
                .ok_or(SdfPairContactError::ArithmeticOverflow)?;
        }
        if worst_support > limits.max_support_evaluations {
            return Err(SdfPairContactError::SupportLimitExceeded {
                required: worst_support,
                limit: limits.max_support_evaluations,
            });
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(sorted.len())
            .map_err(|_| SdfPairContactError::AllocationFailed)?;
        Ok(Self {
            pairs: sorted,
            world_body,
            limits,
            scratch,
        })
    }

    /// Pair descriptors, sorted by their canonical body-pair key.
    #[must_use]
    pub fn pairs(&self) -> &[SdfPairDescriptor] {
        &self.pairs
    }

    /// SDF world body that pair endpoints may not name.
    #[must_use]
    pub const fn world_body(&self) -> Option<BodyHandle> {
        self.world_body
    }

    /// Maximum points one generation can publish.
    #[must_use]
    pub fn worst_case_contacts(&self) -> usize {
        self.pairs
            .len()
            .saturating_mul(self.limits.max_points_per_pair)
    }

    /// Work units one generation can spend, in the worst case.
    #[must_use]
    pub fn worst_case_work(&self) -> usize {
        self.worst_case_contacts()
            .saturating_mul(SDF_PAIR_WORK_PER_POINT)
            .saturating_add(self.pairs.len().saturating_mul(SDF_PAIR_WORK_PER_PAIR))
    }

    /// Support evaluations one generation can spend, in the worst case.
    #[must_use]
    pub fn worst_case_support_evaluations(&self) -> usize {
        self.pairs.iter().fold(0usize, |total, pair| {
            total.saturating_add(super::convex_support::worst_case_support_evaluations(
                pair.shape_a,
                pair.shape_b,
            ))
        })
    }

    /// Generates pair manifolds and appends them to `output`.
    ///
    /// Nothing is appended when any pair fails, so a rejected call leaves the
    /// caller's buffer untouched.
    ///
    /// # Errors
    ///
    /// Returns a live-state, shape, finiteness or point-cap failure.
    pub fn generate(
        &mut self,
        world: &PhysicsWorld,
        output: &mut Vec<ContactManifold>,
    ) -> Result<SdfPairBatchReport, SdfPairContactError> {
        self.scratch.clear();
        let mut pairs_with_contacts = 0usize;
        let mut contacts = 0usize;
        let mut support_evaluations = 0usize;
        let mut max_penetration_m = 0.0f32;
        for index in 0..self.pairs.len() {
            let pair = self.pairs[index];
            let resolved = resolve_pair(&pair, world)?;
            support_evaluations = support_evaluations
                .checked_add(resolved.support_evaluations)
                .ok_or(SdfPairContactError::ArithmeticOverflow)?;
            if support_evaluations > self.limits.max_support_evaluations {
                return Err(SdfPairContactError::SupportLimitExceeded {
                    required: support_evaluations,
                    limit: self.limits.max_support_evaluations,
                });
            }
            let Some(manifold) = resolved.manifold else {
                continue;
            };
            if manifold.is_empty() {
                continue;
            }
            let manifold = manifold.truncated(self.limits.max_points_per_pair);
            let normal = Vec3::new(
                manifold.normal()[0] as f32,
                manifold.normal()[1] as f32,
                manifold.normal()[2] as f32,
            );
            if !normal.is_finite() || normal.length_squared() < 0.25 {
                return Err(SdfPairContactError::NonFiniteContact(pair.body_a));
            }
            let mut contact = ContactManifold::new(pair.body_a, pair.body_b, normal.normalize());
            for point in manifold.points() {
                let point_a = Vec3::new(
                    point.point_a_m[0] as f32,
                    point.point_a_m[1] as f32,
                    point.point_a_m[2] as f32,
                );
                let point_b = Vec3::new(
                    point.point_b_m[0] as f32,
                    point.point_b_m[1] as f32,
                    point.point_b_m[2] as f32,
                );
                if !point_a.is_finite() || !point_b.is_finite() {
                    return Err(SdfPairContactError::NonFiniteContact(pair.body_a));
                }
                let penetration = point.penetration_m as f32;
                if !contact.push(ContactPoint::new(point_a, point_b, penetration)) {
                    return Err(SdfPairContactError::PointLimitExceeded {
                        required: contact.len() + 1,
                        limit: SDF_PAIR_MAX_POINTS,
                    });
                }
                contacts = contacts.saturating_add(1);
                max_penetration_m = max_penetration_m.max(penetration);
            }
            pairs_with_contacts = pairs_with_contacts.saturating_add(1);
            self.scratch.push(contact);
        }
        output.extend_from_slice(&self.scratch);
        Ok(SdfPairBatchReport {
            pairs: self.pairs.len(),
            contacts,
            pairs_with_contacts,
            support_evaluations,
            max_penetration_m,
        })
    }
}

/// One resolved pair: the manifold, absent when the probe proved separation,
/// plus the support evaluations it cost.
struct SdfPairResolved {
    manifold: Option<SdfPairManifold>,
    support_evaluations: usize,
}

/// Resolves one descriptor against the live world and runs the kernel.
///
/// The support-function probe runs first. A positive minimum interval gap is a
/// proof of separation for any convex pair, so the kernel is skipped and the
/// pair contributes nothing but its probe cost. A gap at or below zero is not
/// a contact proof for curved bodies, so the kernel still decides.
fn resolve_pair(
    pair: &SdfPairDescriptor,
    world: &PhysicsWorld,
) -> Result<SdfPairResolved, SdfPairContactError> {
    let first = resolve_endpoint(pair.body_a, pair.shape_a, world)?;
    let second = resolve_endpoint(pair.body_b, pair.shape_b, world)?;
    let probe = super::convex_support::probe_endpoints(&first, &second);
    let support_evaluations = probe.evaluations;
    if probe.is_separating() {
        return Ok(SdfPairResolved {
            manifold: None,
            support_evaluations,
        });
    }
    Ok(SdfPairResolved {
        manifold: Some(super::pair_shape::endpoint_contacts(&first, &second)?),
        support_evaluations,
    })
}

/// Reads one endpoint from the world and places its shape.
fn resolve_endpoint(
    body: BodyHandle,
    shape: SdfPairShape,
    world: &PhysicsWorld,
) -> Result<SdfPairEndpoint, SdfPairContactError> {
    let position = world
        .bodies
        .position(body)
        .ok_or(SdfPairContactError::UnknownBody(body))?;
    if !position.is_finite() {
        return Err(SdfPairContactError::NonFiniteBodyState(body));
    }
    let center = [
        f64::from(position.x),
        f64::from(position.y),
        f64::from(position.z),
    ];
    match shape {
        SdfPairShape::Box { half_extents_mm } => {
            let basis = read_basis(body, world)?;
            Ok(SdfPairEndpoint::Box(SdfPairBox::new(
                half_extents_mm,
                basis,
                center,
            )?))
        }
        SdfPairShape::Sphere { radius_mm } => Ok(SdfPairEndpoint::Sphere(SdfPairSphere::new(
            radius_mm, center,
        )?)),
        SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => {
            let basis = read_basis(body, world)?;
            Ok(SdfPairEndpoint::Capsule(SdfPairCapsule::new(
                half_segment_mm,
                radius_mm,
                basis,
                center,
            )?))
        }
    }
}

/// Reads one body orientation as a validated `Q16.16` basis.
fn read_basis(
    body: BodyHandle,
    world: &PhysicsWorld,
) -> Result<SdfFixedBasis, SdfPairContactError> {
    let orientation = world
        .bodies
        .orientation(body)
        .ok_or(SdfPairContactError::UnknownBody(body))?;
    if !orientation.is_finite() {
        return Err(SdfPairContactError::NonFiniteBodyState(body));
    }
    Ok(SdfFixedBasis::from_quat(orientation)?)
}

/// Failure of the pair path through [`super::SdfContactCache`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPairCacheError {
    /// The cache lifecycle rejected the call.
    Cache(super::SdfContactCacheError),
    /// The narrow phase rejected the call.
    Pair(SdfPairContactError),
    /// The batch worst case exceeds the per-tick contact budget.
    ContactBudgetExceeded {
        /// Points implied by the batch.
        required: usize,
        /// Maximum accepted points per tick.
        limit: usize,
    },
    /// A manifold named a body the batch does not own.
    UnknownPair(BodyHandle),
    /// A manifold named the SDF world body as a pair endpoint.
    PairIsWorldBody(BodyHandle),
}

impl fmt::Display for SdfPairCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SDF pair cache error: {self:?}")
    }
}

impl std::error::Error for SdfPairCacheError {}

impl From<super::SdfContactCacheError> for SdfPairCacheError {
    fn from(error: super::SdfContactCacheError) -> Self {
        Self::Cache(error)
    }
}

impl From<SdfPairContactError> for SdfPairCacheError {
    fn from(error: SdfPairContactError) -> Self {
        Self::Pair(error)
    }
}

/// Looks up the ordinal of the pair named by a manifold.
///
/// The lookup mirrors [`SdfPairDescriptor::pair_key`], so a manifold published
/// by a batch always finds exactly the descriptor that produced it.
///
/// # Errors
///
/// Returns [`SdfPairCacheError::UnknownPair`] when the pair is not part of the
/// batch, and [`SdfPairCacheError::Pair`] on ordinal overflow.
pub(crate) fn pair_ordinal(
    pairs: &[SdfPairDescriptor],
    body_a: BodyHandle,
    body_b: BodyHandle,
) -> Result<u32, SdfPairCacheError> {
    let first = (body_a.index(), body_a.generation());
    let second = (body_b.index(), body_b.generation());
    let key = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    let index = pairs
        .binary_search_by_key(&key, SdfPairDescriptor::pair_key)
        .map_err(|_| SdfPairCacheError::UnknownPair(body_a))?;
    u32::try_from(index)
        .map_err(|_| SdfPairContactError::ArithmeticOverflow)
        .map_err(Into::into)
}
