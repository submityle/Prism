//! Convex support functions and the generalised separating-axis test.
//!
//! Every shape of the pair channel is convex, so one abstraction describes all
//! of them: the *support function* `h(axis) = max over the solid of dot(p,
//! axis)`. With `c` the body centre and `r(axis) = h(axis) - dot(c, axis)` the
//! extent around the centre, two bodies are disjoint exactly when some unit
//! `axis` satisfies
//!
//! ```text
//! dot(c_b - c_a, axis) > r_a(axis) + r_b(axis)
//! ```
//!
//! which is the interval test of the separating-axis theorem written without
//! any per-shape branch. This module owns `r` for the three placed shapes, the
//! interval gap, and the finite candidate axis set that makes the test a
//! usable rejection filter.
//!
//! # Candidate axes and soundness
//!
//! The candidates are the feature directions of each body, every cross product
//! of one feature direction of each body, and — only when a body has no
//! feature direction at all, which is the sphere — the centre-to-centre
//! direction. For a box the feature directions are its three basis columns, so
//! box vs box yields exactly the classic fifteen axes (`3 + 3 + 9`) and
//! [`SdfSatVerdict::Separated`] agrees with the integer SAT of the box kernel.
//!
//! The separation verdict is sound for every convex pair: the support function
//! gives the exact interval on *any* axis, so a positive gap on one candidate
//! axis proves the solids disjoint regardless of curvature. The converse does
//! not hold for curved bodies — a capsule or a sphere can separate along a
//! direction that no candidate axis names — so a non-positive minimum is
//! reported as [`SdfSatVerdict::Undecided`] rather than as an overlap proof,
//! except for polytope pairs (box vs box) where fifteen axes are complete.
//!
//! All lengths are integer micrometres converted to `f64`; directions are
//! `Q16.16` columns of [`super::SdfFixedBasis`] and cross products are
//! renormalised, never quantised, so a replayed pose reproduces the same gaps
//! bit for bit.

use super::contract_pair::{SdfPairBox, SdfPairCapsule, SdfPairShape, SdfPairSphere};
use super::pair_shape::SdfPairEndpoint;

/// Largest number of candidate axes the probe can evaluate.
///
/// Three feature directions per body, nine cross products, and one
/// centre-to-centre direction for a body without features.
pub const SDF_SAT_MAX_AXES: usize = 16;

/// Support evaluations one candidate axis consumes from the batch budget.
pub const SDF_SAT_SUPPORT_EVALUATIONS_PER_AXIS: usize = 2;

/// Cosine above which two candidate axes count as the same axis.
///
/// The value is far tighter than the noise of a rotated basis and only merges
/// directions that coincide exactly, such as a cross product that reproduces
/// one of its own factors.
pub const AXIS_DUPLICATE_SINE: f64 = 1.0e-9;

/// Smallest `|cross|` worth normalising, as a real sine.
///
/// Shared with the narrow-phase kernels so the probe and the kernels never
/// disagree about whether two directions are parallel.
const MIN_AXIS_SINE: f64 = super::contract_pair::MIN_CROSS_SINE;

/// Gap below which the probe hands the pair to the kernel instead of rejecting
/// it, in micrometres (`1 nm`).
///
/// A gap this small is at the f64 noise level of the interval test, and the
/// kernel decides tangency with its own quantised arithmetic; keeping the
/// boundary on the kernel's side means the probe can only ever remove pairs
/// the kernel would have reported as empty.
pub const SDF_SAT_TOUCHING_GUARD_UM: f64 = 1.0e-3;

/// A placed convex body of the pair channel, as seen by the support layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SdfConvexBody {
    /// A placed oriented box.
    Box(SdfPairBox),
    /// A placed sphere.
    Sphere(SdfPairSphere),
    /// A placed oriented capsule.
    Capsule(SdfPairCapsule),
}

impl SdfConvexBody {
    /// Wraps one placed endpoint.
    #[must_use]
    pub fn from_endpoint(endpoint: &SdfPairEndpoint) -> Self {
        match *endpoint {
            SdfPairEndpoint::Box(body) => Self::Box(body),
            SdfPairEndpoint::Sphere(body) => Self::Sphere(body),
            SdfPairEndpoint::Capsule(body) => Self::Capsule(body),
        }
    }

    /// Centre in integer micrometres from the physics origin.
    #[must_use]
    pub fn center_um(&self) -> [i64; 3] {
        match self {
            Self::Box(body) => body.center_um(),
            Self::Sphere(body) => body.center_um(),
            Self::Capsule(body) => body.center_um(),
        }
    }

    /// Support extent around the centre along a unit `axis`, in micrometres.
    ///
    /// This is `h(axis) - dot(centre, axis)`; it is the half width of the
    /// body's projection onto `axis` and is exact for every convex shape.
    #[must_use]
    pub fn reach_um(&self, axis: [f64; 3]) -> f64 {
        match self {
            Self::Box(body) => {
                let half = body.half_extents_um();
                let mut reach = 0.0;
                for (index, extent) in half.iter().enumerate() {
                    reach += *extent as f64 * dot(body.axis_f64(index), axis).abs();
                }
                reach
            }
            Self::Sphere(body) => body.radius_um() as f64,
            Self::Capsule(body) => {
                body.half_segment_um() as f64 * dot(body.axis_f64(), axis).abs()
                    + body.radius_um() as f64
            }
        }
    }

    /// Support point along a unit `axis`, in micrometres from the origin.
    ///
    /// The returned point is the unique maximiser for a smooth body and one
    /// maximiser (a corner or an edge midpoint) for a box. A zero direction is
    /// answered with the centre, so the function stays total for tests.
    #[must_use]
    pub fn support_point_um(&self, axis: [f64; 3]) -> [f64; 3] {
        let center = self.center_um();
        let mut point = [center[0] as f64, center[1] as f64, center[2] as f64];
        let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if length <= f64::EPSILON {
            return point;
        }
        let unit = scale(axis, 1.0 / length);
        match self {
            Self::Box(body) => {
                let half = body.half_extents_um();
                for (index, extent) in half.iter().enumerate() {
                    let column = body.axis_f64(index);
                    let sign = if dot(column, unit) < 0.0 { -1.0 } else { 1.0 };
                    point[0] += sign * *extent as f64 * column[0];
                    point[1] += sign * *extent as f64 * column[1];
                    point[2] += sign * *extent as f64 * column[2];
                }
            }
            Self::Sphere(body) => {
                let radius = body.radius_um() as f64;
                point = add(point, scale(unit, radius));
            }
            Self::Capsule(body) => {
                let along = if dot(body.axis_f64(), unit) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let segment = scale(body.axis_f64(), along * body.half_segment_um() as f64);
                let radius = body.radius_um() as f64;
                point = add(add(point, segment), scale(unit, radius));
            }
        }
        point
    }

    /// Feature directions of the body, as unit vectors, with their count.
    ///
    /// A box contributes its three face normals (which are also its edge
    /// directions); a capsule contributes its segment axis and the two radial
    /// basis columns; a sphere contributes none, because its support function
    /// is isotropic and only the centre line can separate it.
    #[must_use]
    pub fn feature_directions(&self) -> ([[f64; 3]; 3], usize) {
        match self {
            Self::Box(body) => ([body.axis_f64(0), body.axis_f64(1), body.axis_f64(2)], 3),
            Self::Capsule(body) => {
                let basis = body.basis();
                (
                    [
                        body.axis_f64(),
                        body.radial_f64(),
                        basis.rotate([0.0, 0.0, 1.0]),
                    ],
                    3,
                )
            }
            Self::Sphere(_) => ([[0.0; 3]; 3], 0),
        }
    }

    /// Whether the body has curved support faces.
    ///
    /// A curved body makes the finite axis set incomplete, so the probe can
    /// only ever prove separation for it, never overlap.
    #[must_use]
    pub const fn is_curved(&self) -> bool {
        matches!(self, Self::Sphere(_) | Self::Capsule(_))
    }

    /// Whether the two bodies form a polytope pair, whose fifteen axes are a
    /// complete separating-axis test.
    #[must_use]
    pub fn is_polytope_pair(&self, other: &Self) -> bool {
        !self.is_curved() && !other.is_curved()
    }
}

/// Outcome of the generalised separating-axis probe.
///
/// `gap_um` is the largest interval gap over the evaluated axes, so it is the
/// clearance of the *most promising* separating axis: positive means some
/// candidate proves the projections disjoint, zero means they touch, and a
/// negative value means every candidate overlaps. The probe therefore reports
/// the maximum, not the minimum: existence, not worst case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfSatProbe {
    /// Evaluated candidate axes.
    pub axes: usize,
    /// Support-function evaluations spent, always `2 * axes`.
    pub evaluations: usize,
    /// Largest interval gap over the evaluated axes, in micrometres.
    pub gap_um: f64,
    /// Axis that attained `gap_um`, as a canonical unit vector.
    pub axis: [f64; 3],
    /// Verdict read off the gap and the pair's completeness.
    pub verdict: SdfSatVerdict,
}

/// Verdict of the generalised separating-axis test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfSatVerdict {
    /// A candidate axis separates the solids; the pair cannot touch.
    Separated,
    /// No candidate axis separates the solids. For a polytope pair this is a
    /// proof of overlap (closed sets, touching included); for a curved pair it
    /// is only the absence of a rejection.
    Undecided,
}

impl SdfSatVerdict {
    /// Stable lower-case name, used in diagnostics and tests.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Separated => "separated",
            Self::Undecided => "undecided",
        }
    }
}

impl SdfSatProbe {
    /// Whether the probe proved the pair disjoint beyond the guard band.
    ///
    /// This is the only decision a caller may take from the probe: it is
    /// sound for every convex pair. The negative verdict is not a contact
    /// proof for curved bodies.
    #[must_use]
    pub fn is_separating(&self) -> bool {
        self.verdict == SdfSatVerdict::Separated && self.gap_um > SDF_SAT_TOUCHING_GUARD_UM
    }
}

/// Support evaluations a pair of shapes costs at worst.
///
/// The figure is derived from the shape *kinds*, not from the pose, so a batch
/// can reserve it before a single support function runs. It is exactly the
/// axis count of [`probe_contact`] times
/// [`SDF_SAT_SUPPORT_EVALUATIONS_PER_AXIS`]; skipped parallel cross products
/// only make the measured figure smaller.
#[must_use]
pub fn worst_case_support_evaluations(shape_a: SdfPairShape, shape_b: SdfPairShape) -> usize {
    let features_a = shape_feature_count(shape_a);
    let features_b = shape_feature_count(shape_b);
    let mut axes = features_a + features_b + features_a * features_b;
    if features_a == 0 || features_b == 0 {
        axes += 1;
    }
    axes * SDF_SAT_SUPPORT_EVALUATIONS_PER_AXIS
}

/// Feature direction count of a shape kind: three for a box or a capsule, none
/// for a sphere.
#[must_use]
pub const fn shape_feature_count(shape: SdfPairShape) -> usize {
    match shape {
        SdfPairShape::Box { .. } | SdfPairShape::Capsule { .. } => 3,
        SdfPairShape::Sphere { .. } => 0,
    }
}

/// Runs the generalised separating-axis probe on two placed bodies.
///
/// The candidate set is the union of both bodies' feature directions and their
/// pairwise cross products, canonically signed and deduplicated, so it depends
/// on the unordered pair and not on the argument order. The probe reports the
/// *largest* interval gap: a positive value on any axis proves the pair apart,
/// which is what a narrow phase may act on. The probe never mutates its inputs
/// and never allocates: the sixteen candidate axes live on the stack.
#[must_use]
pub fn probe_contact(a: &SdfConvexBody, b: &SdfConvexBody) -> SdfSatProbe {
    let (features_a, count_a) = a.feature_directions();
    let (features_b, count_b) = b.feature_directions();
    let offset = sub(b.center_um(), a.center_um());

    // Collect the candidate axes first, canonically signed and deduplicated, so
    // the axis set is a function of the unordered shape pair alone. Swapping the
    // operands then reuses exactly the same axes and reports exactly the same
    // clearance.
    let mut candidates = [[0.0f64; 3]; SDF_SAT_MAX_AXES];
    let mut considered = 0usize;
    let mut push = |axis: [f64; 3]| {
        let Some(unit) = canonical_axis(axis) else {
            return;
        };
        if candidates[..considered]
            .iter()
            .any(|seen| dot(*seen, unit) > 1.0 - AXIS_DUPLICATE_SINE)
        {
            return;
        }
        if considered < SDF_SAT_MAX_AXES {
            candidates[considered] = unit;
            considered += 1;
        }
    };
    for axis in features_a.iter().take(count_a) {
        push(*axis);
    }
    for axis in features_b.iter().take(count_b) {
        push(*axis);
    }
    for left in features_a.iter().take(count_a) {
        for right in features_b.iter().take(count_b) {
            push(cross(*left, *right));
        }
    }
    if count_a == 0 || count_b == 0 {
        let distance = dot(offset, offset).sqrt();
        push(if distance > f64::EPSILON {
            scale(offset, 1.0 / distance)
        } else {
            [1.0, 0.0, 0.0]
        });
    }

    let mut best_gap = f64::NEG_INFINITY;
    let mut best_axis = [1.0, 0.0, 0.0];
    for unit in candidates.iter().take(considered) {
        // The projection gap of two intervals is |c_b - c_a| projected on the
        // axis, minus both half widths. Taking the absolute value makes the
        // quantity independent of which body is `a`, so swapping the operands
        // cannot change the probe's numbers.
        let gap = dot(offset, *unit).abs() - a.reach_um(*unit) - b.reach_um(*unit);
        if gap > best_gap {
            best_gap = gap;
            best_axis = *unit;
        }
    }

    let gap_um = if best_gap.is_finite() { best_gap } else { 0.0 };
    SdfSatProbe {
        axes: considered,
        evaluations: considered * SDF_SAT_SUPPORT_EVALUATIONS_PER_AXIS,
        gap_um,
        axis: best_axis,
        verdict: if gap_um > 0.0 {
            SdfSatVerdict::Separated
        } else {
            SdfSatVerdict::Undecided
        },
    }
}

/// Normalises a candidate axis and fixes its sign.
///
/// The sign convention is "largest magnitude component positive", which is
/// stable under operand order: `cross(a, b)` and `cross(b, a)` differ only by
/// that sign, so both spell the same axis. A direction too short to be an axis
/// reports `None`.
fn canonical_axis(axis: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot(axis, axis).sqrt();
    if !length.is_finite() || length < MIN_AXIS_SINE {
        return None;
    }
    let unit = scale(axis, 1.0 / length);
    let mut dominant = 0usize;
    for index in 1..3 {
        if unit[index].abs() > unit[dominant].abs() {
            dominant = index;
        }
    }
    Some(if unit[dominant] < 0.0 {
        scale(unit, -1.0)
    } else {
        unit
    })
}

/// Runs the probe on two placed endpoints.
///
/// The convenience wrapper the pair batch and the kernels share, so no caller
/// has to remember that the probe takes [`SdfConvexBody`].
#[must_use]
pub fn probe_endpoints(a: &SdfPairEndpoint, b: &SdfPairEndpoint) -> SdfSatProbe {
    probe_contact(
        &SdfConvexBody::from_endpoint(a),
        &SdfConvexBody::from_endpoint(b),
    )
}

/// Dot product of two `f64` vectors.
fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

/// Component-wise difference of integer micrometre vectors, widened to `f64`.
fn sub(left: [i64; 3], right: [i64; 3]) -> [f64; 3] {
    [
        (left[0] - right[0]) as f64,
        (left[1] - right[1]) as f64,
        (left[2] - right[2]) as f64,
    ]
}

/// Component-wise sum of two `f64` vectors.
fn add(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

/// Scales an `f64` vector.
fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

/// Cross product of two `f64` vectors.
fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}
