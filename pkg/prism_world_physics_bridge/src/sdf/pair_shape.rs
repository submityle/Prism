//! Generalised pair shapes and the kernels the box path does not cover.
//!
//! [`SdfPairShape`] is the authoring description of one pair endpoint; a
//! [`SdfPairEndpoint`] is the same shape placed at a live pose. The batch
//! wrapper in [`super::contract_pair`] resolves every descriptor into two
//! endpoints and calls [`endpoint_contacts`], the single dispatch table. Every
//! row of that table calls a public kernel: the box rows keep re-using the
//! box-box and box-sphere kernels that already existed, and the sphere-sphere
//! and capsule rows are the kernels below. There is no second implementation to
//! keep in step.
//!
//! # Conventions
//!
//! The normal points from the first endpoint to the second and every point
//! satisfies `point_a = point_b + penetration * normal` up to the micrometre
//! quantisation of the stored points. Swapping the arguments negates the normal
//! bit for bit and reproduces every other field, because each kernel
//! canonicalises the pair by an integer key and applies
//! [`SdfPairManifold::reversed`] on the swapped order.
//!
//! # Degenerate overlaps
//!
//! A contact normal is undefined when the two witnesses coincide. Every kernel
//! states the rule it uses there instead of dividing by zero:
//!
//! - concentric spheres use `+X`;
//! - a capsule whose axis runs through the sphere centre uses the capsule's
//!   first radial basis column;
//! - two capsules whose segments intersect use the normalised cross product of
//!   their axes, oriented by the centre offset, and fall back to the first
//!   capsule's radial column when the axes are parallel.
//!
//! All three are exact, unit length and deterministic under replay.
//!
//! # Units and error bounds
//!
//! Centres and witnesses are integer micrometres; the arithmetic is `f64` over
//! those integers. Per evaluation the error is bounded by the micrometre
//! quantisation of the witnesses (`0.5 µm` per axis), the `Q16.16` axis
//! quantisation (`1.33e-5 rad`, so `<= 13.3 µm` of endpoint displacement at the
//! `1 km` shape limit and below `1 µm` at metre scale) and `f64` rounding well
//! under `1 µm`. Every case therefore sits inside the `100 µm` contact
//! tolerance.

use super::capsule_shape::{segment_box_closest, SegmentBoxClosest};
use super::contract_pair::{
    box_box_contacts, box_sphere_contacts, closest_points_on_segments, dot3, from_um, quantise_um,
    sphere_box_contacts, SdfPairBox, SdfPairCapsule, SdfPairContactError, SdfPairContactKind,
    SdfPairManifold, SdfPairPoint, SdfPairShape, SdfPairSphere, COINCIDENT_UM, MIN_CROSS_SINE,
    SDF_PAIR_TOLERANCE_UM, SDF_PAIR_UM_PER_M,
};

/// One pair endpoint placed in the world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPairEndpoint {
    /// Oriented box, placed at its centre.
    Box(SdfPairBox),
    /// Sphere, placed at its centre.
    Sphere(SdfPairSphere),
    /// Oriented capsule, placed at the midpoint of its segment.
    Capsule(SdfPairCapsule),
}

impl SdfPairEndpoint {
    /// Authoring description that reproduces this endpoint's shape.
    #[must_use]
    pub fn shape(&self) -> SdfPairShape {
        match *self {
            Self::Box(shape) => SdfPairShape::Box {
                half_extents_mm: shape.half_extents_mm(),
            },
            Self::Sphere(sphere) => SdfPairShape::Sphere {
                radius_mm: sphere.radius_mm(),
            },
            Self::Capsule(capsule) => SdfPairShape::Capsule {
                half_segment_mm: capsule.half_segment_mm(),
                radius_mm: capsule.radius_mm(),
            },
        }
    }

    /// Centre in integer micrometres from the physics origin.
    #[must_use]
    pub const fn center_um(&self) -> [i64; 3] {
        match *self {
            Self::Box(shape) => shape.center_um(),
            Self::Sphere(sphere) => sphere.center_um(),
            Self::Capsule(capsule) => capsule.center_um(),
        }
    }
}

impl From<SdfPairBox> for SdfPairEndpoint {
    fn from(shape: SdfPairBox) -> Self {
        Self::Box(shape)
    }
}

impl From<SdfPairSphere> for SdfPairEndpoint {
    fn from(sphere: SdfPairSphere) -> Self {
        Self::Sphere(sphere)
    }
}

impl From<SdfPairCapsule> for SdfPairEndpoint {
    fn from(capsule: SdfPairCapsule) -> Self {
        Self::Capsule(capsule)
    }
}

/// Contact manifold for one placed pair, dispatched on the endpoint shapes.
///
/// # Errors
///
/// The kernels are total; the `Result` mirrors the per-shape entry points and
/// stays reserved for validation added later.
pub fn endpoint_contacts(
    a: &SdfPairEndpoint,
    b: &SdfPairEndpoint,
) -> Result<SdfPairManifold, SdfPairContactError> {
    let manifold = match (a, b) {
        (SdfPairEndpoint::Box(first), SdfPairEndpoint::Box(second)) => {
            box_box_contacts(first, second)?
        }
        (SdfPairEndpoint::Box(first), SdfPairEndpoint::Sphere(second)) => {
            box_sphere_contacts(first, second)?
        }
        (SdfPairEndpoint::Sphere(first), SdfPairEndpoint::Box(second)) => {
            sphere_box_contacts(first, second)?
        }
        (SdfPairEndpoint::Box(first), SdfPairEndpoint::Capsule(second)) => {
            box_capsule_contacts(first, second)?
        }
        (SdfPairEndpoint::Capsule(first), SdfPairEndpoint::Box(second)) => {
            capsule_box_contacts(first, second)?
        }
        (SdfPairEndpoint::Sphere(first), SdfPairEndpoint::Sphere(second)) => {
            sphere_sphere_contacts(first, second)?
        }
        (SdfPairEndpoint::Sphere(first), SdfPairEndpoint::Capsule(second)) => {
            sphere_capsule_contacts(first, second)?
        }
        (SdfPairEndpoint::Capsule(first), SdfPairEndpoint::Sphere(second)) => {
            capsule_sphere_contacts(first, second)?
        }
        (SdfPairEndpoint::Capsule(first), SdfPairEndpoint::Capsule(second)) => {
            capsule_capsule_contacts(first, second)?
        }
    };
    Ok(manifold)
}

/// Sphere vs sphere contact manifold; the normal points from `a` to `b`.
///
/// The contact is closed form: the depth is `r_a + r_b - |c_b - c_a|` and the
/// normal is the normalised centre offset. Concentric spheres are the
/// documented degenerate case and use the `+X` normal with depth
/// `r_a + r_b`; they never produce a NaN because the offset is only divided by
/// its own length when that length is a real distance.
///
/// # Errors
///
/// Only shape and centre validation can fail; the kernel itself is total.
pub fn sphere_sphere_contacts(
    a: &SdfPairSphere,
    b: &SdfPairSphere,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(if sphere_key(a) <= sphere_key(b) {
        sphere_sphere_ordered(a, b)
    } else {
        sphere_sphere_ordered(b, a).reversed()
    })
}

/// Capsule vs sphere contact manifold; the normal points from the capsule to
/// the sphere and `point_a` is the witness on the capsule.
///
/// The sphere centre is clamped onto the segment, which covers both the side
/// wall (clamped parameter strictly inside) and the caps (clamped parameter at
/// an end) with one formula.
///
/// # Errors
///
/// Only shape, centre and basis validation can fail.
pub fn capsule_sphere_contacts(
    capsule: &SdfPairCapsule,
    sphere: &SdfPairSphere,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(capsule_sphere_kernel(capsule, sphere))
}

/// Sphere vs capsule contact manifold; the normal points from the sphere to the
/// capsule and `point_a` is the witness on the sphere.
///
/// # Errors
///
/// Only shape, centre and basis validation can fail.
pub fn sphere_capsule_contacts(
    sphere: &SdfPairSphere,
    capsule: &SdfPairCapsule,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(capsule_sphere_kernel(capsule, sphere).reversed())
}

/// Box vs capsule contact manifold; the normal points from the box to the
/// capsule and `point_a` is the witness on the box.
///
/// The capsule's segment is transformed into the box frame and the closest
/// approach between that segment and the axis-aligned box decides the branch:
/// a segment strictly outside the box yields one point, or two when the whole
/// segment lies flat against the closest feature; a segment that enters the box
/// yields the deepest face of the box plus the sweep radius.
///
/// # Errors
///
/// Only shape, centre and basis validation can fail.
pub fn box_capsule_contacts(
    shape: &SdfPairBox,
    capsule: &SdfPairCapsule,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(box_capsule_kernel(shape, capsule))
}

/// Capsule vs box contact manifold; the normal points from the capsule to the
/// box and `point_a` is the witness on the capsule.
///
/// # Errors
///
/// Only shape, centre and basis validation can fail.
pub fn capsule_box_contacts(
    capsule: &SdfPairCapsule,
    shape: &SdfPairBox,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(box_capsule_kernel(shape, capsule).reversed())
}

/// Capsule vs capsule contact manifold; the normal points from `a` to `b`.
///
/// The closest points of the two segments are found with the shared
/// clamped-segment solve, so parallel, perpendicular and crossing segments need
/// no special cases beyond the degenerate normal rule documented on the module.
///
/// # Errors
///
/// Only shape, centre and basis validation can fail.
pub fn capsule_capsule_contacts(
    a: &SdfPairCapsule,
    b: &SdfPairCapsule,
) -> Result<SdfPairManifold, SdfPairContactError> {
    Ok(if capsule_key(a) <= capsule_key(b) {
        capsule_capsule_ordered(a, b)
    } else {
        capsule_capsule_ordered(b, a).reversed()
    })
}

/// Canonical ordering key of a placed sphere.
fn sphere_key(sphere: &SdfPairSphere) -> ([i64; 3], u32) {
    (sphere.center_um(), sphere.radius_mm())
}

/// Canonical ordering key of a placed capsule.
fn capsule_key(capsule: &SdfPairCapsule) -> ([i64; 3], u32, u32, [[i32; 3]; 3]) {
    (
        capsule.center_um(),
        capsule.half_segment_mm(),
        capsule.radius_mm(),
        capsule.basis().columns(),
    )
}

/// Sphere vs sphere kernel for the already canonically ordered pair.
fn sphere_sphere_ordered(lo: &SdfPairSphere, hi: &SdfPairSphere) -> SdfPairManifold {
    let offset = um_offset(lo.center_um(), hi.center_um());
    let distance = dot3(offset, offset).sqrt();
    let radii = (lo.radius_um() + hi.radius_um()) as f64;
    let penetration = radii - distance;
    if !is_penetrating(penetration) {
        return SdfPairManifold::empty(SdfPairContactKind::SphereSphere);
    }
    let normal = unit3(offset, [1.0, 0.0, 0.0]);
    let below = um_f64(lo.center_um());
    let above = um_f64(hi.center_um());
    let radius_lo = lo.radius_um() as f64;
    let radius_hi = hi.radius_um() as f64;
    let point = pair_point(
        [
            below[0] + normal[0] * radius_lo,
            below[1] + normal[1] * radius_lo,
            below[2] + normal[2] * radius_lo,
        ],
        [
            above[0] - normal[0] * radius_hi,
            above[1] - normal[1] * radius_hi,
            above[2] - normal[2] * radius_hi,
        ],
        penetration,
    );
    SdfPairManifold::single(normal, point, SdfPairContactKind::SphereSphere)
}

/// Capsule vs sphere kernel; the normal points from the capsule to the sphere.
fn capsule_sphere_kernel(capsule: &SdfPairCapsule, sphere: &SdfPairSphere) -> SdfPairManifold {
    let axis = capsule.axis_f64();
    let center = um_f64(capsule.center_um());
    let target = um_f64(sphere.center_um());
    let half_segment = capsule.half_segment_um() as f64;
    let along = dot3(sub3(target, center), axis).clamp(-half_segment, half_segment);
    let on_axis = [
        center[0] + axis[0] * along,
        center[1] + axis[1] * along,
        center[2] + axis[2] * along,
    ];
    let radial = sub3(target, on_axis);
    let distance = dot3(radial, radial).sqrt();
    let penetration = (capsule.radius_um() + sphere.radius_um()) as f64 - distance;
    if !is_penetrating(penetration) {
        return SdfPairManifold::empty(SdfPairContactKind::CapsuleSphere);
    }
    let normal = unit3(radial, capsule.radial_f64());
    let radius_capsule = capsule.radius_um() as f64;
    let radius_sphere = sphere.radius_um() as f64;
    let point = pair_point(
        [
            on_axis[0] + normal[0] * radius_capsule,
            on_axis[1] + normal[1] * radius_capsule,
            on_axis[2] + normal[2] * radius_capsule,
        ],
        [
            target[0] - normal[0] * radius_sphere,
            target[1] - normal[1] * radius_sphere,
            target[2] - normal[2] * radius_sphere,
        ],
        penetration,
    );
    SdfPairManifold::single(normal, point, SdfPairContactKind::CapsuleSphere)
}

/// The capsule expressed in the box frame, plus the two lengths that the
/// capsule-box branches share.
struct CapsuleInBox {
    local_center: [f64; 3],
    local_axis: [f64; 3],
    half_extents: [f64; 3],
    half_segment: f64,
    radius: f64,
}

/// Box vs capsule kernel; the normal points from the box to the capsule.
fn box_capsule_kernel(shape: &SdfPairBox, capsule: &SdfPairCapsule) -> SdfPairManifold {
    let half = shape.half_extents_um();
    let half_extents = [half[0] as f64, half[1] as f64, half[2] as f64];
    let offset = um_offset(shape.center_um(), capsule.center_um());
    let frame = CapsuleInBox {
        local_center: shape.basis().inverse_rotate(offset),
        local_axis: unit3(
            shape.basis().inverse_rotate(capsule.axis_f64()),
            [1.0, 0.0, 0.0],
        ),
        half_extents,
        half_segment: capsule.half_segment_um() as f64,
        radius: capsule.radius_um() as f64,
    };
    let closest = segment_box_closest(
        frame.local_center,
        frame.local_axis,
        frame.half_segment,
        frame.half_extents,
    );
    if closest.distance == 0.0 {
        return box_capsule_interior(shape, &frame);
    }
    box_capsule_exterior(shape, &frame, closest)
}

/// Segment strictly outside the box: closest-feature normal, one or two points.
fn box_capsule_exterior(
    shape: &SdfPairBox,
    frame: &CapsuleInBox,
    closest: SegmentBoxClosest,
) -> SdfPairManifold {
    let on_axis = [
        frame.local_center[0] + frame.local_axis[0] * closest.parameter,
        frame.local_center[1] + frame.local_axis[1] * closest.parameter,
        frame.local_center[2] + frame.local_axis[2] * closest.parameter,
    ];
    let box_local = [
        on_axis[0].clamp(-frame.half_extents[0], frame.half_extents[0]),
        on_axis[1].clamp(-frame.half_extents[1], frame.half_extents[1]),
        on_axis[2].clamp(-frame.half_extents[2], frame.half_extents[2]),
    ];
    let offset = sub3(on_axis, box_local);
    let distance = dot3(offset, offset).sqrt();
    let penetration = frame.radius - distance;
    if !is_penetrating(penetration) {
        return SdfPairManifold::empty(SdfPairContactKind::CapsuleFace);
    }
    let normal_local = unit3(offset, [0.0, 1.0, 0.0]);
    let clamped_axes = [offset[0] != 0.0, offset[1] != 0.0, offset[2] != 0.0]
        .iter()
        .filter(|outside| **outside)
        .count();
    let kind = match clamped_axes {
        0 | 1 => SdfPairContactKind::CapsuleFace,
        2 => SdfPairContactKind::CapsuleEdge,
        _ => SdfPairContactKind::CapsuleCorner,
    };
    let normal = unit3(shape.basis().rotate(normal_local), [0.0, 1.0, 0.0]);
    if let Some(flat) = box_capsule_flat(shape, frame, normal_local, distance, normal) {
        return flat;
    }
    let capsule_local = [
        on_axis[0] - normal_local[0] * frame.radius,
        on_axis[1] - normal_local[1] * frame.radius,
        on_axis[2] - normal_local[2] * frame.radius,
    ];
    let point = pair_point(
        box_to_world(shape, box_local),
        box_to_world(shape, capsule_local),
        penetration,
    );
    SdfPairManifold::single(normal, point, kind)
}

/// Both segment endpoints against the closest box feature: a segment lying flat
/// on a face or along an edge yields the two-point manifold a solver needs to
/// resist tipping, a segment that only grazes at one end stays a single point.
///
/// The squared distance is convex along the segment, so two endpoints that both
/// sit at the minimum distance prove the whole segment does; that is exactly the
/// condition checked here, with the contact tolerance as the slack.
fn box_capsule_flat(
    shape: &SdfPairBox,
    frame: &CapsuleInBox,
    normal_local: [f64; 3],
    minimum: f64,
    normal: [f64; 3],
) -> Option<SdfPairManifold> {
    // A zero half segment collapses the pair onto one point: two identical
    // contacts would double the solver impulse at the same witness, so the
    // single-point path below handles the sphere degeneration instead.
    if frame.half_segment == 0.0 {
        return None;
    }
    let tolerance = SDF_PAIR_TOLERANCE_UM as f64;
    let mut box_points = [[0.0f64; 3]; 2];
    let mut capsule_points = [[0.0f64; 3]; 2];
    let mut penetrations = [0.0f64; 2];
    for (slot, sign) in [-1.0f64, 1.0].into_iter().enumerate() {
        let parameter = sign * frame.half_segment;
        let on_axis = [
            frame.local_center[0] + frame.local_axis[0] * parameter,
            frame.local_center[1] + frame.local_axis[1] * parameter,
            frame.local_center[2] + frame.local_axis[2] * parameter,
        ];
        let box_local = [
            on_axis[0].clamp(-frame.half_extents[0], frame.half_extents[0]),
            on_axis[1].clamp(-frame.half_extents[1], frame.half_extents[1]),
            on_axis[2].clamp(-frame.half_extents[2], frame.half_extents[2]),
        ];
        let offset = sub3(on_axis, box_local);
        let distance = dot3(offset, offset).sqrt();
        if distance == 0.0 || (distance - minimum).abs() > tolerance {
            return None;
        }
        let direction = [
            offset[0] / distance,
            offset[1] / distance,
            offset[2] / distance,
        ];
        if dot3(direction, normal_local) < 0.9999 {
            return None;
        }
        let penetration = frame.radius - distance;
        if !is_penetrating(penetration) {
            return None;
        }
        box_points[slot] = box_to_world(shape, box_local);
        capsule_points[slot] = box_to_world(
            shape,
            [
                on_axis[0] - normal_local[0] * frame.radius,
                on_axis[1] - normal_local[1] * frame.radius,
                on_axis[2] - normal_local[2] * frame.radius,
            ],
        );
        penetrations[slot] = penetration;
    }
    let first = pair_point(box_points[0], capsule_points[0], penetrations[0]);
    let second = pair_point(box_points[1], capsule_points[1], penetrations[1]);
    Some(SdfPairManifold::pair(
        normal,
        first,
        second,
        SdfPairContactKind::CapsuleFace,
    ))
}

/// Segment entering the box: the deepest face of the box plus the sweep radius.
///
/// Every face contributes `half_extent - extremal coordinate` as the travel
/// needed to push the segment out of that slab; the minimum over the six faces
/// plus the radius is the penetration, and the winning face is the normal.
fn box_capsule_interior(shape: &SdfPairBox, frame: &CapsuleInBox) -> SdfPairManifold {
    // The segment is inside the closed box, so the shortest way out is the
    // nearest face; the depth is that clearance plus the radius, exactly as the
    // box-vs-sphere interior branch defines it. A segment that only touches a
    // face has zero clearance and reports nothing unless it has a radius.
    let mut best_depth = f64::INFINITY;
    let mut face = 0usize;
    let mut sign = 1.0f64;
    for axis in 0..3 {
        let reach = frame.half_segment * frame.local_axis[axis].abs();
        let toward_positive = frame.half_extents[axis] - (frame.local_center[axis] + reach);
        let toward_negative = frame.half_extents[axis] + (frame.local_center[axis] - reach);
        if toward_positive < best_depth {
            best_depth = toward_positive;
            face = axis;
            sign = 1.0;
        }
        if toward_negative < best_depth {
            best_depth = toward_negative;
            face = axis;
            sign = -1.0;
        }
    }
    // A clear segment (`best_depth >= 0`) escapes through the nearest face, so
    // the overlap is that clearance plus the radius, exactly as the box-vs-sphere
    // interior branch defines it. A segment that already leaves the box has a
    // negative clearance and reports how far it pokes past that face, which is
    // the only depth a zero-radius segment can carry.
    let penetration = if best_depth >= 0.0 {
        best_depth + frame.radius
    } else {
        frame.radius - best_depth
    };
    if !is_penetrating(penetration) {
        return SdfPairManifold::empty(SdfPairContactKind::CapsuleInterior);
    }
    let parameter = if frame.local_axis[face] == 0.0 {
        0.0
    } else {
        frame.half_segment * frame.local_axis[face].signum() * sign
    };
    let on_axis = [
        frame.local_center[0] + frame.local_axis[0] * parameter,
        frame.local_center[1] + frame.local_axis[1] * parameter,
        frame.local_center[2] + frame.local_axis[2] * parameter,
    ];
    let mut normal_local = [0.0f64; 3];
    normal_local[face] = sign;
    let mut box_local = on_axis;
    box_local[face] = sign * frame.half_extents[face];
    let capsule_local = [
        box_local[0] - normal_local[0] * penetration,
        box_local[1] - normal_local[1] * penetration,
        box_local[2] - normal_local[2] * penetration,
    ];
    let normal = unit3(shape.basis().rotate(normal_local), [0.0, 1.0, 0.0]);
    let point = pair_point(
        box_to_world(shape, box_local),
        box_to_world(shape, capsule_local),
        penetration,
    );
    SdfPairManifold::single(normal, point, SdfPairContactKind::CapsuleInterior)
}

/// Capsule vs capsule kernel for the already canonically ordered pair.
fn capsule_capsule_ordered(lo: &SdfPairCapsule, hi: &SdfPairCapsule) -> SdfPairManifold {
    let axis_lo = lo.axis_f64();
    let axis_hi = hi.axis_f64();
    let (on_lo, on_hi) = closest_points_on_segments(
        um_f64(lo.center_um()),
        axis_lo,
        lo.half_segment_um() as f64,
        um_f64(hi.center_um()),
        axis_hi,
        hi.half_segment_um() as f64,
    );
    let offset = sub3(on_hi, on_lo);
    let distance = dot3(offset, offset).sqrt();
    let penetration = (lo.radius_um() + hi.radius_um()) as f64 - distance;
    if !is_penetrating(penetration) {
        return SdfPairManifold::empty(SdfPairContactKind::CapsuleCapsule);
    }
    let centers = um_offset(lo.center_um(), hi.center_um());
    let normal = if distance > COINCIDENT_UM {
        unit3(offset, lo.radial_f64())
    } else {
        let cross = cross3(axis_lo, axis_hi);
        let sine = dot3(cross, cross).sqrt();
        if sine > MIN_CROSS_SINE {
            let candidate = [cross[0] / sine, cross[1] / sine, cross[2] / sine];
            if dot3(candidate, centers) < 0.0 {
                negate3(candidate)
            } else {
                candidate
            }
        } else {
            let radial = lo.radial_f64();
            if dot3(radial, centers) < 0.0 {
                negate3(radial)
            } else {
                radial
            }
        }
    };
    let radius_lo = lo.radius_um() as f64;
    let radius_hi = hi.radius_um() as f64;
    let point = pair_point(
        [
            on_lo[0] + normal[0] * radius_lo,
            on_lo[1] + normal[1] * radius_lo,
            on_lo[2] + normal[2] * radius_lo,
        ],
        [
            on_hi[0] - normal[0] * radius_hi,
            on_hi[1] - normal[1] * radius_hi,
            on_hi[2] - normal[2] * radius_hi,
        ],
        penetration,
    );
    SdfPairManifold::single(normal, point, SdfPairContactKind::CapsuleCapsule)
}

/// Whether a penetration depth is a real, usable number.
///
/// NaN fails the check, so an arithmetic accident becomes "no contact" instead
/// of a manifold that the contact cache would reject downstream.
fn is_penetrating(penetration: f64) -> bool {
    penetration.is_finite() && penetration > 0.0
}

/// Builds one contact point from absolute micrometre witnesses.
fn pair_point(point_a_um: [f64; 3], point_b_um: [f64; 3], penetration_um: f64) -> SdfPairPoint {
    SdfPairPoint {
        point_a_m: from_um([
            quantise_um(point_a_um[0]),
            quantise_um(point_a_um[1]),
            quantise_um(point_a_um[2]),
        ]),
        point_b_m: from_um([
            quantise_um(point_b_um[0]),
            quantise_um(point_b_um[1]),
            quantise_um(point_b_um[2]),
        ]),
        penetration_m: penetration_um / SDF_PAIR_UM_PER_M as f64,
    }
}

/// Maps a point in the box frame to absolute micrometres.
fn box_to_world(shape: &SdfPairBox, local: [f64; 3]) -> [f64; 3] {
    let rotated = shape.basis().rotate(local);
    let center = um_f64(shape.center_um());
    add3(center, rotated)
}

/// Normalises a vector, falling back to `fallback` below the coincidence bound.
///
/// `fallback` must be a unit vector perpendicular to nothing in particular; the
/// kernels pass a documented deterministic direction so a degenerate overlap
/// still produces a replayable normal instead of a NaN.
fn unit3(vector: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let length = dot3(vector, vector).sqrt();
    if length > COINCIDENT_UM && length.is_finite() {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        fallback
    }
}

/// Converts an integer micrometre triple into `f64` micrometres.
fn um_f64(point: [i64; 3]) -> [f64; 3] {
    [point[0] as f64, point[1] as f64, point[2] as f64]
}

/// Difference `to - from` in `f64` micrometres.
fn um_offset(from: [i64; 3], to: [i64; 3]) -> [f64; 3] {
    [
        (to[0] - from[0]) as f64,
        (to[1] - from[1]) as f64,
        (to[2] - from[2]) as f64,
    ]
}

/// Vector difference in `f64` micrometres.
fn sub3(first: [f64; 3], second: [f64; 3]) -> [f64; 3] {
    [
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    ]
}

/// Vector sum in `f64` micrometres.
fn add3(first: [f64; 3], second: [f64; 3]) -> [f64; 3] {
    [
        first[0] + second[0],
        first[1] + second[1],
        first[2] + second[2],
    ]
}

/// Vector negation.
fn negate3(vector: [f64; 3]) -> [f64; 3] {
    [-vector[0], -vector[1], -vector[2]]
}

/// Cross product of two vectors.
fn cross3(first: [f64; 3], second: [f64; 3]) -> [f64; 3] {
    [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
}
