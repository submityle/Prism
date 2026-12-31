//! `CPU` twin of the resident narrow phase, with the capsule kernels this
//! milestone adds.
//!
//! The resident kernels live in `shaders/resident_rigid_step.wgsl` and the crate
//! already ships standalone `CPU` twins for the individual narrow phases
//! ([`capsule_capsule_manifold`](crate::narrowphase::cpu_capsule_capsule_manifold)
//! and friends). What the resident world needs on top of those is the *resident*
//! convention, which differs from the standalone twins in exactly two ways:
//!
//! * the shared normal points from body `b` toward body `a` (the standalone
//!   twins point from their own `a` toward their own `b`), because the resident
//!   solver reads the normal as "push `a` along it";
//! * the corners are ordered **deepest first**, with a `1e-5 * (radius + extent)`
//!   tie-break tolerance so a near-flat pair keeps a stable point identity and
//!   the warm start keeps attaching its carried impulse to the same corner.
//!
//! [`resident_manifold`] is that projection for every pair the resident world
//! accepts: the four capsule pairs are computed here operation for operation
//! against the resident kernels, and the pairs that predate the capsule dispatch
//! delegate to the existing twins and are then re-ordered and flipped here.
//!
//! The parity test (`tests/resident_rigid_capsule_parity.rs`) drives this twin
//! and the device world side by side over hundreds of frames, which is what
//! makes a divergence a test failure rather than a code-review question.

use glam::{Quat, Vec3};

use crate::narrowphase::{
    cpu_obb_halfspace_manifold, cpu_obb_narrowphase, cpu_obb_obb_manifold, Obb, ObbObbPair,
    ObbPlanePair, Plane, SphereObbPair,
};

use super::scene::{ResidentBody, ResidentShape};

/// Squared length below which a capsule segment collapses to a point (a sphere).
const SEGMENT_EPS2: f32 = 1.0e-12;

/// Squared distance below which two closest points count as coincident.
const COINCIDENT_EPS2: f32 = 1.0e-12;

/// `sin^2` of the angle below which two capsule axes count as parallel.
const PARALLEL_SIN2: f32 = 1.2e-3;

/// Axis-overlap length below which the two-capsule overlap is a single point.
const OVERLAP_EPS: f32 = 1.0e-6;

/// Squared distance below which two manifold corners coincide.
const SEP_EPS2: f32 = 1.0e-12;

/// Direction-squared below which a box slab is treated as parallel to the
/// segment.
const AXIS_EPS2: f32 = 1.0e-12;

/// Squared distance below which a closest axis point counts as inside the box.
const INSIDE_EPS2: f32 = 1.0e-12;

/// Clip-parameter span below which the retained segment is a single point.
const CLIP_T_EPS: f32 = 1.0e-9;

/// The largest number of corners a resident manifold carries.
const MAX_POINTS: usize = 4;

/// One `CPU`-side contact manifold in the resident convention.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentManifold {
    /// Unit normal pointing from body `b` toward body `a`.
    pub normal: Vec3,
    /// Live corners as `(world position, penetration depth)`, deepest first.
    pub points: Vec<(Vec3, f32)>,
}

impl ResidentManifold {
    /// Assembles a manifold, keeping at most [`MAX_POINTS`] corners.
    fn new(normal: Vec3, mut points: Vec<(Vec3, f32)>) -> ResidentManifold {
        points.truncate(MAX_POINTS);
        ResidentManifold { normal, points }
    }

    /// The number of live corners.
    #[must_use]
    pub fn count(&self) -> usize {
        self.points.len()
    }
}

/// A capsule segment in world space.
struct Segment {
    /// World-space endpoint `a`.
    start: Vec3,
    /// World-space endpoint `b`.
    end: Vec3,
    /// Capsule radius.
    radius: f32,
}

/// The capsule of `body`, in world space.
fn segment_of(body: &ResidentBody) -> Segment {
    let ResidentShape::Capsule { a, b, radius } = body.shape else {
        panic!("expected a capsule, found {:?}", body.shape);
    };
    Segment {
        start: body.position + body.orientation * a,
        end: body.position + body.orientation * b,
        radius,
    }
}

/// The box half extents of `body`.
fn half_extents_of(body: &ResidentBody) -> Vec3 {
    match body.shape {
        ResidentShape::Box { half_extents } => half_extents,
        other => panic!("expected a box, found {other:?}"),
    }
}

/// The plane of `body` as its `(unit normal, offset)`.
fn plane_of(body: &ResidentBody) -> (Vec3, f32) {
    match body.shape {
        ResidentShape::Halfspace { normal, offset } => (normal, offset),
        other => panic!("expected a halfspace, found {other:?}"),
    }
}

/// The radius of a spherical `body`.
fn radius_of(body: &ResidentBody) -> f32 {
    match body.shape {
        ResidentShape::Sphere { radius } => radius,
        other => panic!("expected a sphere, found {other:?}"),
    }
}

/// Sorts corners deepest first, keeping near-ties in generation order.
fn sort_deepest_first(points: &mut [(Vec3, f32)], tie: f32) {
    let mut index = points.len();
    while index > 1 {
        index -= 1;
        if points[index - 1].1 + tie < points[index].1 {
            points.swap(index - 1, index);
        } else {
            // The prefix is already sorted, so a stable single pass from the
            // tail is enough for the two- and four-corner cases.
            continue;
        }
    }
}

/// `v` expressed in the frame whose axes are `axes`, relative to `origin`.
fn to_local(v: Vec3, axes: [Vec3; 3]) -> Vec3 {
    Vec3::new(v.dot(axes[0]), v.dot(axes[1]), v.dot(axes[2]))
}

/// The inverse of [`to_local`]: a local vector back in world space.
fn to_world(v: Vec3, axes: [Vec3; 3]) -> Vec3 {
    axes[0] * v.x + axes[1] * v.y + axes[2] * v.z
}

/// Component `axis` (`0..=2`) of `v`.
fn component(v: Vec3, axis: usize) -> f32 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Replaces component `axis` (`0..=2`) of `v` with `value`.
fn set_component(v: &mut Vec3, axis: usize, value: f32) {
    match axis {
        0 => v.x = value,
        1 => v.y = value,
        _ => v.z = value,
    }
}

/// Closest point to `point` on the segment `start`..`end`.
fn closest_on_segment(point: Vec3, start: Vec3, end: Vec3) -> Vec3 {
    let span = end - start;
    let length2 = span.length_squared();
    if length2 <= SEGMENT_EPS2 {
        return start;
    }
    start + span * ((point - start).dot(span) / length2).clamp(0.0, 1.0)
}

/// Closest point pair between two segments, clamped Ericson routine.
fn closest_pt_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    let s: f32;
    let t: f32;
    if a <= SEGMENT_EPS2 && e <= SEGMENT_EPS2 {
        s = 0.0;
        t = 0.0;
    } else if a <= SEGMENT_EPS2 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= SEGMENT_EPS2 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denominator = a * e - b * b;
            let s0 = if denominator > SEGMENT_EPS2 {
                ((b * f - c * e) / denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t0 > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            } else {
                t = t0;
                s = s0;
            }
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Capsule against sphere: `(normal capsule -> sphere, point, depth)`.
fn capsule_sphere_contact(
    capsule: &Segment,
    center: Vec3,
    sphere_radius: f32,
) -> Option<(Vec3, Vec3, f32)> {
    let closest = closest_on_segment(center, capsule.start, capsule.end);
    let delta = center - closest;
    let distance2 = delta.length_squared();
    let sum_radius = sphere_radius + capsule.radius;
    if distance2 >= sum_radius * sum_radius {
        return None;
    }
    let (normal, distance) = if distance2 > COINCIDENT_EPS2 {
        let distance = distance2.sqrt();
        (delta / distance, distance)
    } else {
        (Vec3::X, 0.0)
    };
    let depth = sum_radius - distance;
    let point = center - normal * (sphere_radius - depth * 0.5);
    Some((normal, point, depth))
}

/// Capsule against capsule: `(normal a -> b, point, depth)`.
fn capsule_capsule_contact(a: &Segment, b: &Segment) -> Option<(Vec3, Vec3, f32)> {
    let (ca, cb) = closest_pt_segment_segment(a.start, a.end, b.start, b.end);
    let delta = cb - ca;
    let distance2 = delta.length_squared();
    let sum_radius = a.radius + b.radius;
    if distance2 >= sum_radius * sum_radius {
        return None;
    }
    let (normal, distance) = if distance2 > COINCIDENT_EPS2 {
        let distance = distance2.sqrt();
        (delta / distance, distance)
    } else {
        (Vec3::X, 0.0)
    };
    let depth = sum_radius - distance;
    let point = ca + normal * (a.radius - depth * 0.5);
    Some((normal, point, depth))
}

/// The corners of a capsule lying in a halfspace, in axis order.
fn capsule_halfspace_points(capsule: &Segment, normal: Vec3, offset: f32) -> Vec<(Vec3, f32)> {
    let span = capsule.end - capsule.start;
    let degenerate = span.length_squared() <= SEGMENT_EPS2;
    let mut points = Vec::with_capacity(2);
    for end in 0..2 {
        if end == 1 && degenerate {
            break;
        }
        let endpoint = if end == 0 { capsule.start } else { capsule.end };
        let below = endpoint.dot(normal) - offset;
        let depth = capsule.radius - below;
        if depth <= 0.0 {
            continue;
        }
        points.push((endpoint - normal * below, depth));
    }
    let tie = 1.0e-5 * (1.0_f32).max(capsule.radius + span.length());
    sort_deepest_first(&mut points, tie);
    points
}

/// Squared distance from `a + d * t` to the box with half extents `half`.
fn segment_box_distance2(a: Vec3, d: Vec3, t: f32, half: Vec3) -> f32 {
    let point = a + d * t;
    let excess = point - point.clamp(-half, half);
    excess.length_squared()
}

/// The two slab crossings of one axis, clamped to the segment.
fn segment_box_crossings(origin: f32, direction: f32, extent: f32) -> [f32; 2] {
    if direction * direction <= AXIS_EPS2 {
        return [0.0, 0.0];
    }
    let inverse = 1.0 / direction;
    [
        ((extent - origin) * inverse).clamp(0.0, 1.0),
        ((-extent - origin) * inverse).clamp(0.0, 1.0),
    ]
}

/// Selection sort of the eight break parameters.
fn segment_box_sort(values: [f32; 8]) -> [f32; 8] {
    let mut sorted = values;
    for i in 0..8 {
        let mut smallest = i;
        for j in (i + 1)..8 {
            if sorted[j] < sorted[smallest] {
                smallest = j;
            }
        }
        sorted.swap(i, smallest);
    }
    sorted
}

/// Stationary point of the squared distance on one piece of the segment.
fn segment_box_piece_vertex(a: Vec3, d: Vec3, half: Vec3, low: f32, high: f32, mid: f32) -> f32 {
    let point = a + d * mid;
    let mut alpha = 0.0;
    let mut half_beta = 0.0;
    for axis in 0..3 {
        let coordinate = component(point, axis);
        let extent = component(half, axis);
        let offset = if coordinate > extent {
            component(a, axis) - extent
        } else if coordinate < -extent {
            component(a, axis) + extent
        } else {
            continue;
        };
        let direction = component(d, axis);
        alpha += direction * direction;
        half_beta += direction * offset;
    }
    if alpha <= AXIS_EPS2 {
        return low;
    }
    (-half_beta / alpha).clamp(low, high)
}

/// Parameter of the point on the segment `a`..`b` closest to the box, both in
/// the box frame. A candidate updates the best only on a strict improvement.
fn segment_box_closest_t(a: Vec3, b: Vec3, half: Vec3) -> f32 {
    let d = b - a;
    let cx = segment_box_crossings(a.x, d.x, half.x);
    let cy = segment_box_crossings(a.y, d.y, half.y);
    let cz = segment_box_crossings(a.z, d.z, half.z);
    let breaks = segment_box_sort([0.0, 1.0, cx[0], cx[1], cy[0], cy[1], cz[0], cz[1]]);
    let mut best_t = breaks[0];
    let mut best_distance2 = segment_box_distance2(a, d, best_t, half);
    for index in 1..8 {
        let low = breaks[index - 1];
        let high = breaks[index];
        let distance2_high = segment_box_distance2(a, d, high, half);
        if distance2_high < best_distance2 {
            best_distance2 = distance2_high;
            best_t = high;
        }
        if high > low {
            let vertex = segment_box_piece_vertex(a, d, half, low, high, 0.5 * (low + high));
            let distance2_vertex = segment_box_distance2(a, d, vertex, half);
            if distance2_vertex < best_distance2 {
                best_distance2 = distance2_vertex;
                best_t = vertex;
            }
        }
    }
    best_t
}

/// Capsule against box: `(normal box -> capsule, point, depth)`.
fn capsule_box_contact(
    capsule: &Segment,
    center: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
) -> Option<(Vec3, Vec3, f32)> {
    let local_start = to_local(capsule.start - center, axes);
    let local_end = to_local(capsule.end - center, axes);
    let t = segment_box_closest_t(local_start, local_end, half);
    let axis_point = local_start + (local_end - local_start) * t;
    let nearest = axis_point.clamp(-half, half);
    let diff = axis_point - nearest;
    let distance2 = diff.length_squared();
    let radius = capsule.radius;
    if distance2 > INSIDE_EPS2 {
        let distance = distance2.sqrt();
        if distance >= radius {
            return None;
        }
        let direction = diff / distance;
        return Some((
            to_world(direction, axes),
            center + to_world(nearest, axes),
            radius - distance,
        ));
    }
    // The closest axis point is inside the box: exit through the least
    // penetrated face.
    let excess = half - axis_point.abs();
    let mut axis = 0;
    let mut least = excess.x;
    if excess.y < least {
        least = excess.y;
        axis = 1;
    }
    if excess.z < least {
        least = excess.z;
        axis = 2;
    }
    let sign = if component(axis_point, axis) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let mut direction = Vec3::ZERO;
    set_component(&mut direction, axis, sign);
    let mut point = axis_point;
    set_component(&mut point, axis, sign * component(half, axis));
    Some((
        to_world(direction, axes),
        center + to_world(point, axes),
        radius + least,
    ))
}

/// Clip the segment against the rectangle `|u| <= half_u`, `|v| <= half_v`.
fn clip_segment_to_rect(
    p0u: f32,
    p0v: f32,
    p1u: f32,
    p1v: f32,
    half_u: f32,
    half_v: f32,
) -> Option<(f32, f32)> {
    let du = p1u - p0u;
    let dv = p1v - p0v;
    let edges = [
        (-du, p0u + half_u),
        (du, half_u - p0u),
        (-dv, p0v + half_v),
        (dv, half_v - p0v),
    ];
    let mut enter = 0.0_f32;
    let mut leave = 1.0_f32;
    for (p, q) in edges {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            let t = q / p;
            if t > leave {
                return None;
            }
            if t > enter {
                enter = t;
            }
        } else {
            let t = q / p;
            if t < enter {
                return None;
            }
            if t < leave {
                leave = t;
            }
        }
    }
    Some((enter, leave))
}

/// The two-point capsule/box manifold, normal from the box toward the capsule.
fn capsule_box_points(
    capsule: &Segment,
    center: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
) -> Option<(Vec3, Vec<(Vec3, f32)>)> {
    let (contact_normal, contact_point, contact_depth) =
        capsule_box_contact(capsule, center, axes, half)?;
    let local_start = to_local(capsule.start - center, axes);
    let local_end = to_local(capsule.end - center, axes);
    let box_normal = to_local(contact_normal, axes);
    let mut axis = 0;
    let mut best = box_normal.x.abs();
    if box_normal.y.abs() > best {
        best = box_normal.y.abs();
        axis = 1;
    }
    if box_normal.z.abs() > best {
        axis = 2;
    }
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let sign = if component(box_normal, axis) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let Some((enter, leave)) = clip_segment_to_rect(
        component(local_start, u),
        component(local_start, v),
        component(local_end, u),
        component(local_end, v),
        component(half, u),
        component(half, v),
    ) else {
        return Some((contact_normal, vec![(contact_point, contact_depth)]));
    };
    if leave - enter <= CLIP_T_EPS {
        return Some((contact_normal, vec![(contact_point, contact_depth)]));
    }
    let mut face_axis = axes[0];
    if axis == 1 {
        face_axis = axes[1];
    } else if axis == 2 {
        face_axis = axes[2];
    }
    let face = sign * component(half, axis);
    let span = local_end - local_start;
    let mut points = Vec::with_capacity(2);
    for end in 0..2 {
        let t = if end == 0 { enter } else { leave };
        let axis_point = local_start + span * t;
        let above = sign * component(axis_point, axis) - component(half, axis);
        let depth = capsule.radius - above;
        if depth <= 0.0 {
            continue;
        }
        let mut point = axis_point;
        set_component(&mut point, axis, face);
        points.push((center + to_world(point, axes), depth));
    }
    if points.len() < 2 {
        return Some((contact_normal, vec![(contact_point, contact_depth)]));
    }
    let separation = points[1].0 - points[0].0;
    if separation.length_squared() <= SEP_EPS2 {
        return Some((contact_normal, vec![(contact_point, contact_depth)]));
    }
    let tie = 1.0e-5 * (1.0_f32).max(capsule.radius + component(half, axis).abs());
    sort_deepest_first(&mut points, tie);
    Some((face_axis * sign, points))
}

/// The two-point capsule/capsule manifold, normal from capsule `a` toward `b`.
fn capsule_capsule_points(a: &Segment, b: &Segment) -> Option<(Vec3, Vec<(Vec3, f32)>)> {
    let (contact_normal, contact_point, contact_depth) = capsule_capsule_contact(a, b)?;
    let single = vec![(contact_point, contact_depth)];
    let da = a.end - a.start;
    let db = b.end - b.start;
    let length_a2 = da.length_squared();
    let length_b2 = db.length_squared();
    if length_a2 <= SEGMENT_EPS2 || length_b2 <= SEGMENT_EPS2 {
        return Some((contact_normal, single));
    }
    let perpendicular = da.cross(db);
    if perpendicular.length_squared() > PARALLEL_SIN2 * length_a2 * length_b2 {
        return Some((contact_normal, single));
    }
    let length_a = length_a2.sqrt();
    let length_b = length_b2.sqrt();
    let unit_a = da / length_a;
    let unit_b = db / length_b;
    let sb0 = (b.start - a.start).dot(unit_a);
    let sb1 = (b.end - a.start).dot(unit_a);
    let low = sb0.min(sb1).max(0.0);
    let high = sb0.max(sb1).min(length_a);
    if high - low <= OVERLAP_EPS {
        return Some((contact_normal, single));
    }
    let sum_radius = a.radius + b.radius;
    let mut points = Vec::with_capacity(2);
    for s in [low, high] {
        let on_a = a.start + unit_a * s;
        let on_b = b.start + unit_b * ((on_a - b.start).dot(unit_b)).clamp(0.0, length_b);
        let delta = on_b - on_a;
        let distance2 = delta.length_squared();
        let distance = if distance2 > COINCIDENT_EPS2 {
            distance2.sqrt()
        } else {
            0.0
        };
        let depth = sum_radius - distance;
        if depth <= 0.0 {
            continue;
        }
        points.push((on_a + contact_normal * (a.radius - depth * 0.5), depth));
    }
    if points.len() < 2 {
        return Some((contact_normal, single));
    }
    let separation = points[1].0 - points[0].0;
    if separation.length_squared() <= SEP_EPS2 {
        return Some((contact_normal, single));
    }
    let tie = 1.0e-5 * (1.0_f32).max(sum_radius + length_a);
    sort_deepest_first(&mut points, tie);
    Some((contact_normal, points))
}

/// Builds the resident-convention manifold for one body pair, or `None` when the
/// pair does not touch (or is the one unsupported kind combination).
#[must_use]
pub fn resident_manifold(a: &ResidentBody, b: &ResidentBody) -> Option<ResidentManifold> {
    match (&a.shape, &b.shape) {
        (ResidentShape::Sphere { .. }, ResidentShape::Sphere { .. }) => {
            let delta = a.position - b.position;
            let distance = delta.length();
            let radius = radius_of(a) + radius_of(b);
            if distance > radius || distance <= f32::EPSILON {
                return None;
            }
            let normal = delta / distance;
            let point =
                (a.position - normal * radius_of(a) + b.position + normal * radius_of(b)) * 0.5;
            Some(ResidentManifold::new(
                normal,
                vec![(point, radius - distance)],
            ))
        }
        (ResidentShape::Sphere { .. }, ResidentShape::Halfspace { .. }) => {
            let (plane_normal, offset) = plane_of(b);
            let below = a.position.dot(plane_normal) - offset;
            let depth = radius_of(a) - below;
            if depth <= 0.0 {
                return None;
            }
            Some(ResidentManifold::new(
                plane_normal,
                vec![(a.position - plane_normal * radius_of(a), depth)],
            ))
        }
        (
            ResidentShape::Halfspace { .. },
            ResidentShape::Sphere { .. }
            | ResidentShape::Capsule { .. }
            | ResidentShape::Box { .. },
        ) => {
            // The normal is reversed and the roles are exchanged, so the pair is
            // answered by the other shape's first branch with `b` and `a` swapped.
            resident_manifold(b, a)
        }
        (ResidentShape::Capsule { .. }, ResidentShape::Sphere { .. }) => {
            let capsule = segment_of(a);
            let (normal, point, depth) =
                capsule_sphere_contact(&capsule, b.position, radius_of(b))?;
            // The helper points from the capsule toward the sphere, which is
            // `a` toward `b` here: the resident normal is its reverse.
            Some(ResidentManifold::new(-normal, vec![(point, depth)]))
        }
        (ResidentShape::Sphere { .. }, ResidentShape::Capsule { .. }) => {
            let capsule = segment_of(b);
            let (normal, point, depth) =
                capsule_sphere_contact(&capsule, a.position, radius_of(a))?;
            Some(ResidentManifold::new(normal, vec![(point, depth)]))
        }
        (ResidentShape::Capsule { .. }, ResidentShape::Halfspace { .. }) => {
            let capsule = segment_of(a);
            let (plane_normal, offset) = plane_of(b);
            let points = capsule_halfspace_points(&capsule, plane_normal, offset);
            if points.is_empty() {
                return None;
            }
            Some(ResidentManifold::new(plane_normal, points))
        }

        (ResidentShape::Capsule { .. }, ResidentShape::Box { .. }) => {
            let capsule = segment_of(a);
            let (normal, points) = capsule_box_points(
                &capsule,
                b.position,
                box_axes(b.orientation),
                half_extents_of(b),
            )?;
            Some(ResidentManifold::new(normal, points))
        }
        (ResidentShape::Box { .. }, ResidentShape::Capsule { .. }) => {
            let capsule = segment_of(b);
            let (normal, points) = capsule_box_points(
                &capsule,
                a.position,
                box_axes(a.orientation),
                half_extents_of(a),
            )?;
            // Box toward capsule is `a` toward `b` here.
            Some(ResidentManifold::new(-normal, points))
        }
        (ResidentShape::Capsule { .. }, ResidentShape::Capsule { .. }) => {
            let (normal, points) = capsule_capsule_points(&segment_of(a), &segment_of(b))?;
            Some(ResidentManifold::new(-normal, points))
        }
        (ResidentShape::Box { .. }, ResidentShape::Halfspace { .. }) => {
            let obb = Obb::from_quat(a.position, a.orientation, half_extents_of(a));
            let (plane_normal, offset) = plane_of(b);
            let plane = Plane::new(plane_normal, offset);
            let pairs = [ObbPlanePair::new(0, 0)];
            let manifolds =
                cpu_obb_halfspace_manifold(std::slice::from_ref(&obb), &[plane], &pairs);
            let manifold = manifolds.first()?.as_ref()?;
            let mut points: Vec<(Vec3, f32)> = manifold.points[..manifold.count as usize]
                .iter()
                .map(|point| (point.position, point.depth))
                .collect();
            points.sort_by(|left, right| right.1.total_cmp(&left.1));
            Some(ResidentManifold::new(manifold.normal, points))
        }
        (ResidentShape::Box { .. }, ResidentShape::Box { .. }) => {
            let first = Obb::from_quat(a.position, a.orientation, half_extents_of(a));
            let second = Obb::from_quat(b.position, b.orientation, half_extents_of(b));
            let pairs = [ObbObbPair::new(0, 1)];
            let manifolds = cpu_obb_obb_manifold(&[first, second], &pairs);
            let manifold = manifolds.first()?.as_ref()?;
            let mut points: Vec<(Vec3, f32)> = manifold.points[..manifold.count as usize]
                .iter()
                .map(|point| (point.position, point.depth))
                .collect();
            points.sort_by(|left, right| right.1.total_cmp(&left.1));
            // The twin points from its `a` toward its `b`; the resident normal is
            // the reverse.
            Some(ResidentManifold::new(-manifold.normal, points))
        }
        (ResidentShape::Sphere { .. }, ResidentShape::Box { .. }) => {
            let sphere = crate::broadphase::Particle::new(a.position, radius_of(a));
            let obb = Obb::from_quat(b.position, b.orientation, half_extents_of(b));
            let pairs = [SphereObbPair::new(0, 0)];
            let contacts = cpu_obb_narrowphase(&[sphere], std::slice::from_ref(&obb), &pairs);
            let contact = contacts.first()?.as_ref()?;
            // Sphere toward box is `a` toward `b`; the resident normal reverses.
            Some(ResidentManifold::new(
                -contact.normal,
                vec![(contact.point, contact.depth)],
            ))
        }
        (ResidentShape::Box { .. }, ResidentShape::Sphere { .. }) => {
            let sphere = crate::broadphase::Particle::new(b.position, radius_of(b));
            let obb = Obb::from_quat(a.position, a.orientation, half_extents_of(a));
            let pairs = [SphereObbPair::new(0, 0)];
            let contacts = cpu_obb_narrowphase(&[sphere], std::slice::from_ref(&obb), &pairs);
            let contact = contacts.first()?.as_ref()?;
            Some(ResidentManifold::new(
                contact.normal,
                vec![(contact.point, contact.depth)],
            ))
        }
        // Two halfspaces are the one pair the resident world rejects at
        // construction, so there is no manifold to mirror.
        (ResidentShape::Halfspace { .. }, ResidentShape::Halfspace { .. }) => None,
    }
}

/// The unit segment direction of a capsule in its own frame, used by the unit
/// tests to state the inertia convention.
#[must_use]
pub fn capsule_axis_of(shape: ResidentShape) -> Option<Vec3> {
    let ResidentShape::Capsule { a, b, .. } = shape else {
        return None;
    };
    Some((b - a).normalize_or_zero())
}

/// The three axes of `rotation`, in the `[Vec3; 3]` layout the twins use.
fn box_axes(rotation: Quat) -> [Vec3; 3] {
    [rotation * Vec3::X, rotation * Vec3::Y, rotation * Vec3::Z]
}
