//! `CPU` golden twin of the terrain contact channel.
//!
//! This is the reference the `WGSL` kernel is compared against, and the backend a
//! [`TerrainContactRuntime`](super::TerrainContactRuntime) falls back to. It is a
//! faithful port of the terrain narrow phase in
//! `prism_world_physics_bridge::sdf::terrain_contact`, operation for operation
//! and with the same `i128` intermediate width, so the two cannot drift apart
//! through a "cleaner" reformulation here.
//!
//! The only deliberate difference is *where the frame origin sits*: the kernel
//! works relative to the box centre (see the module docs of
//! [`super`](crate::terrain_contact)), while this twin works in absolute
//! micrometres exactly as the bridge does. Because every geometric decision
//! consumes coordinate differences, the two frames agree bit for bit; keeping
//! the twin in the bridge's frame is what makes the comparison meaningful — if
//! the kernel's re-basing were wrong, this file would still be right and the
//! parity test would fail.
//!
//! Sorting also follows the bridge, including its choice of key: penetration
//! depth as `f64` from micrometres, descending, then the body witness
//! lexicographically ascending. The kernel orders by the integer depth instead;
//! the design document proves the two orders coincide over the accepted value
//! range, so agreement here is a second, independent check on that proof.
//!
//! Provenance: the two contact families (a box corner pressed onto the triangle,
//! a triangle vertex trapped in the box) are Prism's own; no Unreal Engine
//! source or derived code.

use core::cmp::Ordering;

use super::{
    TerrainBox, TerrainContactClass, TerrainContactError, TerrainContactRequest, TerrainTriangle,
    TerrainTriangleContact, TERRAIN_MAX_CANDIDATES, TERRAIN_ONE_Q16, TERRAIN_ORDINAL_BASE,
};

/// One scale factor in `Q16.16`, widened for the `i128` intermediates.
const ONE_Q16: i128 = 1 << 16;

/// Micrometre-to-metre scale, matching the bridge's `SDF_TERRAIN_UM_TO_M`.
const UM_TO_M: f64 = 1.0e-6;

/// One candidate contact point before selection.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    /// Which family produced the point.
    class: TerrainContactClass,
    /// Terrain-side witness in micrometres.
    point_a_um: [i64; 3],
    /// Body-side witness in micrometres.
    point_b_um: [i64; 3],
    /// Penetration depth in micrometres.
    depth_um: i64,
}

/// Computes a terrain batch with the integer twin.
///
/// Returns the contacts of every pair, grouped by pair in pair order and, within
/// a pair, deepest first then by body witness.
///
/// # Errors
///
/// Returns whatever [`TerrainContactRequest::plan`] rejects; the twin has no
/// failure mode of its own beyond the batch being invalid.
pub fn cpu_terrain_triangle_contacts(
    request: &TerrainContactRequest<'_>,
) -> Result<Vec<TerrainTriangleContact>, TerrainContactError> {
    let plan = request.plan()?;
    let max_points = plan.points_per_pair();
    let mut out = Vec::with_capacity(plan.pairs().saturating_mul(max_points).min(1 << 20));
    let mut candidates: Vec<Candidate> = Vec::with_capacity(TERRAIN_MAX_CANDIDATES);
    for (index, pair) in request.pairs.iter().enumerate() {
        let shape = request.boxes.get(pair.box_index as usize).ok_or(
            TerrainContactError::IndexOutOfRange {
                buffer: "boxes",
                at: index,
                index: pair.box_index,
                len: request.boxes.len(),
            },
        )?;
        let triangle = request.triangles.get(pair.triangle_index as usize).ok_or(
            TerrainContactError::IndexOutOfRange {
                buffer: "triangles",
                at: index,
                index: pair.triangle_index,
                len: request.triangles.len(),
            },
        )?;
        candidates.clear();
        push_corner_on_face(shape, triangle, &mut candidates);
        push_corner_in_box(shape, triangle, &mut candidates);
        candidates.sort_by(compare);
        let rank_limit = u32::try_from(index).unwrap_or(u32::MAX);
        let ordinal = TERRAIN_ORDINAL_BASE.saturating_add(pair.triangle_index);
        for (rank, candidate) in candidates.iter().take(max_points).enumerate() {
            out.push(TerrainTriangleContact {
                pair: rank_limit,
                triangle: pair.triangle_index,
                ordinal,
                class: candidate.class,
                rank: u32::try_from(rank).unwrap_or(u32::MAX),
                normal_q16: triangle.normal_q16,
                point_a_um: candidate.point_a_um,
                point_b_um: candidate.point_b_um,
                depth_um: candidate.depth_um,
            });
        }
    }
    Ok(out)
}

/// Appends the corner-on-face candidates of one pair (角点压面).
///
/// A box corner strictly below the triangle plane whose projection lands inside
/// the triangle contributes one point, with the projected corner as the
/// terrain-side witness and the corner itself as the body-side witness.
fn push_corner_on_face(shape: &TerrainBox, triangle: &TerrainTriangle, out: &mut Vec<Candidate>) {
    for corner in box_corners_um(shape) {
        let signed = signed_distance_um(triangle, corner);
        if signed >= 0 {
            continue;
        }
        let projection = project_onto_plane_um(triangle, corner);
        if !point_in_triangle_um(projection, triangle) {
            continue;
        }
        out.push(Candidate {
            class: TerrainContactClass::BoxCornerOnFace,
            point_a_um: projection,
            point_b_um: corner,
            depth_um: signed.unsigned_abs().min(i64::MAX as u64) as i64,
        });
    }
}

/// Appends the triangle-corner-in-box candidates of one pair (三角顶点入盒).
///
/// A triangle corner inside the box contributes one point, with the corner as
/// the terrain-side witness and its exit point through the box face as the
/// body-side witness.
fn push_corner_in_box(shape: &TerrainBox, triangle: &TerrainTriangle, out: &mut Vec<Candidate>) {
    for corner in triangle.corners_um {
        let local = box_local_um(shape, corner);
        if !inside_box_um(shape, local) {
            continue;
        }
        let mut direction = [0i32; 3];
        for axis in 0..3 {
            let column = [
                i64::from(shape.basis_q16[axis][0]),
                i64::from(shape.basis_q16[axis][1]),
                i64::from(shape.basis_q16[axis][2]),
            ];
            direction[axis] = div_round(-dot_q16_um(triangle.normal_q16, column), ONE_Q16) as i32;
        }
        let Some(exit) = box_exit_um(shape, local, direction) else {
            continue;
        };
        let mut exit_point = corner;
        for axis in 0..3 {
            let offset = div_round(
                i128::from(triangle.normal_q16[axis]) * i128::from(exit),
                ONE_Q16,
            );
            exit_point[axis] = corner[axis] - offset as i64;
        }
        out.push(Candidate {
            class: TerrainContactClass::TriangleCornerInBox,
            point_a_um: corner,
            point_b_um: exit_point,
            depth_um: exit,
        });
    }
}

/// Orders candidates the way the bridge's manifold group does.
///
/// Penetration depth descending, then the body witness ascending component by
/// component. `total_cmp` rather than a float comparison so the order is total
/// even for the values a float comparison would call unordered; the depths and
/// witnesses here are all finite, so it agrees with a plain comparison while
/// pinning the exact tie behaviour.
fn compare(left: &Candidate, right: &Candidate) -> Ordering {
    depth_m(right)
        .total_cmp(&depth_m(left))
        .then_with(|| point_b_m(left)[0].total_cmp(&point_b_m(right)[0]))
        .then_with(|| point_b_m(left)[1].total_cmp(&point_b_m(right)[1]))
        .then_with(|| point_b_m(left)[2].total_cmp(&point_b_m(right)[2]))
}

/// A candidate's penetration as the bridge publishes it.
fn depth_m(candidate: &Candidate) -> f64 {
    candidate.depth_um as f64 * UM_TO_M
}

/// A candidate's body witness in metres.
fn point_b_m(candidate: &Candidate) -> [f64; 3] {
    [
        candidate.point_b_um[0] as f64 * UM_TO_M,
        candidate.point_b_um[1] as f64 * UM_TO_M,
        candidate.point_b_um[2] as f64 * UM_TO_M,
    ]
}

/// Rounds `value / divisor` to nearest, halves away from zero.
///
/// Truncating division on the magnitude, not an arithmetic shift: the two differ
/// on exact negative halves (`-32768 / 65536` rounds to `-1` here and to `0`
/// under an add-half-then-shift), and the bridge's choice is the one that must be
/// mirrored.
fn div_round(value: i128, divisor: i128) -> i128 {
    let (value, divisor) = if divisor < 0 {
        (-value, -divisor)
    } else {
        (value, divisor)
    };
    if value >= 0 {
        (value + divisor / 2) / divisor
    } else {
        -((-value + divisor / 2) / divisor)
    }
}

/// `Σ direction[axis] * vector[axis]` with `Q16.16` direction components.
fn dot_q16_um(direction: [i32; 3], vector: [i64; 3]) -> i128 {
    let mut sum = 0i128;
    for axis in 0..3 {
        sum += i128::from(direction[axis]) * i128::from(vector[axis]);
    }
    sum
}

/// Signed distance from the triangle plane to `point`, positive above it.
fn signed_distance_um(triangle: &TerrainTriangle, point: [i64; 3]) -> i64 {
    let relative = [
        point[0] - triangle.corners_um[0][0],
        point[1] - triangle.corners_um[0][1],
        point[2] - triangle.corners_um[0][2],
    ];
    div_round(
        dot_q16_um(triangle.normal_q16, relative),
        i128::from(TERRAIN_ONE_Q16),
    ) as i64
}

/// Projects `point` onto the triangle's plane along the plane normal.
fn project_onto_plane_um(triangle: &TerrainTriangle, point: [i64; 3]) -> [i64; 3] {
    let signed = signed_distance_um(triangle, point);
    let mut projected = point;
    for axis in 0..3 {
        let offset = div_round(
            i128::from(triangle.normal_q16[axis]) * i128::from(signed),
            i128::from(TERRAIN_ONE_Q16),
        );
        projected[axis] = point[axis] - offset as i64;
    }
    projected
}

/// Whether `point` (already on the plane) lies inside the triangle.
///
/// Drops the axis the normal points along most strongly — the standard
/// projection that never degenerates a non-degenerate triangle — and then applies
/// a half-plane test with a slack of one unit in the edge's Manhattan length, so
/// a point on an edge counts as inside.
fn point_in_triangle_um(point: [i64; 3], triangle: &TerrainTriangle) -> bool {
    let mut axis = 0;
    let mut widest = triangle.normal_q16[0].unsigned_abs();
    for candidate in 1..3 {
        let width = triangle.normal_q16[candidate].unsigned_abs();
        if width > widest {
            widest = width;
            axis = candidate;
        }
    }
    let (first, second) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let corner = |index: usize| {
        (
            triangle.corners_um[index][first],
            triangle.corners_um[index][second],
        )
    };
    let a = corner(0);
    let b = corner(1);
    let c = corner(2);
    let edge = |from: (i64, i64), to: (i64, i64)| (to.0 - from.0, to.1 - from.1);
    let area = cross_2d(edge(a, b), edge(a, c));
    if area == 0 {
        return false;
    }
    let orientation = if area > 0 { 1 } else { -1 };
    let origin = (point[first], point[second]);
    for (from, to) in [(a, b), (b, c), (c, a)] {
        let side = edge(from, to);
        let offset = edge(from, origin);
        let outside = cross_2d(side, offset) * orientation;
        let slack = (side.0.abs() + side.1.abs()).max(1);
        if outside < -i128::from(slack) {
            return false;
        }
    }
    true
}

/// Two-dimensional cross product of two planar vectors.
fn cross_2d(first: (i64, i64), second: (i64, i64)) -> i128 {
    i128::from(first.0) * i128::from(second.1) - i128::from(first.1) * i128::from(second.0)
}

/// The eight world-space corners of `shape`, in the bridge's emission order.
///
/// The order is `+extent` before `-extent` on each axis, x outermost and z
/// innermost, which fixes the slot each corner-on-face candidate lands in and
/// therefore the order of equal-key candidates.
fn box_corners_um(shape: &TerrainBox) -> [[i64; 3]; 8] {
    let extents = shape.half_extents_um;
    let centre = shape.center_um;
    let columns = shape.basis_q16;
    let mut corners = [[0i64; 3]; 8];
    let mut index = 0;
    for x in [extents[0], -extents[0]] {
        for y in [extents[1], -extents[1]] {
            for z in [extents[2], -extents[2]] {
                let local = [x, y, z];
                for axis in 0..3 {
                    let mut corner = centre[axis];
                    for column in 0..3 {
                        corner += div_round(
                            i128::from(columns[column][axis]) * i128::from(local[column]),
                            ONE_Q16,
                        ) as i64;
                    }
                    corners[index][axis] = corner;
                }
                index += 1;
            }
        }
    }
    corners
}

/// `point` in the box's local frame, in micrometres.
fn box_local_um(shape: &TerrainBox, point: [i64; 3]) -> [i64; 3] {
    let centre = shape.center_um;
    let columns = shape.basis_q16;
    let relative = [
        point[0] - centre[0],
        point[1] - centre[1],
        point[2] - centre[2],
    ];
    let mut local = [0i64; 3];
    for (axis, slot) in local.iter_mut().enumerate() {
        *slot = div_round(dot_q16_um(columns[axis], relative), ONE_Q16) as i64;
    }
    local
}

/// Whether a local-frame point is strictly inside the box.
fn inside_box_um(shape: &TerrainBox, local: [i64; 3]) -> bool {
    let half = shape.half_extents_um;
    (0..3).all(|axis| local[axis].abs() < half[axis])
}

/// Distance along `direction` from `local` to the first box face, if any.
///
/// Axes whose direction component is at most one in magnitude are skipped: such
/// an axis would be exited almost immediately, and the bridge treats a
/// near-perpendicular component as "does not exit through this face".
fn box_exit_um(shape: &TerrainBox, local: [i64; 3], direction: [i32; 3]) -> Option<i64> {
    let half = shape.half_extents_um;
    let mut distance: Option<i64> = None;
    for axis in 0..3 {
        let component = direction[axis];
        if component.unsigned_abs() <= 1 {
            continue;
        }
        let face = if component > 0 {
            half[axis]
        } else {
            -half[axis]
        };
        let candidate = div_round(
            i128::from(face - local[axis]) * i128::from(TERRAIN_ONE_Q16),
            i128::from(component),
        ) as i64;
        if candidate <= 0 {
            continue;
        }
        distance = Some(distance.map_or(candidate, |current| current.min(candidate)));
    }
    distance
}
