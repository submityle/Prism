// Terrain-triangle contact kernel.
//
// One invocation per candidate (box, triangle) pair. The invocation reads one
// fixed-point box (centre, half extents, `Q16.16` basis) and one terrain
// triangle (three micrometre corners, `Q16.16` normal), reproduces both contact
// families of the CPU terrain narrow phase, keeps at most `points_per_pair` of
// the resulting points, and writes them into that pair's dense output group.
//
// The two families are:
//
//   * corner-on-face (角点压面): a box corner strictly below the triangle plane
//     whose projection onto that plane lands inside the triangle. The terrain
//     witness is the projection, the body witness is the corner, the depth is
//     the corner's distance below the plane.
//   * triangle-corner-in-box (三角顶点入盒): a triangle corner strictly inside
//     the box, pushed out along the triangle normal through the first box face
//     that normal exits. The terrain witness is the corner, the body witness is
//     the exit point, the depth is the exit distance.
//
// # Exactness
//
// Every step is integer: no float is evaluated anywhere in this kernel, and the
// output is byte-for-byte the CPU twin's, not a tolerance match. Two design
// choices make that possible under WGSL's 32-bit-only integer arithmetic:
//
//   1. Coordinates are re-based on the box centre. The CPU algorithm only ever
//      consumes differences of coordinates (it subtracts the first triangle
//      corner, the box centre, or a box corner), so running in a box-centred
//      frame changes no decision while shrinking every magnitude to the
//      validated 2^20 um reach.
//   2. 64-bit integers are carried as an (hi, lo) limb pair. With the reach
//      bound the largest intermediate is below 2^49, so two limbs suffice where
//      the CPU's i128 intermediates are only needed because it works in absolute
//      world coordinates.
//
// `div_round` mirrors the CPU's round-half-away-from-zero on the magnitude,
// which is *not* the same as an add-half-then-arithmetic-shift for exact
// negative halves; the specialised `div_round_pow16` keeps the CPU's behaviour
// by shifting the magnitude and re-applying the sign.
//
// # Selection
//
// The CPU keeps the deepest `points_per_pair` points of a triangle's group,
// ordered by depth descending then by body witness ascending, using a stable
// sort on `f64` keys. This kernel orders by the integer depth and the integer
// witness with a stable first-minimum selection. The two orders provably
// coincide: converting micrometres to `f64` metres is monotonic and injective on
// the accepted integer range, and ties fall through to the same next key, so the
// only remaining ties are full ties, which both sides resolve by keeping input
// order. The design document carries the derivation.
//
// # Provenance
//
// The two contact families are Prism's own terrain narrow phase; the projection
// and half-plane tests are textbook. No Unreal Engine source or derived code.

// A signed 64-bit integer as two's complement limbs, `hi * 2^32 + lo`.
struct I64 {
    lo: u32,
    hi: i32,
};

// One fixed-point oriented box, mirroring `layout::GpuBox`.
struct TerrainBox {
    // Centre in micrometres.
    center_um: array<I64, 3>,
    // Half extents in micrometres.
    half_extents_um: array<I64, 3>,
    // World direction of each local axis in Q16.16; `w` unused padding.
    basis_q16: array<vec4<i32>, 3>,
};

// One terrain triangle, mirroring `layout::GpuTriangle`. The corners are flat
// (`corner * 3 + axis`) and the normal is a plain four-lane array so the struct
// stays 88 bytes: a nested `array<array<>>` or a `vec4` normal would move the
// normal to a 16-byte boundary and pad the stride to 96.
struct TerrainTriangle {
    corners_um: array<I64, 9>,
    normal_q16: array<i32, 4>,
};

// One candidate pair, mirroring `layout::GpuPair`.
struct GpuPair {
    box_index: u32,
    triangle_index: u32,
};

// One contact slot, mirroring `layout::GpuSlot`.
struct Slot {
    point_a_um: array<I64, 3>,
    point_b_um: array<I64, 3>,
    depth_um: I64,
    valid: u32,
    family: u32,
};

// Uniform parameters, mirroring `layout::GpuParams`.
struct Params {
    num_pairs: u32,
    points_per_pair: u32,
    num_boxes: u32,
    num_triangles: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};

// One candidate point in the box-centred frame.
struct Candidate {
    point_a: array<I64, 3>,
    point_b: array<I64, 3>,
    depth: I64,
    family: u32,
};

// The first box face a direction exits, if any.
struct Exit {
    found: bool,
    distance: I64,
};

@group(0) @binding(0) var<uniform> params: Params;
// Box table.
@group(0) @binding(1) var<storage, read> boxes: array<TerrainBox>;
// Triangle table.
@group(0) @binding(2) var<storage, read> triangles: array<TerrainTriangle>;
// Candidate pairs, strictly ascending by (box, triangle).
@group(0) @binding(3) var<storage, read> pairs: array<GpuPair>;
// Dense output: `points_per_pair` slots per pair, in pair order.
@group(0) @binding(4) var<storage, read_write> slots: array<Slot>;

// Widens a 32-bit value to two limbs with sign extension.
fn i64_from_i32(value: i32) -> I64 {
    return I64(u32(value), value >> 31);
}

// Negates a two-limb value: `0 - a` with borrow out of the low limb.
fn i64_neg(a: I64) -> I64 {
    let lo = 0u - a.lo;
    let borrow = select(0u, 1u, a.lo != 0u);
    let hi = 0u - u32(a.hi) - borrow;
    return I64(lo, bitcast<i32>(hi));
}

// Adds two two-limb values, carrying out of the low limb.
fn i64_add(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    let hi = u32(a.hi) + u32(b.hi) + carry;
    return I64(lo, bitcast<i32>(hi));
}

// Subtracts two two-limb values.
fn i64_sub(a: I64, b: I64) -> I64 {
    return i64_add(a, i64_neg(b));
}

// Whether `a < b` as signed 64-bit integers.
fn i64_less(a: I64, b: I64) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo < b.lo;
}

// Whether `a` is exactly zero.
fn i64_is_zero(a: I64) -> bool {
    return a.hi == 0 && a.lo == 0u;
}

// The magnitude of `a`. Call sites guarantee `a` is not `i64::MIN`.
fn i64_abs(a: I64) -> I64 {
    if (a.hi < 0) {
        return i64_neg(a);
    }
    return a;
}

// The exact 64-bit unsigned product of two 32-bit values, by 16-bit split.
//
// Four 16x16 partial products cannot overflow a 32-bit lane individually, and
// the carries are folded in explicitly, so the result is exact rather than a
// truncation of the true mathematical product.
fn mul_u32_u32(a: u32, b: u32) -> I64 {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let carry = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | (carry << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (carry >> 16u);
    return I64(lo, bitcast<i32>(hi));
}

// The exact product of two values whose magnitudes are both below 2^32.
//
// Every call site satisfies that bound (a `Q16.16` component below 2^16, a
// micrometre delta below 2^24), which is why one 32x32 multiply is enough.
fn mul_i64(a: I64, b: I64) -> I64 {
    let negative = (a.hi < 0) != (b.hi < 0);
    let product = mul_u32_u32(i64_abs(a).lo, i64_abs(b).lo);
    if (negative) {
        return i64_neg(product);
    }
    return product;
}

// Shifts a two-limb value left by 16 bits.
fn i64_shl16(a: I64) -> I64 {
    let lo = a.lo << 16u;
    let hi = (u32(a.hi) << 16u) | (a.lo >> 16u);
    return I64(lo, bitcast<i32>(hi));
}

// Shifts a non-negative two-limb value right by 16 bits.
fn i64_shr16(a: I64) -> I64 {
    let lo = (a.lo >> 16u) | (u32(a.hi) << 16u);
    let hi = u32(a.hi) >> 16u;
    return I64(lo, bitcast<i32>(hi));
}

// Rounds `value / 65536` to nearest, halves away from zero.
//
// Mirrors the CPU's `div_round(value, 65536)` exactly: the magnitude is shifted
// after adding half the divisor and the sign is re-applied, so an exact negative
// half rounds away from zero (to -1) rather than toward it.
fn div_round_pow16(value: I64) -> I64 {
    if (value.hi < 0) {
        let magnitude = i64_neg(value);
        return i64_neg(i64_shr16(i64_add(magnitude, I64(32768u, 0))));
    }
    return i64_shr16(i64_add(value, I64(32768u, 0)));
}

// The bit of `a` at `index`, counting from the least significant bit.
fn bit_at(a: I64, index: u32) -> u32 {
    if (index >= 32u) {
        return (u32(a.hi) >> (index - 32u)) & 1u;
    }
    return (a.lo >> index) & 1u;
}

// Unsigned 64-by-32 restoring division, truncating.
//
// Only `box_exit` needs a true division, because its divisor is a direction
// component rather than a power of two. The divisor is below 2^18 by the
// validated basis bound, so the running remainder stays inside 32 bits.
fn i64_div_u32(dividend: I64, divisor: u32) -> I64 {
    var quotient_lo = 0u;
    var quotient_hi = 0u;
    var remainder = 0u;
    for (var step = 0u; step < 64u; step = step + 1u) {
        let next = bit_at(dividend, 63u - step);
        remainder = (remainder << 1u) | next;
        let carry = quotient_lo >> 31u;
        let exceeds = remainder >= divisor;
        quotient_lo = (quotient_lo << 1u) | select(0u, 1u, exceeds);
        quotient_hi = (quotient_hi << 1u) | carry;
        if (exceeds) {
            remainder = remainder - divisor;
        }
    }
    return I64(quotient_lo, bitcast<i32>(quotient_hi));
}

// Signed truncating division of a two-limb value by a small signed divisor.
fn i64_div_trunc(numerator: I64, divisor: i32) -> I64 {
    let negative = (numerator.hi < 0) != (divisor < 0);
    let magnitude = i64_abs(numerator);
    let absolute = select(u32(divisor), 0u - u32(divisor), divisor < 0);
    let quotient = i64_div_u32(magnitude, absolute);
    if (negative) {
        return i64_neg(quotient);
    }
    return quotient;
}

// Rounds `value / divisor` to nearest, halves away from zero, matching the CPU's
// `div_round` for a signed, non-power-of-two divisor.
fn div_round_small(value: I64, divisor: i32) -> I64 {
    // `box_exit` divides by the exit direction component, which is negative when
    // the exit face lies on the -axis side, so the sign cannot be assumed: with a
    // negative divisor the `half` correction would be subtracted instead of
    // added and an exact multiple would come back one micrometre short.
    var scaled = value;
    var denominator = divisor;
    if (denominator < 0) {
        scaled = i64_neg(scaled);
        denominator = -denominator;
    }
    let half = denominator / 2;
    var numerator = i64_add(scaled, i64_from_i32(half));
    var negate = false;
    if (scaled.hi < 0) {
        numerator = i64_add(i64_neg(scaled), i64_from_i32(half));
        negate = true;
    }
    let quotient = i64_div_trunc(numerator, denominator);
    if (negate) {
        return i64_neg(quotient);
    }
    return quotient;
}

// Component-wise difference of two micrometre points.
fn sub_array3(a: array<I64, 3>, b: array<I64, 3>) -> array<I64, 3> {
    var out: array<I64, 3>;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        out[axis] = i64_sub(a[axis], b[axis]);
    }
    return out;
}

// `Σ direction[axis] * vector[axis]`, direction components in Q16.16.
fn dot_q16_um(direction: vec3<i32>, vector: array<I64, 3>) -> I64 {
    var sum = I64(0u, 0);
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        sum = i64_add(sum, mul_i64(i64_from_i32(direction[axis]), vector[axis]));
    }
    return sum;
}

// The 2D cross product of two planar vectors.
fn cross_2d(first: array<I64, 2>, second: array<I64, 2>) -> I64 {
    return i64_sub(
        mul_i64(first[0], second[1]),
        mul_i64(first[1], second[0]),
    );
}

// The difference of two planar points.
fn edge_2d(start: array<I64, 2>, end: array<I64, 2>) -> array<I64, 2> {
    return array<I64, 2>(i64_sub(end[0], start[0]), i64_sub(end[1], start[1]));
}

// Projects a point onto the triangle plane by subtracting its signed distance
// along the plane normal.
fn project_onto_plane_um(
    normal: vec3<i32>,
    point: array<I64, 3>,
    signed: I64,
) -> array<I64, 3> {
    var projected: array<I64, 3>;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let offset = div_round_pow16(mul_i64(i64_from_i32(normal[axis]), signed));
        projected[axis] = i64_sub(point[axis], offset);
    }
    return projected;
}

// Whether a planar point lies inside the triangle, with a one-unit-per-edge
// slack so a point on an edge counts as inside.
//
// The plane axis with the widest normal component is dropped, which is the
// projection that never collapses a non-degenerate triangle; the three
// half-plane tests then run with the triangle's own orientation folded in.
fn point_in_triangle(
    normal: vec3<i32>,
    corners: array<array<I64, 3>, 3>,
    point: array<I64, 3>,
) -> bool {
    var axis = 0u;
    var widest = abs(normal[0]);
    for (var candidate = 1u; candidate < 3u; candidate = candidate + 1u) {
        let width = abs(normal[candidate]);
        if (width > widest) {
            widest = width;
            axis = candidate;
        }
    }
    var first = 0u;
    var second = 1u;
    if (axis == 0u) {
        first = 1u;
        second = 2u;
    }
    if (axis == 1u) {
        first = 0u;
        second = 2u;
    }
    let a = array<I64, 2>(corners[0][first], corners[0][second]);
    let b = array<I64, 2>(corners[1][first], corners[1][second]);
    let c = array<I64, 2>(corners[2][first], corners[2][second]);
    let origin = array<I64, 2>(point[first], point[second]);
    let area = cross_2d(edge_2d(a, b), edge_2d(a, c));
    if (i64_is_zero(area)) {
        return false;
    }
    let negative = area.hi < 0;
    let starts = array<array<I64, 2>, 3>(a, b, c);
    let ends = array<array<I64, 2>, 3>(b, c, a);
    for (var index = 0u; index < 3u; index = index + 1u) {
        let side = edge_2d(starts[index], ends[index]);
        let offset = edge_2d(starts[index], origin);
        var outside = cross_2d(side, offset);
        if (negative) {
            outside = i64_neg(outside);
        }
        let slack = max(i64_abs(side[0]).lo + i64_abs(side[1]).lo, 1u);
        if (i64_less(outside, i64_neg(I64(slack, 0)))) {
            return false;
        }
    }
    return true;
}

// The box corner described by a local-frame triple, relative to the box centre.
fn box_corner_rel(basis: array<vec4<i32>, 3>, local: array<I64, 3>) -> array<I64, 3> {
    var corner: array<I64, 3>;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        var value = I64(0u, 0);
        for (var column = 0u; column < 3u; column = column + 1u) {
            let term = div_round_pow16(mul_i64(i64_from_i32(basis[column][axis]), local[column]));
            value = i64_add(value, term);
        }
        corner[axis] = value;
    }
    return corner;
}

// A point in the box's local frame, relative to the box centre.
fn box_local(basis: array<vec4<i32>, 3>, point: array<I64, 3>) -> array<I64, 3> {
    var local: array<I64, 3>;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let direction = vec3<i32>(basis[axis].x, basis[axis].y, basis[axis].z);
        local[axis] = div_round_pow16(dot_q16_um(direction, point));
    }
    return local;
}

// The distance along `direction` from `local` to the first box face it exits.
fn box_exit(
    half_extents: array<I64, 3>,
    local: array<I64, 3>,
    direction: array<i32, 3>,
) -> Exit {
    var result: Exit;
    result.found = false;
    result.distance = I64(0u, 0);
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let component = direction[axis];
        // A component of magnitude at most one is treated as "does not exit
        // through this face", matching the CPU's `unsigned_abs() <= 1` skip.
        if (component >= -1 && component <= 1) {
            continue;
        }
        var face = half_extents[axis];
        if (component < 0) {
            face = i64_neg(half_extents[axis]);
        }
        let candidate = div_round_small(i64_shl16(i64_sub(face, local[axis])), component);
        if (candidate.hi < 0 || i64_is_zero(candidate)) {
            continue;
        }
        if (!result.found || i64_less(candidate, result.distance)) {
            result.distance = candidate;
            result.found = true;
        }
    }
    return result;
}

// Whether `left` should be published before `right`: deeper first, then the body
// witness ascending component by component.
//
// Equal keys return false, so a first-minimum selection keeps input order and
// the result matches the CPU's stable sort.
fn better(left: Candidate, right: Candidate) -> bool {
    if (i64_less(right.depth, left.depth)) {
        return true;
    }
    if (i64_less(left.depth, right.depth)) {
        return false;
    }
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        if (i64_less(left.point_b[axis], right.point_b[axis])) {
            return true;
        }
        if (i64_less(right.point_b[axis], left.point_b[axis])) {
            return false;
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn terrain_contact(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair_index = id.x;
    if (pair_index >= params.num_pairs) {
        return;
    }
    let pair = pairs[pair_index];
    if (pair.box_index >= params.num_boxes || pair.triangle_index >= params.num_triangles) {
        return;
    }
    let shape = boxes[pair.box_index];
    let triangle = triangles[pair.triangle_index];
    let centre = shape.center_um;
    let normal = vec3<i32>(
        triangle.normal_q16[0],
        triangle.normal_q16[1],
        triangle.normal_q16[2],
    );

    // Re-base the triangle on the box centre; every decision below is a function
    // of differences, so this frame change is invisible in the result.
    var corners: array<array<I64, 3>, 3>;
    for (var corner = 0u; corner < 3u; corner = corner + 1u) {
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            corners[corner][axis] = i64_sub(triangle.corners_um[corner * 3u + axis], centre[axis]);
        }
    }
    let base = corners[0];

    var candidates: array<Candidate, 11>;
    var count = 0u;

    // Family one: a box corner below the triangle plane, projected inside it.
    let extents = shape.half_extents_um;
    for (var sx = 0u; sx < 2u; sx = sx + 1u) {
        for (var sy = 0u; sy < 2u; sy = sy + 1u) {
            for (var sz = 0u; sz < 2u; sz = sz + 1u) {
                var local: array<I64, 3>;
                local[0] = extents[0];
                local[1] = extents[1];
                local[2] = extents[2];
                if (sx == 1u) {
                    local[0] = i64_neg(extents[0]);
                }
                if (sy == 1u) {
                    local[1] = i64_neg(extents[1]);
                }
                if (sz == 1u) {
                    local[2] = i64_neg(extents[2]);
                }
                let corner = box_corner_rel(shape.basis_q16, local);
                let signed = div_round_pow16(dot_q16_um(normal, sub_array3(corner, base)));
                if (signed.hi >= 0) {
                    continue;
                }
                let projection = project_onto_plane_um(normal, corner, signed);
                if (!point_in_triangle(normal, corners, projection)) {
                    continue;
                }
                var candidate: Candidate;
                candidate.point_a = projection;
                candidate.point_b = corner;
                candidate.depth = i64_abs(signed);
                candidate.family = 1u;
                candidates[count] = candidate;
                count = count + 1u;
            }
        }
    }

    // Family two: a triangle corner inside the box, pushed out through a face.
    for (var corner = 0u; corner < 3u; corner = corner + 1u) {
        let point = corners[corner];
        let local = box_local(shape.basis_q16, point);
        var inside = true;
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            if (!i64_less(i64_abs(local[axis]), extents[axis])) {
                inside = false;
            }
        }
        if (!inside) {
            continue;
        }
        var direction: array<i32, 3>;
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            let column = array<I64, 3>(
                i64_from_i32(shape.basis_q16[axis].x),
                i64_from_i32(shape.basis_q16[axis].y),
                i64_from_i32(shape.basis_q16[axis].z),
            );
            let along = dot_q16_um(normal, column);
            // `bitcast` to 32 bits is exact: the value is bounded by three
            // `Q16.16` components, i.e. below 2^19.
            direction[axis] = bitcast<i32>(div_round_pow16(i64_neg(along)).lo);
        }
        let exit = box_exit(extents, local, direction);
        if (!exit.found) {
            continue;
        }
        var exit_point: array<I64, 3>;
        for (var axis = 0u; axis < 3u; axis = axis + 1u) {
            let offset = div_round_pow16(mul_i64(i64_from_i32(normal[axis]), exit.distance));
            exit_point[axis] = i64_sub(point[axis], offset);
        }
        var candidate: Candidate;
        candidate.point_a = point;
        candidate.point_b = exit_point;
        candidate.depth = exit.distance;
        candidate.family = 2u;
        candidates[count] = candidate;
        count = count + 1u;
    }

    // Publish the deepest points into this pair's dense group. Selecting the
    // first minimum and swapping it forward only ever moves a strictly better
    // candidate ahead of a worse one, so equal-key candidates keep input order.
    for (var slot = 0u; slot < params.points_per_pair; slot = slot + 1u) {
        var out: Slot;
        if (slot < count) {
            var best = slot;
            for (var probe = slot + 1u; probe < count; probe = probe + 1u) {
                if (better(candidates[probe], candidates[best])) {
                    best = probe;
                }
            }
            if (best != slot) {
                let held = candidates[slot];
                candidates[slot] = candidates[best];
                candidates[best] = held;
            }
            let chosen = candidates[slot];
            out.point_a_um = array<I64, 3>(
                i64_add(chosen.point_a[0], centre[0]),
                i64_add(chosen.point_a[1], centre[1]),
                i64_add(chosen.point_a[2], centre[2]),
            );
            out.point_b_um = array<I64, 3>(
                i64_add(chosen.point_b[0], centre[0]),
                i64_add(chosen.point_b[1], centre[1]),
                i64_add(chosen.point_b[2], centre[2]),
            );
            out.depth_um = chosen.depth;
            out.valid = 1u;
            out.family = chosen.family;
        }
        slots[pair_index * params.points_per_pair + slot] = out;
    }
}
