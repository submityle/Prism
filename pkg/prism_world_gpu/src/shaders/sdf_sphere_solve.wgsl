// SDF sphere-batch contact solve: one sequential-impulse round per contact.
//
// This kernel is the device twin of one `SdfContactCache::solve` tick for the
// SDF sphere batch path. The host generated the contacts (one manifold point
// per sphere) and pre-derived every per-contact constant; the kernel performs
// the only work that scales with `contacts * iterations`: the velocity
// sweeps (normal impulse, then Coulomb friction in the two tangent
// directions), the Baumgarte position pass between rounds, and the torque-arm
// refit that follows each position pass.
//
// Why one thread per contact is *exact* (not an approximation of the CPU):
// `manifold_from_gradient` in `prism_world_physics_bridge` pushes exactly one
// `ContactPoint` per sphere manifold, and the batch requires distinct sphere
// handles, so the only body shared by two contacts is the immovable world
// body. A static body receives no impulse, so the CPU's sequential
// (Gauss-Seidel) sweep over contacts and this per-contact sweep visit the same
// arithmetic in the same order. Contacts are therefore independent by
// construction, and the host rejects any batch that violates the
// precondition.
//
// Fixed point, no float: every physical quantity is Q16.16 in an `i32`
// (resolution 2^-16 = 1.52587890625e-5, range +/-32767.999...). The kernel
// contains no `f32`/`f64` value at all, so no vendor floating-point latitude
// (FMA contraction, denormal flush, transcendental ULP) can reach the result.
// Every multiply is one `mul_q16` with round-half-away-from-zero, every
// division one truncating `div_q16`, and every add/sub saturates at
// +/-2147483647. Saturation is a reachable-only-out-of-domain safety net:
// the host validates each packed field into the documented range, so in
// domain the helpers are exact.
//
// Determinism: one thread reads exactly one 320-byte input record and one
// 32-byte uniform row, and writes exactly one 144-byte output record. There
// is no workgroup memory, no barrier, no atomic, and no read of another
// thread's output, so the mapping from work to thread is total and the result
// cannot depend on the workgroup decomposition or the dispatch order.
//
// Input record: 20 rows of `vec4<i32>` (320 bytes), row N at word `20 * id + N`.
//   row  0 handles        (body_a index, body_a generation, body_b index, body_b generation)
//   row  1 normal         (n.x, n.y, n.z, 0)                      Q16.16
//   row  2 basis0         (b0.x, b0.y, b0.z, 0)                   Q16.16
//   row  3 basis1         (b1.x, b1.y, b1.z, 0)                   Q16.16
//   row  4 r_a            (contact point minus body_a position)    Q16.16
//   row  5 r_b            (contact point minus body_b position)    Q16.16
//   row  6 linear_a       (v_a, 0)                                Q16.16
//   row  7 angular_a      (w_a, 0)                                Q16.16
//   row  8 linear_b       (v_b, 0)                                Q16.16
//   row  9 angular_b      (w_b, 0)                                Q16.16
//   row 10 inertia_a row0 (I00, I01, I02, inverse mass a)         Q16.16
//   row 11 inertia_a row1 (I10, I11, I12, 0)                      Q16.16
//   row 12 inertia_a row2 (I20, I21, I22, 0)                      Q16.16
//   row 13 inertia_b row0 (J00, J01, J02, inverse mass b)         Q16.16
//   row 14 inertia_b row1 (J10, J11, J12, 0)                      Q16.16
//   row 15 inertia_b row2 (J20, J21, J22, 0)                      Q16.16
//   row 16 mass           (normal mass, tangent mass 0, tangent mass 1, restitution target)
//   row 17 surface        (penetration, static friction, dynamic friction, 0)
//   row 18 warm           (warm normal impulse, warm tangent 0, warm tangent 1, 0)
//   row 19 reserved       (0, 0, 0, 0)
//
// Output record: 9 rows of `vec4<i32>` (144 bytes), row N at `9 * id + N`.
//   row 0 handles        echoed input row 0
//   row 1 impulse         (normal impulse, tangent 0, tangent 1, max impulse delta)
//   row 2 corrections     (rounds 0..3, 0 when the round did not move)
//   row 3 corrections     (rounds 4..7, 0 when the round did not move)
//   row 4 linear_a, row 5 angular_a, row 6 linear_b, row 7 angular_b
//   row 8 status          (velocity sweeps run, position rounds run, warm started, 0)
//
// Uniform: 2 rows of `vec4<i32>` (32 bytes).
//   row 0 (baumgarte, penetration slop, position budget, max iterations)
//   row 1 (velocity iterations, position rounds, contact count, 0)

const ROWS_IN: u32 = 20u;
const ROWS_OUT: u32 = 9u;
const MAX_ROUNDS: u32 = 8u;

const ROW_HANDLES: u32 = 0u;
const ROW_NORMAL: u32 = 1u;
const ROW_BASIS0: u32 = 2u;
const ROW_BASIS1: u32 = 3u;
const ROW_RA: u32 = 4u;
const ROW_RB: u32 = 5u;
const ROW_LINEAR_A: u32 = 6u;
const ROW_ANGULAR_A: u32 = 7u;
const ROW_LINEAR_B: u32 = 8u;
const ROW_ANGULAR_B: u32 = 9u;
const ROW_INERTIA_A0: u32 = 10u;
const ROW_INERTIA_A1: u32 = 11u;
const ROW_INERTIA_A2: u32 = 12u;
const ROW_INERTIA_B0: u32 = 13u;
const ROW_INERTIA_B1: u32 = 14u;
const ROW_INERTIA_B2: u32 = 15u;
const ROW_MASS: u32 = 16u;
const ROW_SURFACE: u32 = 17u;
const ROW_WARM: u32 = 18u;

// Saturation bounds. The symmetric range keeps negation total.
const I32_MAX: i32 = 2147483647;
const I32_MIN: i32 = -2147483647;

@group(0) @binding(0) var<uniform> uniforms: array<vec4<i32>, 2>;
@group(0) @binding(1) var<storage, read> contacts: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read_write> results: array<vec4<i32>>;

// ---------------------------------------------------------------------------
// Fixed-point primitives
// ---------------------------------------------------------------------------

// Unsigned 32x32 -> (low, high) split into 16-bit limbs.
fn wide_mul(a: u32, b: u32) -> vec2<u32> {
    let a_low = a & 0xFFFFu;
    let a_high = a >> 16u;
    let b_low = b & 0xFFFFu;
    let b_high = b >> 16u;
    let p0 = a_low * b_low;
    let p1 = a_low * b_high;
    let p2 = a_high * b_low;
    let p3 = a_high * b_high;
    let middle = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let low = (middle << 16u) | (p0 & 0xFFFFu);
    let high = p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u);
    return vec2<u32>(low, high);
}

fn abs_u32(value: i32) -> u32 {
    if (value < 0) {
        return 0u - bitcast<u32>(value);
    }
    return bitcast<u32>(value);
}

fn abs_i32(value: i32) -> i32 {
    if (value < I32_MIN) {
        return I32_MAX;
    }
    if (value < 0) {
        return -value;
    }
    return value;
}

fn sat_add(a: i32, b: i32) -> i32 {
    let sum = bitcast<i32>(bitcast<u32>(a) + bitcast<u32>(b));
    if (a > 0 && b > 0 && sum < 0) {
        return I32_MAX;
    }
    if (a < 0 && b < 0 && sum >= 0) {
        return I32_MIN;
    }
    return sum;
}

fn sat_sub(a: i32, b: i32) -> i32 {
    if (b == I32_MIN) {
        return I32_MAX;
    }
    return sat_add(a, -b);
}

fn sat_neg(a: i32) -> i32 {
    if (a <= I32_MIN) {
        return I32_MAX;
    }
    return -a;
}

// Q16.16 * Q16.16 -> Q16.16, round half away from zero, saturating.
fn mul_q16(a: i32, b: i32) -> i32 {
    let negative = (a < 0) != (b < 0);
    let wide = wide_mul(abs_u32(a), abs_u32(b));
    var low = wide.x;
    var high = wide.y;
    let bumped = low + 0x8000u;
    if (bumped < low) {
        high = high + 1u;
    }
    if (high >= 0x8000u) {
        if (negative) {
            return I32_MIN;
        }
        return I32_MAX;
    }
    let magnitude = (high << 16u) | ((bumped) >> 16u);
    let value = bitcast<i32>(magnitude);
    if (negative) {
        return -value;
    }
    return value;
}

// Q16.16 / Q16.16 -> Q16.16 (truncating toward zero), saturating.
fn div_q16(numerator: i32, denominator: i32) -> i32 {
    if (denominator == 0) {
        return 0;
    }
    let negative = (numerator < 0) != (denominator < 0);
    let dividend = abs_u32(numerator);
    let divisor = abs_u32(denominator);
    var remainder_high = 0u;
    var remainder_low = 0u;
    var quotient = 0u;
    var overflow = false;
    // Long division of `dividend << 16` (47 significant bits) by `divisor`.
    for (var step = 0u; step < 48u; step = step + 1u) {
        let bit_index = 47u - step;
        var bit = 0u;
        if (bit_index >= 16u) {
            bit = (dividend >> (bit_index - 16u)) & 1u;
        }
        remainder_high = (remainder_high << 1u) | (remainder_low >> 31u);
        remainder_low = (remainder_low << 1u) | bit;
        if (quotient >= 0x80000000u) {
            overflow = true;
        }
        quotient = quotient << 1u;
        if (remainder_high != 0u || remainder_low >= divisor) {
            if (remainder_low < divisor) {
                remainder_high = remainder_high - 1u;
            }
            remainder_low = remainder_low - divisor;
            quotient = quotient | 1u;
        }
    }
    if (overflow || quotient >= 0x80000000u) {
        if (negative) {
            return I32_MIN;
        }
        return I32_MAX;
    }
    let value = bitcast<i32>(quotient);
    if (negative) {
        return -value;
    }
    return value;
}

// isqrt of the unsigned 64-bit value `high * 2^32 + low`, digit by digit.
fn isqrt_wide(low: u32, high: u32) -> u32 {
    var remainder_high = 0u;
    var remainder_low = 0u;
    var root = 0u;
    for (var step = 0u; step < 32u; step = step + 1u) {
        let shift = 62u - 2u * step;
        var pair = 0u;
        if (shift >= 32u) {
            pair = (high >> (shift - 32u)) & 3u;
        } else {
            pair = (low >> shift) & 3u;
        }
        remainder_high = (remainder_high << 2u) | (remainder_low >> 30u);
        remainder_low = (remainder_low << 2u) | pair;
        root = root << 1u;
        let trial = (root << 1u) | 1u;
        if (remainder_high != 0u || remainder_low >= trial) {
            if (remainder_low < trial) {
                remainder_high = remainder_high - 1u;
            }
            remainder_low = remainder_low - trial;
            root = root | 1u;
        }
    }
    return root;
}

// Length of (x, y) in Q16.16; the squares are Q32.32, so this is exact up to
// the integer square root's floor.
fn length2_q16(x: i32, y: i32) -> i32 {
    let x_wide = wide_mul(abs_u32(x), abs_u32(x));
    let y_wide = wide_mul(abs_u32(y), abs_u32(y));
    let low = x_wide.x + y_wide.x;
    var high = x_wide.y + y_wide.y;
    if (low < x_wide.x) {
        high = high + 1u;
    }
    let root = isqrt_wide(low, high);
    if (root >= 0x80000000u) {
        return I32_MAX;
    }
    return bitcast<i32>(root);
}

// ---------------------------------------------------------------------------
// Vector primitives, each product rounded once
// ---------------------------------------------------------------------------

fn dot_q16(a: vec3<i32>, b: vec3<i32>) -> i32 {
    return sat_add(sat_add(mul_q16(a.x, b.x), mul_q16(a.y, b.y)), mul_q16(a.z, b.z));
}

fn cross_q16(a: vec3<i32>, b: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(
        sat_sub(mul_q16(a.y, b.z), mul_q16(a.z, b.y)),
        sat_sub(mul_q16(a.z, b.x), mul_q16(a.x, b.z)),
        sat_sub(mul_q16(a.x, b.y), mul_q16(a.y, b.x)),
    );
}

fn scale_q16(v: vec3<i32>, factor: i32) -> vec3<i32> {
    return vec3<i32>(mul_q16(v.x, factor), mul_q16(v.y, factor), mul_q16(v.z, factor));
}

fn add3(a: vec3<i32>, b: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(sat_add(a.x, b.x), sat_add(a.y, b.y), sat_add(a.z, b.z));
}

fn sub3(a: vec3<i32>, b: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(sat_sub(a.x, b.x), sat_sub(a.y, b.y), sat_sub(a.z, b.z));
}

fn mat_vec(row0: vec3<i32>, row1: vec3<i32>, row2: vec3<i32>, v: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(dot_q16(row0, v), dot_q16(row1, v), dot_q16(row2, v));
}

fn max_i32(a: i32, b: i32) -> i32 {
    if (a > b) {
        return a;
    }
    return b;
}

fn min_i32(a: i32, b: i32) -> i32 {
    if (a < b) {
        return a;
    }
    return b;
}

// ---------------------------------------------------------------------------
// Solver state
// ---------------------------------------------------------------------------

struct BodyPair {
    linear_a: vec3<i32>,
    angular_a: vec3<i32>,
    linear_b: vec3<i32>,
    angular_b: vec3<i32>,
    radius_a: vec3<i32>,
    radius_b: vec3<i32>,
}

struct ContactData {
    normal: vec3<i32>,
    basis0: vec3<i32>,
    basis1: vec3<i32>,
    inertia_a0: vec3<i32>,
    inertia_a1: vec3<i32>,
    inertia_a2: vec3<i32>,
    inertia_b0: vec3<i32>,
    inertia_b1: vec3<i32>,
    inertia_b2: vec3<i32>,
    inverse_mass_a: i32,
    inverse_mass_b: i32,
    mass_normal: i32,
    mass_tangent0: i32,
    mass_tangent1: i32,
    restitution_target: i32,
    penetration: i32,
    static_friction: i32,
    dynamic_friction: i32,
}

// `v_b + w_b x r_b - v_a - w_a x r_a`, associated exactly as the CPU does.
fn relative_velocity(contact: ContactData, bodies: BodyPair) -> vec3<i32> {
    let angular_a = cross_q16(bodies.angular_a, bodies.radius_a);
    let angular_b = cross_q16(bodies.angular_b, bodies.radius_b);
    return sub3(sub3(add3(bodies.linear_b, angular_b), bodies.linear_a), angular_a);
}

// `v += impulse * inverse_mass`, `w += inverse_inertia * (r x impulse)` for
// the movable bodies, with body_a receiving the negated impulse. Body-local
// inverse mass and inverse inertia are zero for immovable bodies, so applying
// to them is an exact no-op and no movable flag is needed.
fn apply_solve_impulse(
    contact: ContactData,
    bodies: ptr<function, BodyPair>,
    normal_impulse: i32,
    tangent_impulse: vec2<i32>,
) {
    let linear = add3(
        scale_q16(contact.normal, normal_impulse),
        add3(scale_q16(contact.basis0, tangent_impulse.x), scale_q16(contact.basis1, tangent_impulse.y)),
    );
    let lever_b = cross_q16((*bodies).radius_b, linear);
    (*bodies).linear_b = add3((*bodies).linear_b, scale_q16(linear, contact.inverse_mass_b));
    (*bodies).angular_b = add3(
        (*bodies).angular_b,
        mat_vec(contact.inertia_b0, contact.inertia_b1, contact.inertia_b2, lever_b),
    );
    let lever_a = cross_q16((*bodies).radius_a, linear);
    (*bodies).linear_a = sub3((*bodies).linear_a, scale_q16(linear, contact.inverse_mass_a));
    (*bodies).angular_a = sub3(
        (*bodies).angular_a,
        mat_vec(contact.inertia_a0, contact.inertia_a1, contact.inertia_a2, lever_a),
    );
}

@compute @workgroup_size(64)
fn sdf_sphere_solve_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let contact_count = bitcast<u32>(uniforms[1].z);
    if (id.x >= contact_count) {
        return;
    }
    let baumgarte = uniforms[0].x;
    let slop = uniforms[0].y;
    let position_budget = uniforms[0].z;
    let max_iterations = bitcast<u32>(uniforms[0].w);
    let velocity_iterations = bitcast<u32>(uniforms[1].x);
    let position_rounds = bitcast<u32>(uniforms[1].y);

    let base = id.x * ROWS_IN;
    let handles = contacts[base + ROW_HANDLES];
    let normal = contacts[base + ROW_NORMAL].xyz;
    let basis0 = contacts[base + ROW_BASIS0].xyz;
    let basis1 = contacts[base + ROW_BASIS1].xyz;
    let mass = contacts[base + ROW_MASS];
    let surface = contacts[base + ROW_SURFACE];
    let warm = contacts[base + ROW_WARM];

    let contact = ContactData(
        normal,
        basis0,
        basis1,
        contacts[base + ROW_INERTIA_A0].xyz,
        contacts[base + ROW_INERTIA_A1].xyz,
        contacts[base + ROW_INERTIA_A2].xyz,
        contacts[base + ROW_INERTIA_B0].xyz,
        contacts[base + ROW_INERTIA_B1].xyz,
        contacts[base + ROW_INERTIA_B2].xyz,
        contacts[base + ROW_INERTIA_A0].w,
        contacts[base + ROW_INERTIA_B0].w,
        mass.x,
        mass.y,
        mass.z,
        mass.w,
        surface.x,
        surface.y,
        surface.z,
    );

    var bodies: BodyPair;
    bodies.linear_a = contacts[base + ROW_LINEAR_A].xyz;
    bodies.angular_a = contacts[base + ROW_ANGULAR_A].xyz;
    bodies.linear_b = contacts[base + ROW_LINEAR_B].xyz;
    bodies.angular_b = contacts[base + ROW_ANGULAR_B].xyz;
    bodies.radius_a = contacts[base + ROW_RA].xyz;
    bodies.radius_b = contacts[base + ROW_RB].xyz;

    var normal_impulse = warm.x;
    var tangent_impulse = vec2<i32>(warm.y, warm.z);
    var max_delta = 0;
    var sweeps = 0u;
    var applied_correction = 0;
    var corrections: array<i32, 8>;
    for (var round = 0u; round < position_rounds; round = round + 1u) {
        if (round >= MAX_ROUNDS) {
            break;
        }
        // Warm start: the CPU applies the stored total impulse before the
        // first sweep, so the sweep sees the post-warm-start velocity.
        if (round == 0u && (normal_impulse > 0 || tangent_impulse.x != 0 || tangent_impulse.y != 0)) {
            apply_solve_impulse(contact, &bodies, normal_impulse, tangent_impulse);
        }
        for (var sweep = 0u; sweep < velocity_iterations; sweep = sweep + 1u) {
            if (sweeps >= max_iterations) {
                break;
            }
            // Normal channel: clamped accumulated impulse.
            let velocity = relative_velocity(contact, bodies);
            let normal_velocity = dot_q16(velocity, contact.normal);
            let lambda = sat_neg(mul_q16(contact.mass_normal, sat_sub(normal_velocity, contact.restitution_target)));
            let updated = max_i32(sat_add(normal_impulse, lambda), 0);
            let delta = sat_sub(updated, normal_impulse);
            if (delta != 0) {
                apply_solve_impulse(contact, &bodies, delta, vec2<i32>(0, 0));
                max_delta = max_i32(max_delta, abs_i32(delta));
            }
            normal_impulse = updated;
            // Friction channel: static cone, else the dynamic cone magnitude.
            let swept = relative_velocity(contact, bodies);
            let tangent_velocity = vec2<i32>(dot_q16(swept, contact.basis0), dot_q16(swept, contact.basis1));
            var candidate = vec2<i32>(
                sat_sub(tangent_impulse.x, mul_q16(contact.mass_tangent0, tangent_velocity.x)),
                sat_sub(tangent_impulse.y, mul_q16(contact.mass_tangent1, tangent_velocity.y)),
            );
            let magnitude = length2_q16(candidate.x, candidate.y);
            let static_limit = mul_q16(contact.static_friction, normal_impulse);
            if (magnitude > static_limit) {
                let dynamic_limit = mul_q16(contact.dynamic_friction, normal_impulse);
                if (magnitude > 0) {
                    let scale = div_q16(dynamic_limit, magnitude);
                    candidate = vec2<i32>(mul_q16(candidate.x, scale), mul_q16(candidate.y, scale));
                } else {
                    candidate = vec2<i32>(0, 0);
                }
            }
            let tangent_delta = vec2<i32>(sat_sub(candidate.x, tangent_impulse.x), sat_sub(candidate.y, tangent_impulse.y));
            tangent_impulse = candidate;
            if (tangent_delta.x != 0 || tangent_delta.y != 0) {
                apply_solve_impulse(contact, &bodies, 0, tangent_delta);
                max_delta = max_i32(max_delta, max_i32(abs_i32(tangent_delta.x), abs_i32(tangent_delta.y)));
            }
            sweeps = sweeps + 1u;
        }
        // Baumgarte position pass, then the torque-arm refit the CPU performs
        // implicitly because `apply_impulse` recomputes `point - position`.
        let residual = max_i32(sat_sub(contact.penetration, applied_correction), 0);
        let depth = max_i32(sat_sub(residual, slop), 0);
        let remaining = max_i32(sat_sub(position_budget, applied_correction), 0);
        let correction = min_i32(mul_q16(baumgarte, depth), remaining);
        if (correction > 0) {
            let total = sat_add(contact.inverse_mass_a, contact.inverse_mass_b);
            if (total > 0) {
                applied_correction = sat_add(applied_correction, correction);
                corrections[round] = correction;
                // The CPU moves `position_a` by `-normal * correction * inv_a /
                // total`, and `r = point - position`, so the arm of body a grows
                // along the normal while the arm of body b shrinks by the same
                // rule. Both move opposite to their body's travel.
                if (contact.inverse_mass_a != 0) {
                    let moved = div_q16(mul_q16(correction, contact.inverse_mass_a), total);
                    bodies.radius_a = add3(bodies.radius_a, scale_q16(contact.normal, moved));
                }
                if (contact.inverse_mass_b != 0) {
                    let moved = div_q16(mul_q16(correction, contact.inverse_mass_b), total);
                    bodies.radius_b = sub3(bodies.radius_b, scale_q16(contact.normal, moved));
                }
            }
        }
    }

    let out_base = id.x * ROWS_OUT;
    results[out_base] = handles;
    results[out_base + 1u] = vec4<i32>(normal_impulse, tangent_impulse.x, tangent_impulse.y, max_delta);
    results[out_base + 2u] = vec4<i32>(corrections[0], corrections[1], corrections[2], corrections[3]);
    results[out_base + 3u] = vec4<i32>(corrections[4], corrections[5], corrections[6], corrections[7]);
    results[out_base + 4u] = vec4<i32>(bodies.linear_a, 0);
    results[out_base + 5u] = vec4<i32>(bodies.angular_a, 0);
    results[out_base + 6u] = vec4<i32>(bodies.linear_b, 0);
    results[out_base + 7u] = vec4<i32>(bodies.angular_b, 0);
    results[out_base + 8u] = vec4<i32>(
        bitcast<i32>(sweeps),
        bitcast<i32>(position_rounds),
        select(0, 1, normal_impulse > 0 || tangent_impulse.x != 0 || tangent_impulse.y != 0),
        0,
    );
}
