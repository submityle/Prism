//! CPU golden twin of the SDF sphere-batch GPU solve.
//!
//! Per `docs/CODE_RULES.md` §8.1 and §8.2 this module is test-only, is not
//! reachable from the production `src/` path, and exists so a device result can
//! be compared against an independent implementation of the same contract.
//!
//! There are two twins, because a device diff has two independent components.
//!
//! * [`solve_f32`] is a faithful `f32` transcription of one
//!   `SdfContactCache::solve` tick, restricted to the SDF sphere batch path: the
//!   warm-start projection of `build_solve_point`, then `velocity_sweep`
//!   (normal channel, then the static/dynamic Coulomb friction channel) and
//!   `position_pass` per round, with the torque arm refitted from the moved
//!   position exactly as `ForceAccumulator::apply_impulse` does. It is fed the
//!   same per-contact constants the host pre-derived, so the comparison covers
//!   the sweep, the friction cone and the position pass, and not the contact
//!   generation that produced those constants.
//!
//! * [`solve_fixed`] is the integer twin of the kernel: it consumes the same
//!   packed `Q16.16` records and repeats the kernel's arithmetic
//!   (`mul_q16` round-half-away-from-zero, truncating `div_q16`, saturating
//!   add/sub, exact integer square root) widened to `i64`. Its output is
//!   expected to be **bit-identical** to the device bytes; a non-zero diff
//!   means the kernel and this file disagree, not that quantization lost
//!   precision.
//!
//! Comparison relations the tests assert:
//!
//! * device bytes == [`solve_fixed`] bytes, exactly, for every fixture;
//! * |[`solve_fixed`] - [`solve_f32`]| <= the documented per-field tolerance,
//!   which is the quantization bound of [`prism_world_gpu::SdfSphereSolveTolerance`].
//!
//! The gap between the two twins is therefore the only approximation in the
//! system, and it is measured rather than assumed.

#![allow(
    dead_code,
    reason = "both entry points are exposed and different test binaries use different parts"
)]

use prism_world_gpu::{
    encode_contacts, SdfSphereSolveConfig, SdfSphereSolveContact, SdfSphereSolveContactRecord,
    SdfSphereSolveError, SdfSphereSolveResult, SdfSphereSolveResultRecord, SdfSphereSolveWord,
    SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS,
};

const I32_MAX: i64 = 2_147_483_647;
const I32_MIN: i64 = -2_147_483_647;

fn clamp_wide(value: i64) -> i32 {
    value.clamp(I32_MIN, I32_MAX) as i32
}

fn sat_add(left: i32, right: i32) -> i32 {
    clamp_wide(i64::from(left) + i64::from(right))
}

fn sat_sub(left: i32, right: i32) -> i32 {
    clamp_wide(i64::from(left) - i64::from(right))
}

fn sat_neg(value: i32) -> i32 {
    clamp_wide(-i64::from(value))
}

fn abs_i32(value: i32) -> i32 {
    clamp_wide(i64::from(value).abs())
}

/// `Q16.16 * Q16.16 -> Q16.16`, rounding half away from zero and saturating.
fn mul_q16(left: i32, right: i32) -> i32 {
    let product = i64::from(left) * i64::from(right);
    let negative = product < 0;
    let rounded = (product.unsigned_abs() + 0x8000) >> 16;
    if rounded > I32_MAX as u64 {
        return if negative {
            I32_MIN as i32
        } else {
            I32_MAX as i32
        };
    }
    let magnitude = i64::try_from(rounded).unwrap_or(I32_MAX);
    clamp_wide(if negative { -magnitude } else { magnitude })
}

/// `Q16.16 / Q16.16 -> Q16.16`, truncating toward zero and saturating.
fn div_q16(numerator: i32, denominator: i32) -> i32 {
    if denominator == 0 {
        return 0;
    }
    let negative = (numerator < 0) != (denominator < 0);
    let dividend = u64::from(numerator.unsigned_abs()) << 16;
    let divisor = u64::from(denominator.unsigned_abs());
    let quotient = dividend / divisor;
    if quotient > I32_MAX as u64 {
        return if negative {
            I32_MIN as i32
        } else {
            I32_MAX as i32
        };
    }
    let magnitude = i64::try_from(quotient).unwrap_or(I32_MAX);
    clamp_wide(if negative { -magnitude } else { magnitude })
}

/// Exact integer square root by Newton descent, no float involved.
fn isqrt_u64(value: u64) -> u64 {
    if value < 2 {
        return value;
    }
    let mut guess = 1_u64 << (64 - value.leading_zeros()).div_ceil(2);
    loop {
        let next = (guess + value / guess) / 2;
        if next >= guess {
            return guess;
        }
        guess = next;
    }
}

/// Length of a two-vector in `Q16.16`, saturating at the top of the range.
fn length2_q16(first: i32, second: i32) -> i32 {
    let sum = u64::from(first.unsigned_abs()) * u64::from(first.unsigned_abs())
        + u64::from(second.unsigned_abs()) * u64::from(second.unsigned_abs());
    let root = isqrt_u64(sum);
    if root > I32_MAX as u64 {
        I32_MAX as i32
    } else {
        i32::try_from(root).unwrap_or(I32_MAX as i32)
    }
}

fn dot_q16(left: [i32; 3], right: [i32; 3]) -> i32 {
    sat_add(
        sat_add(mul_q16(left[0], right[0]), mul_q16(left[1], right[1])),
        mul_q16(left[2], right[2]),
    )
}

fn cross_q16(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        sat_sub(mul_q16(left[1], right[2]), mul_q16(left[2], right[1])),
        sat_sub(mul_q16(left[2], right[0]), mul_q16(left[0], right[2])),
        sat_sub(mul_q16(left[0], right[1]), mul_q16(left[1], right[0])),
    ]
}

fn scale3(value: [i32; 3], factor: i32) -> [i32; 3] {
    [
        mul_q16(value[0], factor),
        mul_q16(value[1], factor),
        mul_q16(value[2], factor),
    ]
}

fn add3(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        sat_add(left[0], right[0]),
        sat_add(left[1], right[1]),
        sat_add(left[2], right[2]),
    ]
}

fn sub3(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        sat_sub(left[0], right[0]),
        sat_sub(left[1], right[1]),
        sat_sub(left[2], right[2]),
    ]
}

fn mat_vec(rows: [[i32; 3]; 3], value: [i32; 3]) -> [i32; 3] {
    [
        dot_q16(rows[0], value),
        dot_q16(rows[1], value),
        dot_q16(rows[2], value),
    ]
}

fn record_word(record: &SdfSphereSolveContactRecord, row: usize, column: usize) -> i32 {
    record.word(row, column).unwrap_or(0)
}

fn record_row(record: &SdfSphereSolveContactRecord, row: usize) -> [i32; 3] {
    [
        record_word(record, row, 0),
        record_word(record, row, 1),
        record_word(record, row, 2),
    ]
}

// ---------------------------------------------------------------------------
// Integer twin: the kernel's arithmetic, widened to i64
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FixedPoint {
    handles: [i32; 4],
    normal: [i32; 3],
    basis: [[i32; 3]; 2],
    radius_a: [i32; 3],
    radius_b: [i32; 3],
    linear_a: [i32; 3],
    angular_a: [i32; 3],
    linear_b: [i32; 3],
    angular_b: [i32; 3],
    inertia_a: [[i32; 3]; 3],
    inertia_b: [[i32; 3]; 3],
    inverse_mass_a: i32,
    inverse_mass_b: i32,
    mass_normal: i32,
    mass_tangent: [i32; 2],
    restitution_target: i32,
    penetration: i32,
    static_friction: i32,
    dynamic_friction: i32,
    normal_impulse: i32,
    tangent_impulse: [i32; 2],
    applied_correction: i32,
    corrections: [i32; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize],
    sweeps: u32,
    max_delta: i32,
}

impl FixedPoint {
    fn from_record(record: &SdfSphereSolveContactRecord) -> Self {
        Self {
            handles: [
                record_word(record, 0, 0),
                record_word(record, 0, 1),
                record_word(record, 0, 2),
                record_word(record, 0, 3),
            ],
            normal: record_row(record, 1),
            basis: [record_row(record, 2), record_row(record, 3)],
            radius_a: record_row(record, 4),
            radius_b: record_row(record, 5),
            linear_a: record_row(record, 6),
            angular_a: record_row(record, 7),
            linear_b: record_row(record, 8),
            angular_b: record_row(record, 9),
            inertia_a: [
                record_row(record, 10),
                record_row(record, 11),
                record_row(record, 12),
            ],
            inertia_b: [
                record_row(record, 13),
                record_row(record, 14),
                record_row(record, 15),
            ],
            inverse_mass_a: record_word(record, 10, 3),
            inverse_mass_b: record_word(record, 13, 3),
            mass_normal: record_word(record, 16, 0),
            mass_tangent: [record_word(record, 16, 1), record_word(record, 16, 2)],
            restitution_target: record_word(record, 16, 3),
            penetration: record_word(record, 17, 0),
            static_friction: record_word(record, 17, 1),
            dynamic_friction: record_word(record, 17, 2),
            normal_impulse: record_word(record, 18, 0),
            tangent_impulse: [record_word(record, 18, 1), record_word(record, 18, 2)],
            applied_correction: 0,
            corrections: [0; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize],
            sweeps: 0,
            max_delta: 0,
        }
    }

    fn relative_velocity(&self) -> [i32; 3] {
        let angular_a = cross_q16(self.angular_a, self.radius_a);
        let angular_b = cross_q16(self.angular_b, self.radius_b);
        sub3(
            sub3(add3(self.linear_b, angular_b), self.linear_a),
            angular_a,
        )
    }

    fn apply_impulse(&mut self, normal_impulse: i32, tangent_impulse: [i32; 2]) {
        let linear = add3(
            scale3(self.normal, normal_impulse),
            add3(
                scale3(self.basis[0], tangent_impulse[0]),
                scale3(self.basis[1], tangent_impulse[1]),
            ),
        );
        let lever_b = cross_q16(self.radius_b, linear);
        self.linear_b = add3(self.linear_b, scale3(linear, self.inverse_mass_b));
        self.angular_b = add3(self.angular_b, mat_vec(self.inertia_b, lever_b));
        let lever_a = cross_q16(self.radius_a, linear);
        self.linear_a = sub3(self.linear_a, scale3(linear, self.inverse_mass_a));
        self.angular_a = sub3(self.angular_a, mat_vec(self.inertia_a, lever_a));
    }

    fn sweep(&mut self) {
        let velocity = self.relative_velocity();
        let normal_velocity = dot_q16(velocity, self.normal);
        let lambda = sat_neg(mul_q16(
            self.mass_normal,
            sat_sub(normal_velocity, self.restitution_target),
        ));
        let updated = sat_add(self.normal_impulse, lambda).max(0);
        let delta = sat_sub(updated, self.normal_impulse);
        if delta != 0 {
            self.apply_impulse(delta, [0, 0]);
            self.max_delta = self.max_delta.max(abs_i32(delta));
        }
        self.normal_impulse = updated;

        let velocity = self.relative_velocity();
        let tangent_velocity = [
            dot_q16(velocity, self.basis[0]),
            dot_q16(velocity, self.basis[1]),
        ];
        let mut candidate = [
            sat_sub(
                self.tangent_impulse[0],
                mul_q16(self.mass_tangent[0], tangent_velocity[0]),
            ),
            sat_sub(
                self.tangent_impulse[1],
                mul_q16(self.mass_tangent[1], tangent_velocity[1]),
            ),
        ];
        let magnitude = length2_q16(candidate[0], candidate[1]);
        let static_limit = mul_q16(self.static_friction, self.normal_impulse);
        if magnitude > static_limit {
            let dynamic_limit = mul_q16(self.dynamic_friction, self.normal_impulse);
            if magnitude > 0 {
                let scale = div_q16(dynamic_limit, magnitude);
                candidate = [mul_q16(candidate[0], scale), mul_q16(candidate[1], scale)];
            } else {
                candidate = [0, 0];
            }
        }
        let tangent_delta = [
            sat_sub(candidate[0], self.tangent_impulse[0]),
            sat_sub(candidate[1], self.tangent_impulse[1]),
        ];
        self.tangent_impulse = candidate;
        if tangent_delta != [0, 0] {
            self.apply_impulse(0, tangent_delta);
            self.max_delta = self
                .max_delta
                .max(abs_i32(tangent_delta[0]))
                .max(abs_i32(tangent_delta[1]));
        }
        self.sweeps = self.sweeps.saturating_add(1);
    }

    fn position_pass(&mut self, baumgarte: i32, slop: i32, budget: i32, round: usize) {
        let residual = sat_sub(self.penetration, self.applied_correction).max(0);
        let depth = sat_sub(residual, slop).max(0);
        let remaining = sat_sub(budget, self.applied_correction).max(0);
        let correction = mul_q16(baumgarte, depth).min(remaining);
        if correction <= 0 {
            return;
        }
        let total = sat_add(self.inverse_mass_a, self.inverse_mass_b);
        if total <= 0 {
            return;
        }
        self.applied_correction = sat_add(self.applied_correction, correction);
        if let Some(slot) = self.corrections.get_mut(round) {
            *slot = correction;
        }
        if self.inverse_mass_a != 0 {
            let moved = div_q16(mul_q16(correction, self.inverse_mass_a), total);
            self.radius_a = add3(self.radius_a, scale3(self.normal, moved));
        }
        if self.inverse_mass_b != 0 {
            let moved = div_q16(mul_q16(correction, self.inverse_mass_b), total);
            self.radius_b = sub3(self.radius_b, scale3(self.normal, moved));
        }
    }

    fn to_record(self, position_rounds: u32) -> SdfSphereSolveResultRecord {
        let corrections = self.corrections;
        let mut rows = [SdfSphereSolveWord::new([0; 4]); 9];
        rows[0] = SdfSphereSolveWord::new(self.handles);
        rows[1] = SdfSphereSolveWord::new([
            self.normal_impulse,
            self.tangent_impulse[0],
            self.tangent_impulse[1],
            self.max_delta,
        ]);
        rows[2] = SdfSphereSolveWord::new([
            corrections[0],
            corrections[1],
            corrections[2],
            corrections[3],
        ]);
        rows[3] = SdfSphereSolveWord::new([
            corrections[4],
            corrections[5],
            corrections[6],
            corrections[7],
        ]);
        rows[4] =
            SdfSphereSolveWord::new([self.linear_a[0], self.linear_a[1], self.linear_a[2], 0]);
        rows[5] =
            SdfSphereSolveWord::new([self.angular_a[0], self.angular_a[1], self.angular_a[2], 0]);
        rows[6] =
            SdfSphereSolveWord::new([self.linear_b[0], self.linear_b[1], self.linear_b[2], 0]);
        rows[7] =
            SdfSphereSolveWord::new([self.angular_b[0], self.angular_b[1], self.angular_b[2], 0]);
        let applied = i32::from(self.normal_impulse > 0)
            | i32::from(self.tangent_impulse[0] != 0 || self.tangent_impulse[1] != 0);
        rows[8] = SdfSphereSolveWord::new([
            i32::try_from(self.sweeps).unwrap_or(i32::MAX),
            i32::try_from(position_rounds).unwrap_or(i32::MAX),
            applied,
            0,
        ]);
        SdfSphereSolveResultRecord { rows }
    }
}

/// Runs the integer twin of the kernel over a whole batch.
///
/// # Errors
///
/// Returns the packing errors of [`encode_contacts`] and of
/// [`SdfSphereSolveConfig::encode`].
pub fn solve_fixed(
    contacts: &[SdfSphereSolveContact],
    config: &SdfSphereSolveConfig,
) -> Result<Vec<SdfSphereSolveResultRecord>, SdfSphereSolveError> {
    let records = encode_contacts(contacts)?;
    let count =
        u32::try_from(records.len()).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?;
    let uniforms = config.encode(count)?;
    let baumgarte = uniforms[0];
    let slop = uniforms[1];
    let budget = uniforms[2];
    let max_iterations = u32::try_from(uniforms[3]).unwrap_or(0);
    let velocity_iterations = u32::try_from(uniforms[4]).unwrap_or(0);
    let position_rounds = u32::try_from(uniforms[5]).unwrap_or(0);
    let mut solved = Vec::with_capacity(records.len());
    for record in &records {
        let mut point = FixedPoint::from_record(record);
        for round in 0..position_rounds {
            if round == 0
                && (point.normal_impulse > 0
                    || point.tangent_impulse[0] != 0
                    || point.tangent_impulse[1] != 0)
            {
                let warm = point.normal_impulse;
                let tangent = point.tangent_impulse;
                point.apply_impulse(warm, tangent);
            }
            for _ in 0..velocity_iterations {
                if point.sweeps >= max_iterations {
                    break;
                }
                point.sweep();
            }
            point.position_pass(baumgarte, slop, budget, round as usize);
        }
        solved.push(point.to_record(position_rounds));
    }
    Ok(solved)
}

// ---------------------------------------------------------------------------
// f32 twin: the CPU solve
// ---------------------------------------------------------------------------

fn dot3(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn scale_f3(value: [f32; 3], factor: f32) -> [f32; 3] {
    [value[0] * factor, value[1] * factor, value[2] * factor]
}

fn add_f3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

fn sub_f3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn mat_f3(rows: [[f32; 3]; 3], value: [f32; 3]) -> [f32; 3] {
    [
        dot3(rows[0], value),
        dot3(rows[1], value),
        dot3(rows[2], value),
    ]
}

#[derive(Clone, Copy, Default)]
struct FloatPoint {
    handles: [u32; 4],
    body_a: usize,
    body_b: usize,
    normal: [f32; 3],
    basis: [[f32; 3]; 2],
    radius_a: [f32; 3],
    radius_b: [f32; 3],
    linear_a: [f32; 3],
    angular_a: [f32; 3],
    linear_b: [f32; 3],
    angular_b: [f32; 3],
    inertia_a: [[f32; 3]; 3],
    inertia_b: [[f32; 3]; 3],
    inv_mass_a: f32,
    inv_mass_b: f32,
    movable_a: bool,
    movable_b: bool,
    mass_normal: f32,
    mass_tangent: [f32; 2],
    restitution_target: f32,
    penetration: f32,
    static_friction: f32,
    dynamic_friction: f32,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
    applied_correction: f32,
    corrections: [f32; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize],
    max_delta: f32,
    sweeps: u32,
    rounds: u32,
}

impl FloatPoint {
    fn from_contact(contact: &SdfSphereSolveContact) -> Self {
        let basis = contact.basis;
        let previous = add_f3(
            add_f3(
                scale_f3(contact.normal, contact.warm_normal),
                scale_f3(basis[0], contact.warm_tangent[0]),
            ),
            scale_f3(basis[1], contact.warm_tangent[1]),
        );
        // `build_solve_point` projects the stored world impulse back onto the
        // current frame and clamps the tangent part to the static cone.
        let normal_impulse = dot3(previous, contact.normal).max(0.0);
        let mut tangent_impulse = [dot3(previous, basis[0]), dot3(previous, basis[1])];
        let static_limit = contact.static_friction * normal_impulse;
        let magnitude = (tangent_impulse[0] * tangent_impulse[0]
            + tangent_impulse[1] * tangent_impulse[1])
            .sqrt();
        if magnitude > static_limit {
            let scale = if magnitude > 0.0 {
                static_limit / magnitude
            } else {
                0.0
            };
            tangent_impulse = [tangent_impulse[0] * scale, tangent_impulse[1] * scale];
        }
        Self {
            handles: contact.handles,
            body_a: contact.handles[0] as usize,
            body_b: contact.handles[2] as usize,
            normal: contact.normal,
            basis,
            radius_a: contact.radius_a,
            radius_b: contact.radius_b,
            linear_a: contact.linear_a,
            angular_a: contact.angular_a,
            linear_b: contact.linear_b,
            angular_b: contact.angular_b,
            inertia_a: contact.inertia_a,
            inertia_b: contact.inertia_b,
            inv_mass_a: contact.inverse_mass_a,
            inv_mass_b: contact.inverse_mass_b,
            movable_a: contact.inverse_mass_a != 0.0
                || contact.inertia_a[0] != [0.0; 3]
                || contact.inertia_a[1] != [0.0; 3]
                || contact.inertia_a[2] != [0.0; 3],
            movable_b: contact.inverse_mass_b != 0.0
                || contact.inertia_b[0] != [0.0; 3]
                || contact.inertia_b[1] != [0.0; 3]
                || contact.inertia_b[2] != [0.0; 3],
            mass_normal: contact.mass_normal,
            mass_tangent: contact.mass_tangent,
            restitution_target: contact.restitution_target,
            penetration: contact.penetration,
            static_friction: contact.static_friction,
            dynamic_friction: contact.dynamic_friction,
            normal_impulse,
            tangent_impulse,
            applied_correction: 0.0,
            corrections: [0.0; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize],
            max_delta: 0.0,
            sweeps: 0,
            rounds: 0,
        }
    }

    fn relative_velocity(&self) -> [f32; 3] {
        let angular_a = cross3(self.angular_a, self.radius_a);
        let angular_b = cross3(self.angular_b, self.radius_b);
        sub_f3(
            sub_f3(add_f3(self.linear_b, angular_b), self.linear_a),
            angular_a,
        )
    }

    /// Mirrors `apply_solve_impulse`: body B takes the impulse, body A its
    /// negation, and each body's torque arm is `point - position`.
    fn apply_impulse(&mut self, normal_impulse: f32, tangent_impulse: [f32; 2]) {
        let linear = add_f3(
            scale_f3(self.normal, normal_impulse),
            add_f3(
                scale_f3(self.basis[0], tangent_impulse[0]),
                scale_f3(self.basis[1], tangent_impulse[1]),
            ),
        );
        if self.movable_b {
            let lever = cross3(self.radius_b, linear);
            self.linear_b = add_f3(self.linear_b, scale_f3(linear, self.inv_mass_b));
            self.angular_b = add_f3(self.angular_b, mat_f3(self.inertia_b, lever));
        }
        if self.movable_a {
            let lever = cross3(self.radius_a, linear);
            self.linear_a = sub_f3(self.linear_a, scale_f3(linear, self.inv_mass_a));
            self.angular_a = sub_f3(self.angular_a, mat_f3(self.inertia_a, lever));
        }
    }

    fn velocity_sweep(&mut self) {
        let velocity = self.relative_velocity();
        let normal_velocity = dot3(velocity, self.normal);
        let lambda = -self.mass_normal * (normal_velocity - self.restitution_target);
        let previous = self.normal_impulse;
        let updated = (previous + lambda).max(0.0);
        let delta = updated - previous;
        self.normal_impulse = updated;
        if delta != 0.0 {
            self.apply_impulse(delta, [0.0, 0.0]);
            self.max_delta = self.max_delta.max(delta.abs());
        }

        let velocity = self.relative_velocity();
        let tangent_velocity = [dot3(velocity, self.basis[0]), dot3(velocity, self.basis[1])];
        let candidate = [
            self.tangent_impulse[0] - self.mass_tangent[0] * tangent_velocity[0],
            self.tangent_impulse[1] - self.mass_tangent[1] * tangent_velocity[1],
        ];
        let magnitude = (candidate[0] * candidate[0] + candidate[1] * candidate[1]).sqrt();
        let static_limit = self.static_friction * self.normal_impulse;
        let limited = if magnitude <= static_limit {
            candidate
        } else {
            let dynamic_limit = self.dynamic_friction * self.normal_impulse;
            if magnitude > 0.0 {
                let scale = dynamic_limit / magnitude;
                [candidate[0] * scale, candidate[1] * scale]
            } else {
                [0.0, 0.0]
            }
        };
        let delta = [
            limited[0] - self.tangent_impulse[0],
            limited[1] - self.tangent_impulse[1],
        ];
        self.tangent_impulse = limited;
        if delta != [0.0, 0.0] {
            self.apply_impulse(0.0, delta);
            self.max_delta = self.max_delta.max(delta[0].abs()).max(delta[1].abs());
        }
        self.sweeps = self.sweeps.saturating_add(1);
    }

    fn position_pass(&mut self, baumgarte: f32, slop: f32, budget: f32, round: usize) {
        let residual = (self.penetration - self.applied_correction).max(0.0);
        let depth = (residual - slop).max(0.0);
        let remaining = (budget - self.applied_correction).max(0.0);
        let correction = (baumgarte * depth).min(remaining);
        if correction <= 0.0 {
            return;
        }
        let inv_a = if self.movable_a { self.inv_mass_a } else { 0.0 };
        let inv_b = if self.movable_b { self.inv_mass_b } else { 0.0 };
        let total = inv_a + inv_b;
        if total <= 0.0 {
            return;
        }
        if inv_a > 0.0 {
            self.radius_a = add_f3(
                self.radius_a,
                scale_f3(self.normal, correction * inv_a / total),
            );
        }
        if inv_b > 0.0 {
            self.radius_b = sub_f3(
                self.radius_b,
                scale_f3(self.normal, correction * inv_b / total),
            );
        }
        self.applied_correction += correction;
        if let Some(slot) = self.corrections.get_mut(round) {
            *slot = correction;
        }
    }

    fn into_result(self) -> SdfSphereSolveResult {
        SdfSphereSolveResult {
            handles: self.handles,
            normal_impulse: self.normal_impulse,
            tangent_impulse: self.tangent_impulse,
            max_impulse_delta: self.max_delta,
            corrections: self.corrections,
            linear_a: self.linear_a,
            angular_a: self.angular_a,
            linear_b: self.linear_b,
            angular_b: self.angular_b,
            sweeps: self.sweeps,
            rounds: self.rounds,
            warm_started: self.normal_impulse > 0.0
                || self.tangent_impulse[0] != 0.0
                || self.tangent_impulse[1] != 0.0,
        }
    }
}

/// Runs the `f32` twin of `SdfContactCache::solve` over a whole batch.
///
/// The ABI carries no warm-start scale, so the projection uses the CPU default
/// of `1.0`; `convergence_impulse_tolerance` is `0`, so the loop always spends
/// the full iteration budget exactly as the kernel does.
#[must_use]
pub fn solve_f32(
    contacts: &[SdfSphereSolveContact],
    config: &SdfSphereSolveConfig,
) -> Vec<SdfSphereSolveResult> {
    let baumgarte = config.baumgarte;
    let slop = config.penetration_slop_m;
    let budget = config.position_budget_m();
    let mut solved = Vec::with_capacity(contacts.len());
    for contact in contacts {
        let mut point = FloatPoint::from_contact(contact);
        for round in 0..config.position_rounds {
            if round == 0
                && (point.normal_impulse > 0.0
                    || point.tangent_impulse[0] != 0.0
                    || point.tangent_impulse[1] != 0.0)
            {
                let warm = point.normal_impulse;
                let tangent = point.tangent_impulse;
                point.apply_impulse(warm, tangent);
            }
            for _ in 0..config.velocity_iterations {
                if point.sweeps >= config.max_iterations {
                    break;
                }
                point.velocity_sweep();
            }
            point.position_pass(baumgarte, slop, budget, round as usize);
        }
        point.rounds = config.position_rounds;
        solved.push(point.into_result());
    }
    solved
}
