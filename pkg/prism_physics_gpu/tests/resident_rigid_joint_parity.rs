//! The ball-joint solve against a host twin written from the same arithmetic.
//!
//! The twin below is a transcription of `resident_rigid_joint.wgsl`'s point
//! constraint — the same effective-mass block, the same bias rate, the same
//! Jacobi relaxation, the same warm start — stepped with the same substep
//! schedule as `GpuResidentRigidWorld::step`. It is deliberately not a second
//! physics engine: where the device and the twin disagree, the shader is the
//! thing being tested, so the twin is written to be readable next to the WGSL
//! rather than to be fast or general.
//!
//! Comparisons are reported as distributions rather than a mean. A chain that
//! agrees to `1e-6` in the settled pose can still hide one body that is
//! centimetres out, and that one body is exactly the bug worth finding.
//!
//! The scene has no contacts at all: the spheres are further apart than their
//! diameter and there is no ground, so everything the bodies do comes from the
//! joint rows. Sleeping is pushed out of reach by the configuration so a settled
//! chain keeps responding to the solve for the whole run.

#![expect(
    clippy::disallowed_methods,
    reason = "the twin transcribes the shader's atan2 calls verbatim; libm determinism matters for \
              simulation code, not for a test-only twin that is checked against the device"
)]
#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the distributions the operator audits"
)]

use glam::{Mat3, Quat, Vec3};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentJoint, ResidentJointMotor,
    ResidentWorldConfig,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the joint parity test");
            None
        }
    }
}

const EPSILON: f32 = 1.1920929e-7;

// ---------------------------------------------------------------------------
// The host twin
// ---------------------------------------------------------------------------

fn q_mul(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
        a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

fn q_rot(q: Quat, v: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    let s = q.w;
    2.0 * u.dot(v) * u + (s * s - u.dot(u)) * v + 2.0 * s * u.cross(v)
}

fn q_conj(q: Quat) -> Quat {
    Quat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

fn q_normalize(q: Quat) -> Quat {
    let len = q.length();
    if len <= EPSILON {
        return Quat::IDENTITY;
    }
    Quat::from_xyzw(q.x / len, q.y / len, q.z / len, q.w / len)
}

/// `0.5 * q` for the small-angle rotation update both integrators use.
fn half(turn: Vec3) -> Quat {
    Quat::from_xyzw(turn.x * 0.5, turn.y * 0.5, turn.z * 0.5, 0.0)
}

fn damping(rate: f32, step: f32) -> f32 {
    (1.0 - rate * step).max(0.0)
}

/// One body of the twin, in the same terms the shader's `Body` uses.
#[derive(Clone, Copy)]
struct TwinBody {
    pos: Vec3,
    rot: Quat,
    lin: Vec3,
    ang: Vec3,
    inv_mass: f32,
    inv_inertia: Vec3,
}

impl TwinBody {
    fn frozen(&self) -> bool {
        self.inv_mass <= 0.0
    }

    fn inv_mass_of(&self) -> f32 {
        if self.frozen() { 0.0 } else { self.inv_mass }
    }

    fn inv_inertia_apply(&self, v: Vec3) -> Vec3 {
        let body = self.inv_inertia * q_rot(q_conj(self.rot), v);
        q_rot(self.rot, body)
    }

    fn arm(&self, local: Vec3) -> Vec3 {
        q_rot(self.rot, local)
    }

    fn arm_velocity(&self, arm: Vec3) -> Vec3 {
        self.lin + self.ang.cross(arm)
    }
}

/// One applied row, in the form both gathers consume: a linear impulse at the
/// anchors plus an explicit torque about each body's centre. Contact-style rows
/// derive the torques from their lever arms; the angular rows of a hinge, a stop
/// and a motor carry torque with no linear impulse at all.
struct Row {
    a: usize,
    b: usize,
    linear: Vec3,
    torque_a: Vec3,
    torque_b: Vec3,
}

impl Row {
    /// A row the anchors turn into torque, the shape `write_row` writes.
    fn at_anchors(a: usize, b: usize, impulse: Vec3, ra: Vec3, rb: Vec3) -> Row {
        Row {
            a,
            b,
            linear: impulse,
            torque_a: ra.cross(impulse),
            torque_b: rb.cross(impulse),
        }
    }

    /// A row that carries a pure torque, the shape `write_torque_row` writes.
    fn at_centres(a: usize, b: usize, torque: Vec3) -> Row {
        Row {
            a,
            b,
            linear: Vec3::ZERO,
            torque_a: torque,
            torque_b: torque,
        }
    }
}

/// One joint as the twin sees it: the authored data plus the derived hinge
/// direction the packer computes.
struct TwinJoint {
    a: usize,
    b: usize,
    anchor_a: Vec3,
    anchor_b: Vec3,
    rest_a: Quat,
    rest_b: Quat,
    revolute: bool,
    axis_a: Vec3,
    axis_b: Vec3,
    limit: Option<(f32, f32)>,
    cone: Option<f32>,
    motor: Option<ResidentJointMotor>,
    accumulated: Vec3,
    accumulated_angular: Vec3,
    fanout: f32,
}

/// The twin world: bodies, joints, and the schedule the device runs them with.
struct Twin {
    bodies: Vec<TwinBody>,
    joints: Vec<TwinJoint>,
    substep: f32,
    substeps: u32,
    velocity_iterations: u32,
    relax_iterations: u32,
    gravity: Vec3,
    linear_damping: f32,
    angular_damping: f32,
}

impl Twin {
    fn new(bodies: &[ResidentBody], joints: &[ResidentJoint], config: &ResidentWorldConfig) -> Twin {
        let bodies_out: Vec<TwinBody> = bodies
            .iter()
            .map(|body| TwinBody {
                pos: body.position,
                rot: body.orientation,
                lin: body.linear_velocity,
                ang: body.angular_velocity,
                inv_mass: body.inverse_mass,
                inv_inertia: body.inverse_inertia,
            })
            .collect();

        let mut fanout = vec![0u32; bodies.len()];
        let mut joints_out = Vec::with_capacity(joints.len());
        for joint in joints {
            let a = joint.body_a() as usize;
            let b = joint.body_b() as usize;
            let (anchor_a, anchor_b) = anchors_of(joint);
            fanout[a] += 1;
            if b != a {
                fanout[b] += 1;
            }
            let rest_a = q_normalize(bodies[a].orientation);
            let rest_b = q_normalize(bodies[b].orientation);
            let (revolute, axis_a, axis_b, limit, cone, motor) = match *joint {
                ResidentJoint::Ball { cone_limit, .. } => (
                    false,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    None,
                    cone_limit,
                    None,
                ),
                ResidentJoint::Revolute {
                    axis,
                    limit,
                    motor,
                    ..
                } => {
                    let axis_a = axis.normalize_or_zero();
                    // The packed table stores body b's axis already rotated into
                    // its own frame, so the hinge is collinear at construction.
                    let axis_b = q_rot(q_conj(rest_b), q_rot(rest_a, axis_a));
                    (true, axis_a, axis_b, limit, None, motor)
                }
            };
            joints_out.push(TwinJoint {
                a,
                b,
                anchor_a,
                anchor_b,
                rest_a,
                rest_b,
                revolute,
                axis_a,
                axis_b,
                limit,
                cone,
                motor,
                accumulated: Vec3::ZERO,
                accumulated_angular: Vec3::ZERO,
                fanout: 1.0,
            });
        }
        for joint in &mut joints_out {
            joint.fanout = (fanout[joint.a].max(fanout[joint.b]).max(1)) as f32;
        }

        Twin {
            substep: config.time_step / config.substeps as f32,
            substeps: config.substeps,
            velocity_iterations: config.velocity_iterations,
            relax_iterations: config.relax_iterations,
            gravity: config.gravity,
            linear_damping: config.linear_damping,
            angular_damping: config.angular_damping,
            bodies: bodies_out,
            joints: joints_out,
        }
    }

    fn step(&mut self) {
        for _ in 0..self.substeps {
            self.integrate_velocities();
            let warm = self.warm_start_rows();
            self.apply_rows(warm);
            for _ in 0..self.velocity_iterations {
                let rows = self.solve_rows(false);
                self.apply_rows(rows);
            }
            self.integrate_positions();
            let projection = self.project_rows();
            self.apply_position_rows(projection);
            for _ in 0..self.relax_iterations {
                // The relax pass applies the full correction, exactly as the
                // contact relax pass does: it is the last thing to touch the
                // velocity this substep, so under-relaxing it would leave
                // `1 - 1/fanout` of the residual (and of the warm-started
                // impulse that produced it) to survive into the next substep.
                let rows = self.solve_rows(true);
                self.apply_rows(rows);
            }
        }
    }

    /// The distance body b's anchor has drifted from body a's, the quantity the
    /// point constraint removes.
    fn integrate_velocities(&mut self) {
        let h = self.substep;
        let scale = damping(self.linear_damping, h);
        let spin = damping(self.angular_damping, h);
        for body in &mut self.bodies {
            if body.frozen() {
                continue;
            }
            body.lin = (body.lin + self.gravity * h) * scale;
            body.ang *= spin;
        }
    }

    fn integrate_positions(&mut self) {
        let h = self.substep;
        for body in &mut self.bodies {
            if body.frozen() {
                continue;
            }
            body.pos += body.lin * h;
            let omega = Quat::from_xyzw(body.ang.x, body.ang.y, body.ang.z, 0.0);
            if body.inv_inertia.x > 0.0 || body.inv_inertia.y > 0.0 || body.inv_inertia.z > 0.0 {
                let scaled = Quat::from_xyzw(
                    omega.x * (0.5 * h),
                    omega.y * (0.5 * h),
                    omega.z * (0.5 * h),
                    omega.w * (0.5 * h),
                );
                body.rot = q_normalize(body.rot + q_mul(scaled, body.rot));
            }
        }
    }

    /// The rows a joint's accumulated impulse contributes: the three point rows
    /// and, for a hinge, the two angular rows.
    fn warm_start_rows(&mut self) -> Vec<Row> {
        let mut rows = Vec::with_capacity(self.joints.len() * 5);
        for joint in &mut self.joints {
            let a = self.bodies[joint.a];
            let b = self.bodies[joint.b];
            if a.frozen() && b.frozen() {
                joint.accumulated = Vec3::ZERO;
                joint.accumulated_angular = Vec3::ZERO;
                continue;
            }
            let ra = a.arm(joint.anchor_a);
            let rb = b.arm(joint.anchor_b);
            let impulse = joint.accumulated;
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(impulse.x, 0.0, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, impulse.y, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, 0.0, impulse.z), ra, rb));
            if joint.revolute {
                let axis = hinge_axis(joint, &a);
                rows.push(Row::at_centres(
                    joint.a,
                    joint.b,
                    joint.accumulated_angular.x * hinge_tangent(axis, false),
                ));
                rows.push(Row::at_centres(
                    joint.a,
                    joint.b,
                    joint.accumulated_angular.y * hinge_tangent(axis, true),
                ));
            }
        }
        rows
    }

    /// The effective-mass column of the 3x3 point block along `direction`.
    fn point_mass_column(a: &TwinBody, b: &TwinBody, ra: Vec3, rb: Vec3, direction: Vec3) -> Vec3 {
        let mut column = direction * (a.inv_mass_of() + b.inv_mass_of());
        if a.inv_mass_of() > 0.0 {
            column += a.inv_inertia_apply(ra.cross(direction)).cross(ra);
        }
        if b.inv_mass_of() > 0.0 {
            column += b.inv_inertia_apply(rb.cross(direction)).cross(rb);
        }
        column
    }

    fn solve_rows(&mut self, full_relax: bool) -> Vec<Row> {
        let mut rows = Vec::with_capacity(self.joints.len() * 6);
        let bodies = &self.bodies;
        for joint in &mut self.joints {
            let a = bodies[joint.a];
            let b = bodies[joint.b];
            let ra = a.arm(joint.anchor_a);
            let rb = b.arm(joint.anchor_b);
            let relative = a.arm_velocity(ra) - b.arm_velocity(rb);
            let k = Mat3::from_cols(
                Self::point_mass_column(&a, &b, ra, rb, Vec3::X),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Y),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Z),
            );
            let inv_k = k.inverse();
            let delta = -(inv_k * relative);
            if delta.x.is_nan() || delta.y.is_nan() || delta.z.is_nan() || delta.length() >= 1e30 {
                joint.accumulated = Vec3::ZERO;
                joint.accumulated_angular = Vec3::ZERO;
                continue;
            }
            let relax = if full_relax { 1.0 } else { 1.0 / joint.fanout };
            let relaxed = delta * relax;
            joint.accumulated += relaxed;
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(relaxed.x, 0.0, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, relaxed.y, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, 0.0, relaxed.z), ra, rb));

            let mut axis = Vec3::ZERO;
            if joint.revolute {
                axis = hinge_axis(joint, &a);
                let t0 = hinge_tangent(axis, false);
                let t1 = hinge_tangent(axis, true);
                let c0 = -relative_spin(&a, &b, t0) * angular_inverse_mass(&a, &b, t0) * relax;
                let c1 = -relative_spin(&a, &b, t1) * angular_inverse_mass(&a, &b, t1) * relax;
                rows.push(Row::at_centres(joint.a, joint.b, c0 * t0));
                rows.push(Row::at_centres(joint.a, joint.b, c1 * t1));
                joint.accumulated_angular += Vec3::new(c0, c1, 0.0);
            }

            let mut action_axis = axis;
            let mut lower = -3e38f32;
            let mut upper = 3e38f32;
            let mut driven = joint.revolute;
            if joint.revolute {
                if let Some((low, high)) = joint.limit {
                    lower = low;
                    upper = high;
                }
            } else if let Some(cone) = joint.cone {
                let deviation = relative_deviation(joint, &a, &b);
                let swing = Vec3::new(deviation.x, deviation.y, deviation.z).length();
                if swing > 1e-6 {
                    action_axis = q_rot(
                        a.rot,
                        Vec3::new(deviation.x, deviation.y, deviation.z) / swing,
                    )
                    .normalize_or_zero();
                    lower = 0.0;
                    upper = cone;
                    driven = true;
                }
            }
            if driven {
                let angle = if joint.revolute {
                    hinge_angle(joint, &a, &b)
                } else {
                    cone_angle(joint, &a, &b)
                };
                let spin = -relative_spin(&a, &b, action_axis);
                let mut stop = 0.0f32;
                if (angle >= upper && spin > 0.0) || (angle <= lower && spin < 0.0) {
                    stop = spin * angular_inverse_mass(&a, &b, action_axis);
                }
                rows.push(Row::at_centres(joint.a, joint.b, stop * action_axis));
            }
            if joint.revolute
                && let Some(motor) = joint.motor
            {
                let current = -relative_spin(&a, &b, axis);
                let request = -(motor.target_velocity - current) * angular_inverse_mass(&a, &b, axis);
                let effort = motor.max_effort.max(0.0) * self.substep;
                let drive = request.clamp(-effort, effort) * relax;
                rows.push(Row::at_centres(joint.a, joint.b, drive * axis));
            }
        }
        rows
    }

    /// The position-level projection rows, the shape `joint_project` writes.
    fn project_rows(&mut self) -> Vec<Row> {
        let mut rows = Vec::with_capacity(self.joints.len() * 5);
        let bodies = &self.bodies;
        for joint in &self.joints {
            let a = bodies[joint.a];
            let b = bodies[joint.b];
            let ra = a.arm(joint.anchor_a);
            let rb = b.arm(joint.anchor_b);
            let error = (a.pos + ra) - (b.pos + rb);
            let k = Mat3::from_cols(
                Self::point_mass_column(&a, &b, ra, rb, Vec3::X),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Y),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Z),
            );
            let correction = -(k.inverse() * error);
            if correction.x.is_nan() || correction.y.is_nan() || correction.z.is_nan() {
                continue;
            }
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(correction.x, 0.0, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, correction.y, 0.0), ra, rb));
            rows.push(Row::at_anchors(joint.a, joint.b, Vec3::new(0.0, 0.0, correction.z), ra, rb));

            if joint.revolute {
                let axis_a = q_rot(a.rot, joint.axis_a).normalize_or_zero();
                let axis_b = q_rot(b.rot, joint.axis_b).normalize_or_zero();
                let alignment = axis_b.cross(axis_a);
                let swing = alignment.length();
                let mut realign = Vec3::ZERO;
                if swing > 1e-7 {
                    let angle = swing.atan2(axis_b.dot(axis_a));
                    let direction = alignment / swing;
                    realign = -angle * angular_inverse_mass(&a, &b, direction) * direction;
                }
                rows.push(Row::at_centres(joint.a, joint.b, realign));
            }

            let mut action_axis = Vec3::ZERO;
            let mut lower = -3e38f32;
            let mut upper = 3e38f32;
            let mut bounded = false;
            if joint.revolute {
                if let Some((low, high)) = joint.limit {
                    action_axis = q_rot(a.rot, joint.axis_a).normalize_or_zero();
                    lower = low;
                    upper = high;
                    bounded = true;
                }
            } else if let Some(cone) = joint.cone {
                let deviation = relative_deviation(joint, &a, &b);
                let swing = Vec3::new(deviation.x, deviation.y, deviation.z).length();
                if swing > 1e-6 {
                    action_axis = q_rot(
                        a.rot,
                        Vec3::new(deviation.x, deviation.y, deviation.z) / swing,
                    )
                    .normalize_or_zero();
                    lower = 0.0;
                    upper = cone;
                    bounded = true;
                }
            }
            if bounded {
                let angle = if joint.revolute {
                    hinge_angle(joint, &a, &b)
                } else {
                    cone_angle(joint, &a, &b)
                };
                let clamped = angle.clamp(lower, upper);
                let overshoot = clamped - angle;
                rows.push(Row::at_centres(
                    joint.a,
                    joint.b,
                    -overshoot * angular_inverse_mass(&a, &b, action_axis) * action_axis,
                ));
            }
        }
        rows
    }

    /// Integrates the position rows into the pose, the shape
    /// `joint_apply_position` has.
    fn apply_position_rows(&mut self, rows: Vec<Row>) {
        for row in rows {
            let a = self.bodies[row.a];
            let b = self.bodies[row.b];
            let mut next_a = a;
            let mut next_b = b;
            if a.inv_mass_of() > 0.0 {
                next_a.pos = a.pos + row.linear * a.inv_mass;
                let turn = a.inv_inertia_apply(row.torque_a);
                if turn != Vec3::ZERO {
                    next_a.rot = q_normalize(a.rot + q_mul(half(turn), a.rot));
                }
            }
            if b.inv_mass_of() > 0.0 {
                next_b.pos = b.pos - row.linear * b.inv_mass;
                let turn = b.inv_inertia_apply(row.torque_b);
                if turn != Vec3::ZERO {
                    next_b.rot = q_normalize(b.rot - q_mul(half(turn), b.rot));
                }
            }
            self.bodies[row.a] = next_a;
            self.bodies[row.b] = next_b;
        }
    }

    /// Sums each body's rows into its velocity, the shape `joint_apply` has.
    fn apply_rows(&mut self, rows: Vec<Row>) {
        for row in rows {
            let a = self.bodies[row.a];
            let b = self.bodies[row.b];
            let mut next_a = a;
            let mut next_b = b;
            if a.inv_mass_of() > 0.0 {
                next_a.lin = a.lin + row.linear * a.inv_mass;
                next_a.ang = a.ang + a.inv_inertia_apply(row.torque_a);
            }
            if b.inv_mass_of() > 0.0 {
                next_b.lin = b.lin - row.linear * b.inv_mass;
                next_b.ang = b.ang - b.inv_inertia_apply(row.torque_b);
            }
            self.bodies[row.a] = next_a;
            self.bodies[row.b] = next_b;
        }
    }
}

/// The anchors a joint authors, whatever its kind.
fn anchors_of(joint: &ResidentJoint) -> (Vec3, Vec3) {
    match *joint {
        ResidentJoint::Ball {
            anchor_a, anchor_b, ..
        }
        | ResidentJoint::Revolute {
            anchor_a, anchor_b, ..
        } => (anchor_a, anchor_b),
    }
}

/// How far body b has turned away from its construction pose relative to body a,
/// as a quaternion in body a's frame.
fn relative_deviation(joint: &TwinJoint, a: &TwinBody, b: &TwinBody) -> Quat {
    let rest = q_mul(q_conj(joint.rest_a), joint.rest_b);
    let now = q_mul(q_conj(a.rot), b.rot);
    q_mul(q_conj(rest), now)
}

/// Two deterministic directions spanning the plane normal to `axis`.
fn hinge_tangent(axis: Vec3, second: bool) -> Vec3 {
    let helper = if axis.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let t0 = helper.cross(axis).normalize_or_zero();
    if second {
        axis.cross(t0)
    } else {
        t0
    }
}

/// The hinge direction in world space, from body a's authored axis.
fn hinge_axis(joint: &TwinJoint, a: &TwinBody) -> Vec3 {
    q_rot(a.rot, joint.axis_a).normalize_or_zero()
}

/// The signed rotation of b relative to a about the hinge, in radians, zero at
/// construction.
fn hinge_angle(joint: &TwinJoint, a: &TwinBody, b: &TwinBody) -> f32 {
    let deviation = relative_deviation(joint, a, b);
    let axis = joint.axis_a.normalize_or_zero();
    let along = Vec3::new(deviation.x, deviation.y, deviation.z).dot(axis);
    2.0 * along.atan2(deviation.w)
}

/// The total angle b has swung away from its construction pose relative to a.
fn cone_angle(joint: &TwinJoint, a: &TwinBody, b: &TwinBody) -> f32 {
    let deviation = relative_deviation(joint, a, b);
    let swing = Vec3::new(deviation.x, deviation.y, deviation.z).length();
    2.0 * swing.atan2(deviation.w.abs())
}

/// How much relative angular velocity one unit of torque buys about `t`,
/// returned already inverted.
fn angular_inverse_mass(a: &TwinBody, b: &TwinBody, t: Vec3) -> f32 {
    let k = t.dot(a.inv_inertia_apply(t) + b.inv_inertia_apply(t));
    // The shader writes `if (!(k > 1e-9))`; spelled out here so `NaN` still takes
    // the degenerate branch.
    if k.is_nan() || k <= 1e-9 {
        return 0.0;
    }
    1.0 / k
}

/// The signed rotation rate of b relative to a about `t`.
fn relative_spin(a: &TwinBody, b: &TwinBody, t: Vec3) -> f32 {
    a.ang.dot(t) - b.ang.dot(t)
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// Buckets one error magnitude into a decade, so the printout reads as a
/// distribution rather than an average that hides an outlier.
fn bucket(error: f32) -> usize {
    if error < 1e-6 {
        0
    } else if error < 1e-5 {
        1
    } else if error < 1e-4 {
        2
    } else if error < 1e-3 {
        3
    } else if error < 1e-2 {
        4
    } else if error < 1e-1 {
        5
    } else {
        6
    }
}

const BUCKET_NAMES: [&str; 7] = [
    "<1e-6", "<1e-5", "<1e-4", "<1e-3", "<1e-2", "<1e-1", ">=1e-1",
];

fn report(label: &str, position: &[f32], velocity: &[f32]) {
    let mut counts = [0usize; 7];
    for error in position {
        counts[bucket(*error)] += 1;
    }
    let mut spin = [0usize; 7];
    for error in velocity {
        spin[bucket(*error)] += 1;
    }
    let worst = position.iter().copied().fold(0.0f32, f32::max);
    let worst_spin = velocity.iter().copied().fold(0.0f32, f32::max);
    println!("{label}: {} position samples, worst {worst:e}", position.len());
    for (index, name) in BUCKET_NAMES.iter().enumerate() {
        println!("  position {name:>7}: {}", counts[index]);
    }
    println!("{label}: {} velocity samples, worst {worst_spin:e}", velocity.len());
    for (index, name) in BUCKET_NAMES.iter().enumerate() {
        println!("  velocity {name:>7}: {}", spin[index]);
    }
}

// ---------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------

/// A four-body chain: a static top body and three links hanging below it, with
/// the last link given a sideways push so the chain swings and then settles.
fn chain(last_mass: f32) -> (Vec<ResidentBody>, Vec<ResidentJoint>) {
    let radius = 0.1;
    let inertia = 250.0 * last_mass;
    let bodies = vec![
        ResidentBody::static_sphere(Vec3::new(0.0, 3.0, 0.0), radius),
        ResidentBody::sphere(Vec3::new(0.0, 2.5, 0.0), radius, 1.0, 250.0),
        ResidentBody::sphere(Vec3::new(0.0, 2.0, 0.0), radius, 1.0, 250.0),
        ResidentBody::sphere(Vec3::new(0.0, 1.5, 0.0), radius, last_mass, inertia)
            .with_velocities(Vec3::new(1.5, 0.0, 0.0), Vec3::ZERO),
    ];
    let joint = |a: u32, b: u32| ResidentJoint::Ball {
        body_a: a,
        body_b: b,
        anchor_a: Vec3::new(0.0, -0.25, 0.0),
        anchor_b: Vec3::new(0.0, 0.25, 0.0),
        cone_limit: None,
    };
    (bodies, vec![joint(0, 1), joint(1, 2), joint(2, 3)])
}

/// The configuration the parity runs use: no sleeping, so a settled chain keeps
/// taking part in the solve for the whole comparison.
fn config(joint_capacity: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        joint_capacity,
        sleep_time: 1.0e9,
        ..ResidentWorldConfig::default()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn a_ball_chain_matches_the_host_twin() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = chain(1.0);
    let config = config(8);
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a four-body ball chain is a supported scene");

    let mut twin = Twin::new(&bodies, &joints, &config);
    let mut position_errors = Vec::new();
    let mut velocity_errors = Vec::new();

    for _ in 0..600 {
        world.step().expect("a supported scene never faults");
        twin.step();

        for index in 0..bodies.len() {
            let device = &world.read_bodies().expect("the world can be read back")[index];
            let host = twin.bodies[index];
            position_errors.push((device.position - host.pos).length());
            velocity_errors.push((device.linear_velocity - host.lin).length());
        }
    }

    let syncs = world.host_sync_count();
    let steps_before_read = world.step_count();
    report("ball chain", &position_errors, &velocity_errors);
    println!(
        "ball chain: {steps_before_read} steps, {syncs} reads, {} device bytes",
        world.device_bytes()
    );

    let worst = position_errors.iter().copied().fold(0.0f32, f32::max);
    assert!(
        worst < 1e-5,
        "the chain drifted {worst:e} m from the twin's arithmetic"
    );
    let worst_velocity = velocity_errors.iter().copied().fold(0.0f32, f32::max);
    assert!(
        worst_velocity < 1e-4,
        "the chain's velocities drifted {worst_velocity:e} m/s from the twin's arithmetic"
    );
}

#[test]
fn a_thousand_to_one_mass_ratio_holds() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = chain(0.001);
    // A Jacobi row set converges worse the wider the mass ratio: one joint has to
    // transmit the weight of a 1000 kg link through links of 1 kg, and the impulse
    // that does it is 1000 times the light link's own weight per substep. At the
    // default four substeps the residual of one iteration is large enough that the
    // chain does not hold; sixteen substeps at eight iterations does, and the
    // tolerance below is what that buys.
    let config = ResidentWorldConfig {
        substeps: 16,
        velocity_iterations: 8,
        ..config(8)
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a heavy link is a supported scene");

    let mut twin = Twin::new(&bodies, &joints, &config);
    let mut position_errors = Vec::new();
    let mut velocity_errors = Vec::new();

    for _ in 0..600 {
        world.step().expect("a supported scene never faults");
        twin.step();
        for index in 0..bodies.len() {
            let device = &world.read_bodies().expect("the world can be read back")[index];
            let host = twin.bodies[index];
            position_errors.push((device.position - host.pos).length());
            velocity_errors.push((device.linear_velocity - host.lin).length());
        }
    }

    report("1:1000 chain", &position_errors, &velocity_errors);

    let worst = position_errors.iter().copied().fold(0.0f32, f32::max);
    assert!(
        worst < 1e-3,
        "the light link was thrown {worst:e} m away from the twin by the heavy one"
    );

    // Independently of the twin, the anchors must stay together: a jointed scene
    // that agrees with its own arithmetic but lets its joints come apart is a
    // physics failure, not a parity one.
    let snapshot = world.read_bodies().expect("the world can be read back");
    let mut separation = 0.0f32;
    for joint in &joints {
        let a = &snapshot[joint.body_a() as usize];
        let b = &snapshot[joint.body_b() as usize];
        let (anchor_a, anchor_b) = match *joint {
            ResidentJoint::Ball {
                anchor_a, anchor_b, ..
            } => (anchor_a, anchor_b),
            ResidentJoint::Revolute { .. } => unreachable!("this scene has no revolute joints"),
        };
        let point_a = a.position + a.orientation.mul_vec3(anchor_a);
        let point_b = b.position + b.orientation.mul_vec3(anchor_b);
        separation = separation.max((point_a - point_b).length());
    }
    println!("1:1000 chain: worst anchor separation {separation:.4} m");
    assert!(
        separation < 0.05,
        "the heavy link pulled its anchors {separation:e} m apart"
    );
}

#[test]
fn two_runs_are_bit_identical() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = chain(1.0);
    let config = config(8);
    let mut first = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a four-body ball chain is a supported scene");
    let mut second = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a four-body ball chain is a supported scene");

    for _ in 0..400 {
        first.step().expect("a supported scene never faults");
        second.step().expect("a supported scene never faults");
    }

    let left = first.read_bodies().expect("the world can be read back");
    let right = second.read_bodies().expect("the world can be read back");
    assert_eq!(left.len(), right.len());
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(
            a.position.to_array().map(f32::to_bits),
            b.position.to_array().map(f32::to_bits),
            "body {index} position diverged between two identical runs"
        );
        assert_eq!(
            a.linear_velocity.to_array().map(f32::to_bits),
            b.linear_velocity.to_array().map(f32::to_bits),
            "body {index} velocity diverged between two identical runs"
        );
        assert_eq!(
            a.orientation.to_array().map(f32::to_bits),
            b.orientation.to_array().map(f32::to_bits),
            "body {index} orientation diverged between two identical runs"
        );
    }
}

/// A static hub with one arm hinged to it about +Z: the simplest mechanism the
/// joint stage has to hold. The arm starts `start_angle` away from the pose the
/// joint was authored in, with `spin` radians per second about the hinge.
fn revolute_scene(
    limit: Option<(f32, f32)>,
    motor: Option<ResidentJointMotor>,
    start_angle: f32,
    spin: f32,
) -> (Vec<ResidentBody>, Vec<ResidentJoint>) {
    let rotation = Quat::from_rotation_z(start_angle);
    let hub = ResidentBody::static_sphere(Vec3::ZERO, 0.1);
    let arm = ResidentBody::solid_box(
        rotation.mul_vec3(Vec3::new(0.5, 0.0, 0.0)),
        rotation,
        Vec3::new(0.5, 0.1, 0.1),
        100.0,
    )
    .with_velocities(Vec3::ZERO, Vec3::new(0.0, 0.0, spin));
    let joint = ResidentJoint::Revolute {
        body_a: 0,
        body_b: 1,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::new(-0.5, 0.0, 0.0),
        axis: Vec3::Z,
        limit,
        motor,
    };
    (vec![hub, arm], vec![joint])
}

/// The hinge angle the device's pose implies, computed the way the kernel does:
/// the rotation of b away from its construction pose relative to a, about the
/// authored hinge direction.
fn hinge_angle_of(
    authored: &[ResidentBody],
    snapshot: &[ResidentBodySnapshot],
    a: usize,
    b: usize,
    axis: Vec3,
) -> f32 {
    let rest = q_mul(q_conj(authored[a].orientation), authored[b].orientation);
    let now = q_mul(q_conj(snapshot[a].orientation), snapshot[b].orientation);
    let deviation = q_mul(q_conj(rest), now);
    let along = Vec3::new(deviation.x, deviation.y, deviation.z).dot(axis.normalize_or_zero());
    2.0 * along.atan2(deviation.w)
}

/// Kinetic energy of a scene, the quantity a stop must never add to.
fn kinetic_energy(authored: &[ResidentBody], snapshot: &[ResidentBodySnapshot]) -> f32 {
    let mut total = 0.0f32;
    for (state, body) in snapshot.iter().zip(authored) {
        if body.inverse_mass <= 0.0 {
            continue;
        }
        let mass = 1.0 / body.inverse_mass;
        let inertia = Vec3::new(
            if body.inverse_inertia.x > 0.0 {
                1.0 / body.inverse_inertia.x
            } else {
                0.0
            },
            if body.inverse_inertia.y > 0.0 {
                1.0 / body.inverse_inertia.y
            } else {
                0.0
            },
            if body.inverse_inertia.z > 0.0 {
                1.0 / body.inverse_inertia.z
            } else {
                0.0
            },
        );
        total += 0.5 * mass * state.linear_velocity.length_squared()
            + 0.5 * state.angular_velocity.dot(inertia * state.angular_velocity);
    }
    total
}

#[test]
fn a_revolute_pendulum_matches_the_host_twin() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = revolute_scene(None, None, 0.0, 0.0);
    let config = config(1);
    let mut twin = Twin::new(&bodies, &joints, &config);
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a hinged arm is a supported scene");

    let mut position_errors = Vec::new();
    let mut velocity_errors = Vec::new();
    let mut lowest = f32::MAX;
    let mut highest = f32::MIN;

    for _ in 0..600 {
        world.step().expect("a supported scene never faults");
        twin.step();
        let snapshot = world.read_bodies().expect("the world can be read back");
        for (index, state) in snapshot.iter().enumerate() {
            position_errors.push((state.position - twin.bodies[index].pos).length());
            velocity_errors.push((state.linear_velocity - twin.bodies[index].lin).length());
        }
        let angle = hinge_angle_of(&bodies, &snapshot, 0, 1, Vec3::Z);
        lowest = lowest.min(angle);
        highest = highest.max(angle);
    }

    report("revolute pendulum", &position_errors, &velocity_errors);
    println!(
        "revolute pendulum: hinge swept {:.3}..{:.3} rad, {} steps",
        lowest,
        highest,
        world.step_count()
    );

    // The hinge rows go through `atan2`, and a swinging pendulum is a chaotic
    // system: a last-bit disagreement between the device and the host amplifies
    // exponentially over 600 steps. The twin therefore proves two things
    // separately: over the first sixty steps the two are the same arithmetic, and
    // over the whole run the divergence stays at the level a last-bit difference
    // can explain rather than jumping to a structural error.
    let early = bodies.len() * 60;
    let early_position = position_errors[..early].iter().copied().fold(0.0f32, f32::max);
    let early_velocity = velocity_errors[..early].iter().copied().fold(0.0f32, f32::max);
    let worst = position_errors.iter().copied().fold(0.0f32, f32::max);
    let worst_velocity = velocity_errors.iter().copied().fold(0.0f32, f32::max);
    println!(
        "revolute pendulum: first 60 steps worst {early_position:e} m / {early_velocity:e} m/s"
    );
    assert!(
        early_position < 1e-4 && early_velocity < 1e-3,
        "the hinged arm already disagreed with the twin inside the first sixty steps \
         ({early_position:e} m, {early_velocity:e} m/s): the arithmetic differs"
    );
    assert!(
        worst < 2e-3,
        "the hinged arm drifted {worst:e} m from the twin's arithmetic"
    );
    assert!(
        worst_velocity < 5e-2,
        "the hinged arm's velocities drifted {worst_velocity:e} m/s from the twin's arithmetic"
    );
    assert!(
        highest - lowest > 0.5,
        "the pendulum barely swung ({lowest:.3}..{highest:.3} rad): the hinge is not free"
    );
}

#[test]
fn a_revolute_stop_clamps_at_its_limit() {
    let Some(ctx) = context() else {
        return;
    };

    let limit = (-0.2f32, 0.25f32);
    let (bodies, joints) = revolute_scene(Some(limit), None, 0.0, 0.0);
    let config = config(1);
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a hinged arm with a stop is a supported scene");

    let mut lowest = f32::MAX;
    for _ in 0..600 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("the world can be read back");
        lowest = lowest.min(hinge_angle_of(&bodies, &snapshot, 0, 1, Vec3::Z));
    }

    println!("revolute stop: the arm reached {lowest:.4} rad, stop at {:.4}", limit.0);
    assert!(
        lowest >= limit.0 - 0.02,
        "the arm went {:.4} rad past its stop: the limit is not holding",
        limit.0 - lowest
    );
    assert!(
        lowest <= limit.0 + 0.005,
        "the arm stopped at {lowest:.4} rad and never reached its stop"
    );
}

#[test]
fn a_revolute_motor_reaches_its_target_under_an_effort_cap() {
    let Some(ctx) = context() else {
        return;
    };

    let motor = ResidentJointMotor {
        target_velocity: 2.0,
        max_effort: 50.0,
    };
    let (bodies, joints) = revolute_scene(None, Some(motor), 0.0, 0.0);
    // Gravity off: the drive is the only torque, so the speed it reaches is
    // exactly what the motor asked for.
    let config = ResidentWorldConfig {
        gravity: Vec3::ZERO,
        ..config(1)
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a driven hinge is a supported scene");
    let mut speed = 0.0f32;
    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
        speed = world.read_bodies().expect("the world can be read back")[1]
            .angular_velocity
            .z;
    }
    println!("revolute motor: reached {speed:.4} rad/s for a 2.0 rad/s target");
    assert!(
        (speed - 2.0).abs() < 0.05,
        "the motor settled at {speed:.4} rad/s instead of its 2.0 rad/s target"
    );

    // The same drive with an effort too small to reach the target in the same
    // time must fall short instead of leaping to it: that is what the cap means.
    let weak = ResidentJointMotor {
        target_velocity: 2.0,
        max_effort: 0.02,
    };
    let (bodies, joints) = revolute_scene(None, Some(weak), 0.0, 0.0);
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a driven hinge is a supported scene");
    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
    }
    let capped = world.read_bodies().expect("the world can be read back")[1]
        .angular_velocity
        .z;
    println!("revolute motor: a 0.02 N m cap reached {capped:.4} rad/s");
    assert!(
        capped < 0.5,
        "a 0.02 N m cap still reached {capped:.4} rad/s: the effort cap is not applied"
    );
}

#[test]
fn a_revolute_stop_hit_at_speed_does_not_grow_energy() {
    let Some(ctx) = context() else {
        return;
    };

    let limit = (0.0f32, 0.2f32);
    let (bodies, joints) = revolute_scene(Some(limit), None, 0.0, 5.0);
    // No gravity: the only energy in the scene is the spin, so any growth is the
    // stop injecting it.
    let config = ResidentWorldConfig {
        gravity: Vec3::ZERO,
        ..config(1)
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a hinged arm with a stop is a supported scene");

    let initial = kinetic_energy(&bodies, &world.read_bodies().expect("the world can be read back"));
    let mut peak = initial;
    let mut highest = f32::MIN;
    let mut resting_speed = f32::MAX;
    for step in 0..600 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("the world can be read back");
        peak = peak.max(kinetic_energy(&bodies, &snapshot));
        highest = highest.max(hinge_angle_of(&bodies, &snapshot, 0, 1, Vec3::Z));
        if step > 30 {
            resting_speed = resting_speed.min(snapshot[1].angular_velocity.z.abs());
        }
    }

    println!(
        "revolute stop impact: energy {initial:.5} -> peak {peak:.5}, angle reached {highest:.4} rad, \
         speed after the hit {resting_speed:.4} rad/s"
    );
    assert!(
        peak <= initial * 1.01,
        "the stop grew the scene's kinetic energy from {initial:.5} to {peak:.5}"
    );
    assert!(
        highest <= limit.1 + 0.05,
        "the arm overshot its {:.2} rad stop and reached {highest:.4} rad",
        limit.1
    );
    assert!(
        resting_speed < 0.5,
        "the arm was still spinning at {resting_speed:.4} rad/s against its stop"
    );
}
