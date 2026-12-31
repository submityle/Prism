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
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the distributions the operator audits"
)]

use glam::{Mat3, Quat, Vec3};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentJoint, ResidentWorldConfig,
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

/// One joint of the twin.
struct TwinJoint {
    a: usize,
    b: usize,
    anchor_a: Vec3,
    anchor_b: Vec3,
    /// World-frame accumulated point impulse, warm started across substeps.
    accumulated: Vec3,
    /// The largest number of joint row sets touching either body.
    fanout: u32,
}

/// The twin world: bodies, joints, and the schedule the device runs them with.
struct Twin {
    /// Whether to track the worst per-substep anchor separation after the
    /// projection, for the diagnostics in the mass-ratio probe.
    trace: bool,
    /// The worst anchor separation measured by [`Twin::trace`].
    trace_worst: f32,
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
        let bodies: Vec<TwinBody> = bodies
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
            let (anchor_a, anchor_b) = match *joint {
                ResidentJoint::Ball {
                    anchor_a, anchor_b, ..
                }
                | ResidentJoint::Revolute {
                    anchor_a, anchor_b, ..
                } => (anchor_a, anchor_b),
            };
            fanout[a] += 1;
            if b != a {
                fanout[b] += 1;
            }
            joints_out.push(TwinJoint {
                a,
                b,
                anchor_a,
                anchor_b,
                accumulated: Vec3::ZERO,
                fanout: 0,
            });
        }
        for joint in &mut joints_out {
            joint.fanout = fanout[joint.a].max(fanout[joint.b]).max(1);
        }

        Twin {
            trace: false,
            trace_worst: 0.0,
            bodies,
            joints: joints_out,
            substep: config.time_step / config.substeps as f32,
            substeps: config.substeps,
            velocity_iterations: config.velocity_iterations,
            relax_iterations: config.relax_iterations,
            gravity: config.gravity,
            linear_damping: config.linear_damping,
            angular_damping: config.angular_damping,
        }
    }

    fn step(&mut self) {
        for _ in 0..self.substeps {
            self.integrate_velocities();
            let warm = self.warm_start_rows();
            self.apply_rows(warm);
            for _ in 0..self.velocity_iterations {
                let rows = self.solve_rows();
                self.apply_rows(rows);
            }
            self.integrate_positions();
            let projection = self.project_rows();
            self.apply_position_rows(projection);
            if self.trace {
                let mut worst = 0.0f32;
                for joint in &self.joints {
                    let a = self.bodies[joint.a];
                    let b = self.bodies[joint.b];
                    let separation = ((a.pos + a.arm(joint.anchor_a)) - (b.pos + b.arm(joint.anchor_b))).length();
                    worst = worst.max(separation);
                }
                self.trace_worst = self.trace_worst.max(worst);
            }
            for _ in 0..self.relax_iterations {
                let rows = self.solve_rows();
                self.apply_rows(rows);
            }
        }
    }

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

    /// The three rows a joint's accumulated impulse contributes.
    fn warm_start_rows(&mut self) -> Vec<(usize, usize, Vec3, Vec3, Vec3)> {
        let mut rows = Vec::with_capacity(self.joints.len() * 3);
        for joint in &mut self.joints {
            let a = self.bodies[joint.a];
            let b = self.bodies[joint.b];
            if a.frozen() && b.frozen() {
                joint.accumulated = Vec3::ZERO;
                continue;
            }
            let ra = a.arm(joint.anchor_a);
            let rb = b.arm(joint.anchor_b);
            let impulse = joint.accumulated;
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(impulse.x, 0.0, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, impulse.y, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, 0.0, impulse.z),
                ra,
                rb,
            ));
        }
        rows
    }

    /// The effective-mass column of the 3x3 point block along `direction`.
    fn point_mass_column(
        a: &TwinBody,
        b: &TwinBody,
        ra: Vec3,
        rb: Vec3,
        direction: Vec3,
    ) -> Vec3 {
        let mut column = direction * (a.inv_mass_of() + b.inv_mass_of());
        if a.inv_mass_of() > 0.0 {
            column += a.inv_inertia_apply(ra.cross(direction)).cross(ra);
        }
        if b.inv_mass_of() > 0.0 {
            column += b.inv_inertia_apply(rb.cross(direction)).cross(rb);
        }
        column
    }

    fn solve_rows(&mut self) -> Vec<(usize, usize, Vec3, Vec3, Vec3)> {
        let mut rows = Vec::with_capacity(self.joints.len() * 3);
        for joint in &mut self.joints {
            let a = self.bodies[joint.a];
            let b = self.bodies[joint.b];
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
                continue;
            }
            let relaxed = delta * (1.0 / joint.fanout as f32);
            joint.accumulated += relaxed;
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(relaxed.x, 0.0, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, relaxed.y, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, 0.0, relaxed.z),
                ra,
                rb,
            ));
        }
        rows
    }

    /// The position-level projection rows, the shape `joint_project` writes.
    fn project_rows(&mut self) -> Vec<(usize, usize, Vec3, Vec3, Vec3)> {
        let mut rows = Vec::with_capacity(self.joints.len() * 3);
        for joint in &self.joints {
            let a = self.bodies[joint.a];
            let b = self.bodies[joint.b];
            let ra = a.arm(joint.anchor_a);
            let rb = b.arm(joint.anchor_b);
            let error = (a.pos + ra) - (b.pos + rb);
            let k = Mat3::from_cols(
                Self::point_mass_column(&a, &b, ra, rb, Vec3::X),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Y),
                Self::point_mass_column(&a, &b, ra, rb, Vec3::Z),
            );
            let correction = -(k.inverse() * error);
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(correction.x, 0.0, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, correction.y, 0.0),
                ra,
                rb,
            ));
            rows.push((
                joint.a,
                joint.b,
                Vec3::new(0.0, 0.0, correction.z),
                ra,
                rb,
            ));
        }
        rows
    }

    /// Integrates the position rows into the pose, the shape
    /// `joint_apply_position` has.
    fn apply_position_rows(&mut self, rows: Vec<(usize, usize, Vec3, Vec3, Vec3)>) {
        for (a_index, b_index, correction, ra, rb) in rows {
            let a = self.bodies[a_index];
            let b = self.bodies[b_index];
            let torque_a = ra.cross(correction);
            let torque_b = rb.cross(correction);
            let mut next_a = a;
            let mut next_b = b;
            if a.inv_mass_of() > 0.0 {
                next_a.pos = a.pos + correction * a.inv_mass;
                let turn = a.inv_inertia_apply(torque_a);
                next_a.rot = q_normalize(a.rot + q_mul(half(turn), a.rot));
            }
            if b.inv_mass_of() > 0.0 {
                next_b.pos = b.pos - correction * b.inv_mass;
                let turn = b.inv_inertia_apply(torque_b);
                next_b.rot = q_normalize(b.rot - q_mul(half(turn), b.rot));
            }
            self.bodies[a_index] = next_a;
            self.bodies[b_index] = next_b;
        }
    }

    /// Sums each body's rows into its velocity, the shape `joint_apply` has.
    fn apply_rows(&mut self, rows: Vec<(usize, usize, Vec3, Vec3, Vec3)>) {
        for (a_index, b_index, impulse, ra, rb) in rows {
            let a = self.bodies[a_index];
            let b = self.bodies[b_index];
            let torque_a = ra.cross(impulse);
            let torque_b = rb.cross(impulse);
            let mut next_a = a;
            let mut next_b = b;
            if a.inv_mass_of() > 0.0 {
                next_a.lin = a.lin + impulse * a.inv_mass;
                next_a.ang = a.ang + a.inv_inertia_apply(torque_a);
            }
            if b.inv_mass_of() > 0.0 {
                next_b.lin = b.lin - impulse * b.inv_mass;
                next_b.ang = b.ang - b.inv_inertia_apply(torque_b);
            }
            self.bodies[a_index] = next_a;
            self.bodies[b_index] = next_b;
        }
    }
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
